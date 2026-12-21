"""Residual-norm tables kept once per measurement identity (norm_table), the
backfill that stores and stamps from them, revision pinning on the backfill
route, and norms stamped at J-lens derive time.

Model-free: activations are monkeypatched as in test_norm_backfill.py, and a
J-lens derivation reads a synthetic snapshot as in test_jlens_derive.py.
"""

import hashlib
import json
import os
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from steerlab_server.steering import (extractor, norm_backfill, norm_table,
                                      vector_store)
from steerlab_server.steering.reading_position import mean_from_token

REV = "0123456789abcdef0123456789abcdef01234567"
OTHER_REV = "f" * 40
MODEL = SimpleNamespace(model_id="org/m", revision=REV, dtype="bfloat16",
                        attn_implementation="sdpa")


def _corpus(path, texts=("a", "b", "c", "d")):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for text in texts:
            handle.write(json.dumps({"text": text}) + "\n")
    return path


def _artifact(directory, name="fear", *, per_layer=((1.0, 0.0), (0.0, 2.0)),
              reading=None, residual=None, revision=REV, model_id="org/m",
              source=None):
    vectors = vector_store.ConceptVectors(per_layer=[list(r) for r in per_layer])
    sidecar = vector_store.SteeringVectorSidecar.make(
        model_id=model_id, concept=name, stimulus_set_hash="stim-" + name,
        vectors=vectors, revision=revision, extraction_method="saeFeature",
        reading_position=reading, residual_norm_per_layer=residual,
        residual_norm_source=(source or "neutral-corpus") if residual else None)
    vector_store.save(vectors, sidecar, directory, name)
    return directory


def _measuring(norms, calls):
    def fake(model, texts, position):
        calls.append(position.label)
        return SimpleNamespace(values=[], residual_norm_per_layer=list(norms))
    return fake


def _no_measurement(model, texts, position):
    raise AssertionError("a stored table must stamp without a forward pass")


def _sidecar(directory, name):
    with open(os.path.join(directory, f"{name}.json"), encoding="utf-8") as h:
        return json.load(h)


# --- the premise: what a measurement depends on ---------------------------------

def test_two_different_directions_share_one_identity(tmp_path):
    """The vector's values, concept, and stimuli play no part: the identity
    is the model, revision, corpus, reading position, convention, rendering,
    and engine. Only the reading position comes from the vector."""
    a = _artifact(str(tmp_path / "a"), "unlike")
    b = _artifact(str(tmp_path / "b"), "victim", per_layer=((9.0, 9.0), (3.0, 1.0)))
    _va, sa = vector_store.load(a, "unlike")
    _vb, sb = vector_store.load(b, "victim")
    assert norm_backfill.table_identity(sa, "h") == norm_backfill.table_identity(sb, "h")
    c = _artifact(str(tmp_path / "c"), "pooled", reading=mean_from_token(5))
    _vc, sc = vector_store.load(c, "pooled")
    assert norm_backfill.table_identity(sc, "h")["readingPosition"] == "mean from token 5"
    assert norm_backfill.table_identity(sa, "h")["readingPosition"] == "last token"
    assert norm_backfill.table_identity(sa, "h") != norm_backfill.table_identity(sc, "h")


# --- the store ---------------------------------------------------------------------

def _ident(revision=REV, corpus="c" * 64):
    return norm_table.identity(model_id="org/m", revision=revision,
                               corpus_sha256=corpus, reading_position="last token",
                               substrate=vector_store.SUBSTRATE)


def _store(directory, norms, dtype="bfloat16", revision=REV):
    return norm_table.store(_ident(revision), norms,
                            measured_on={"dtype": dtype, "device": "cuda",
                                         "attnImplementation": "sdpa"},
                            provenance={"runDirectory": f"runs/{dtype}-run",
                                        "date": "2026-12-20T00:00:00Z"},
                            corpus_text_count=4, directory=directory)


def test_first_write_wins_and_a_table_is_never_rewritten(tmp_path):
    directory = str(tmp_path / "tables")
    first = _store(directory, [1.0, 2.0, 3.0])
    before = open(first.path, "rb").read()
    logged = []
    again = norm_table.store(_ident(), [1.0, 2.0, 9.0],
                             measured_on=first.table["measuredOn"],
                             provenance={"runDirectory": "runs/later"},
                             corpus_text_count=4, directory=directory,
                             log=logged.append)
    assert again.path == first.path
    assert open(first.path, "rb").read() == before
    assert any("DISAGREEMENT" in m and "runs/later" in m for m in logged)
    hit = norm_table.lookup(_ident(), [directory])
    assert hit.state == "hit"
    assert hit.candidate.table["residualNormPerLayer"] == [1.0, 2.0, 3.0]
    assert hit.candidate.file_sha256 == hashlib.sha256(before).hexdigest()


def test_no_full_commit_revision_means_no_table(tmp_path):
    directory = str(tmp_path / "tables")
    assert _store(directory, [1.0], revision="main") is None
    assert not os.path.exists(directory)
    assert norm_table.lookup(_ident("main"), [directory]).state == "unpinned"


def test_a_damaged_table_is_absent_never_a_raise(tmp_path):
    directory = str(tmp_path / "tables")
    stored = _store(directory, [1.0, 2.0])
    with open(stored.path, "w", encoding="utf-8") as handle:
        handle.write("{not json")
    _age(stored.path)       # not one another job is writing right now
    assert norm_table.lookup(_ident(), [directory]).state == "absent"
    # A missing folder is absent too.
    assert norm_table.lookup(_ident(), [str(tmp_path / "nowhere")]).state == "absent"


def _age(path, seconds=10 * 60):
    """Make a file look as old as a finished write: one changed within the
    last two minutes that does not parse may still be being written."""
    then = time.time() - seconds
    os.utime(path, (then, then))


def test_two_tables_that_differ_are_ambiguous_and_neither_is_chosen(tmp_path):
    directory = str(tmp_path / "tables")
    _store(directory, [1.0, 2.0], dtype="bfloat16")
    _store(directory, [1.0, 2.5], dtype="float32")
    found = norm_table.lookup(_ident(), [directory])
    assert found.state == "ambiguous" and found.candidate is None
    assert len(found.candidates) == 2
    assert "bfloat16" in found.message and "float32" in found.message


def test_two_tables_that_agree_are_one_hit(tmp_path):
    directory = str(tmp_path / "tables")
    _store(directory, [1.0, 2.0], dtype="bfloat16")
    _store(directory, [1.0, 2.0], dtype="float32")
    assert norm_table.lookup(_ident(), [directory]).state == "hit"


# --- backfill stores, and stamps from, a table ----------------------------------

def test_a_measurement_is_stored_and_a_second_direction_is_stamped_without_a_model(
        tmp_path, monkeypatch):
    tables = str(tmp_path / "tables")
    corpus = _corpus(str(tmp_path / "neutral.jsonl"))
    calls = []
    monkeypatch.setattr(extractor, "activations",
                        _measuring([7.5, 8.25, 9.0], calls))
    first = _artifact(str(tmp_path / "first"), "unlike")
    measured = norm_backfill.backfill_norms(
        MODEL, first, "unlike", corpus, str(tmp_path / "run-1"),
        table_directory=tables, table_directories=[tables])
    assert calls == ["last token"]
    assert measured.norms_origin == "measured" and measured.table_path
    table = json.load(open(measured.table_path))
    # The FULL measurement is kept, not the artifact's prefix.
    assert table["residualNormPerLayer"] == [7.5, 8.25, 9.0]
    assert table["measuredOn"] == {"dtype": "bfloat16", "device": None,
                                   "attnImplementation": "sdpa"}
    # Provenance names the run by folder name, never by path.
    assert table["provenance"]["runDirectory"] == "run-1"
    assert table["provenance"]["sourceArtifact"] == "first/unlike"
    assert table["identity"]["revision"] == REV
    assert "normTable" not in _sidecar(measured.run_directory, "unlike")

    monkeypatch.setattr(extractor, "activations", _no_measurement)
    second = _artifact(str(tmp_path / "second"), "victim")
    found = norm_backfill.lookup_table(second, "victim", corpus, [tables])
    assert found.state == "hit"
    stamped = norm_backfill.stamp_from_table(
        second, "victim", corpus, str(tmp_path / "run-2"), found.candidate)
    assert stamped.norms_origin == "stored-table"
    new = _sidecar(stamped.run_directory, "victim")
    # Same four fields a measurement writes, prefix-aligned to the artifact.
    assert new["residualNormPerLayer"] == [7.5, 8.25]
    assert new["residualNormSource"] == "neutral-corpus"
    assert new["residualNormConvention"] == "perTextMean-v1"
    assert new["neutralCorpusHash"] == table["identity"]["neutralCorpusSHA256"]
    # The measurement revision is the table's, named where a record measured
    # for itself names it too; the record's own revision is left as it was.
    assert set(new["normBackfill"]) == {"sourceArtifact", "sourceVectorsHash", "date",
                                        "measurementRevision"}
    assert new["normBackfill"]["measurementRevision"] == REV
    block = new["normTable"]
    assert block["table"] == {"store": "other",
                              "fileName": os.path.basename(measured.table_path)}
    assert block["tableFileSHA256"] == hashlib.sha256(
        open(measured.table_path, "rb").read()).hexdigest()
    assert block["measuredInRun"] == "run-1"
    assert block["identity"] == table["identity"]
    # It loads and reads as any backfilled artifact does.
    _v, sidecar = vector_store.load(stamped.run_directory, "victim")
    assert sidecar.normTable == block


def test_stamping_keeps_every_refusal_a_measurement_has(tmp_path, monkeypatch):
    tables = str(tmp_path / "tables")
    corpus = _corpus(str(tmp_path / "neutral.jsonl"))
    monkeypatch.setattr(extractor, "activations", _measuring([1.0, 2.0], []))
    norm_backfill.backfill_norms(
        MODEL, _artifact(str(tmp_path / "m"), "m"), "m", corpus,
        str(tmp_path / "run"), table_directory=tables)
    hit = norm_table.lookup(_ident(corpus=hashlib.sha256(
        open(corpus, "rb").read()).hexdigest()), [tables]).candidate
    out = str(tmp_path / "out")

    normed = _artifact(str(tmp_path / "n"), "n", residual=[3.0, 4.0])
    with pytest.raises(ValueError, match="backfill never overwrites"):
        norm_backfill.stamp_from_table(normed, "n", corpus, out, hit)
    other = _artifact(str(tmp_path / "o"), "o", model_id="org/other")
    with pytest.raises(ValueError, match="per-model measurement"):
        norm_backfill.stamp_from_table(other, "o", corpus, out, hit)
    moved = _artifact(str(tmp_path / "r"), "r", revision=OTHER_REV)
    with pytest.raises(ValueError, match="revision"):
        norm_backfill.stamp_from_table(moved, "r", corpus, out, hit)
    pooled = _artifact(str(tmp_path / "p"), "p", reading=mean_from_token(5))
    with pytest.raises(ValueError, match="reading position"):
        norm_backfill.stamp_from_table(pooled, "p", corpus, out, hit)
    small = _corpus(str(tmp_path / "small.jsonl"), texts=("a", "b"))
    with pytest.raises(ValueError, match="at least 4"):
        norm_backfill.stamp_from_table(_artifact(str(tmp_path / "s"), "s"),
                                       "s", small, out, hit)
    deep = _artifact(str(tmp_path / "d"), "d",
                     per_layer=((1.0, 0.0), (0.0, 1.0), (1.0, 1.0)))
    with pytest.raises(ValueError, match="wrong model family"):
        norm_backfill.stamp_from_table(deep, "d", corpus, out, hit)
    assert not os.path.exists(out)


def test_a_forced_remeasurement_that_disagrees_keeps_the_stored_table(
        tmp_path, monkeypatch):
    tables = str(tmp_path / "tables")
    corpus = _corpus(str(tmp_path / "neutral.jsonl"))
    monkeypatch.setattr(extractor, "activations", _measuring([1.0, 2.0], []))
    first = norm_backfill.backfill_norms(
        MODEL, _artifact(str(tmp_path / "a"), "a"), "a", corpus,
        str(tmp_path / "run-a"), table_directory=tables)
    before = open(first.table_path, "rb").read()
    monkeypatch.setattr(extractor, "activations", _measuring([1.0, 2.5], []))
    logged = []
    second = norm_backfill.backfill_norms(
        MODEL, _artifact(str(tmp_path / "b"), "b"), "b", corpus,
        str(tmp_path / "run-b"), table_directory=tables,
        table_directories=[tables], log=logged.append)
    assert open(first.table_path, "rb").read() == before
    assert _sidecar(second.run_directory, "b")["residualNormPerLayer"] == [1.0, 2.5]
    loud = [m for m in logged if "DISAGREEMENT" in m]
    assert loud and "in run-a on" in loud[0] and str(tmp_path / "run-b") in loud[0]


# --- the route: pinned revision, and a table hit as a plain controller job ------

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from steerlab_server.api import app as app_module  # noqa: E402
from steerlab_server.api.routes import ServiceState, build_router  # noqa: E402

client = TestClient(app_module.app)


def _wait(test_client, job_id):
    job = None
    for _ in range(200):
        job = test_client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(0.05)
    return job


def _workspace(tmp_path, monkeypatch, norms=(7.5, 8.25)):
    monkeypatch.setenv("STEERLAB_ROOT", str(tmp_path))
    monkeypatch.delenv("STEERLAB_RUN_ROOT", raising=False)
    monkeypatch.delenv("STEERLAB_LENS_LIBRARY_ROOT", raising=False)
    monkeypatch.setattr(extractor, "activations", _measuring(list(norms), []))
    _corpus(os.path.join(str(tmp_path), "prompts", "neutral.jsonl"))
    acquired = []

    @contextmanager
    def acquire(model_id, revision=None):
        acquired.append((model_id, revision))
        yield SimpleNamespace(model_id=model_id, revision=revision or REV,
                              dtype="float32", attn_implementation="eager")

    monkeypatch.setattr(app_module.state, "acquire_model", acquire)
    monkeypatch.setattr(app_module.state, "model",
                        SimpleNamespace(model_id="org/m", revision=OTHER_REV))
    return acquired


BODY = {"vectorID": "runs/legacy/fear", "neutralCorpusPath": "prompts/neutral.jsonl"}


def test_the_route_pins_the_records_own_revision(tmp_path, monkeypatch):
    acquired = _workspace(tmp_path, monkeypatch)
    _artifact(os.path.join(str(tmp_path), "runs", "legacy"))
    # The active model sits on another revision; the record's own wins.
    resp = client.post("/api/vectors/backfill-norms", json=BODY)
    assert resp.status_code == 200, resp.text
    job = _wait(client, resp.json()["jobId"])
    assert job["status"] == "succeeded", job
    assert acquired == [("org/m", REV)]
    run_dir = job["result"]["runDirectory"]
    assert json.load(open(os.path.join(run_dir, "config.json")))["revision"] == REV
    assert job["result"]["normsOrigin"] == "measured"
    assert job["result"]["tableLookup"]["state"] == "absent"
    assert job["result"]["normTable"].startswith(
        os.path.join(str(tmp_path), "runs", "norm-tables"))

    resp = client.post("/api/vectors/backfill-norms",
                       json={**BODY, "revision": OTHER_REV})
    assert resp.status_code == 400
    assert "Leave revision out" in resp.json()["detail"]


def test_a_stored_table_stamps_on_a_controller_with_no_session(tmp_path, monkeypatch):
    acquired = _workspace(tmp_path, monkeypatch)
    _artifact(os.path.join(str(tmp_path), "runs", "legacy"))
    job = _wait(client, client.post("/api/vectors/backfill-norms",
                                    json=BODY).json()["jobId"])
    assert job["status"] == "succeeded", job
    _artifact(os.path.join(str(tmp_path), "runs", "second"), "victim")

    # A controller with no GPU session refuses any model load; the table hit
    # is a plain controller-side job and needs none.
    monkeypatch.setenv("STEERLAB_SERVER_ROLE", "controller")
    monkeypatch.setenv("STEERLAB_METADATA_ROOT", str(tmp_path / "meta"))
    monkeypatch.setattr(extractor, "activations", _no_measurement)
    controller = FastAPI()
    controller.include_router(build_router(ServiceState()))
    controller_client = TestClient(controller)
    body = {**BODY, "vectorID": "runs/second/victim", "modelID": "org/m"}
    resp = controller_client.post("/api/vectors/backfill-norms", json=body)
    assert resp.status_code == 200, resp.text
    job = _wait(controller_client, resp.json()["jobId"])
    assert job["status"] == "succeeded", job
    result = job["result"]
    assert result["normsOrigin"] == "stored-table"
    assert result["tableLookup"]["state"] == "hit"
    assert acquired == [("org/m", REV)]            # only the first measurement
    sidecar = _sidecar(result["runDirectory"], "victim")
    assert sidecar["residualNormPerLayer"] == [7.5, 8.25]
    reference = {"store": "runRoot",
                 "fileName": os.path.basename(result["normTable"])}
    assert sidecar["normTable"]["table"] == reference
    config = json.load(open(os.path.join(result["runDirectory"], "config.json")))
    assert config["revision"] == REV
    assert config["notes"]["normsFrom"] == reference

    # remeasure skips the table, and a controller then refuses the load.
    resp = controller_client.post("/api/vectors/backfill-norms",
                                  json={**body, "remeasure": True})
    assert resp.status_code == 409
    assert resp.json()["detail"]["operation"] == "vector-norms"


# --- the engine CLI -----------------------------------------------------------------

def test_the_cli_stamps_from_a_table_without_loading_a_model(tmp_path, monkeypatch,
                                                             capsys):
    from steerlab_server import cli
    from steerlab_server.steering import model_loader
    monkeypatch.setenv("STEERLAB_ROOT", str(tmp_path))
    monkeypatch.delenv("STEERLAB_RUN_ROOT", raising=False)
    monkeypatch.delenv("STEERLAB_LENS_LIBRARY_ROOT", raising=False)
    _corpus(os.path.join(str(tmp_path), "prompts", "n.jsonl"))
    loads = []

    def load(model_id, revision=None, *, dtype=None, device=None):
        loads.append(revision)
        return SimpleNamespace(model_id=model_id, revision=revision, dtype="float32")

    monkeypatch.setattr(model_loader, "load", load)
    monkeypatch.setattr(model_loader, "resolve_device", lambda d=None: d or "cpu")
    monkeypatch.setattr(extractor, "activations", _measuring([1.0, 2.0], []))
    _artifact(os.path.join(str(tmp_path), "runs", "a"), "a")
    _artifact(os.path.join(str(tmp_path), "runs", "b"), "b")
    assert cli.main(["vectors", "backfill-norms", "runs/a/a",
                     "--corpus", "prompts/n.jsonl"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["normsOrigin"] == "measured" and first["normTable"]
    assert cli.main(["vectors", "backfill-norms", "runs/b/b",
                     "--corpus", "prompts/n.jsonl"]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["normsOrigin"] == "stored-table"
    assert second["normTable"] == first["normTable"]
    assert loads == [REV]
    assert cli.main(["vectors", "backfill-norms", "runs/b/b", "--corpus",
                     "prompts/n.jsonl", "--revision", OTHER_REV]) == 2
    assert "leave --revision out" in capsys.readouterr().err


# --- J-lens derive: born with norms -------------------------------------------------

torch = pytest.importorskip("torch")


@pytest.fixture()
def lens_env(tmp_path, monkeypatch):
    from tests.test_jlens_derive import _fake_model_snapshot, _stub_lens
    hub, _embed, _norm = _fake_model_snapshot(tmp_path, revision=REV)
    monkeypatch.setenv("HF_HUB_CACHE", hub)
    monkeypatch.delenv("STEERLAB_LENS_LIBRARY_ROOT", raising=False)
    root = str(tmp_path / "ws")
    corpus = _corpus(os.path.join(root, "prompts", "neutral", "corpus.jsonl"))
    return {"root": root, "lens": _stub_lens(tmp_path, root), "corpus": corpus,
            "tables": os.path.join(root, "runs", "norm-tables")}


GEMMA = "google/gemma-3-4b-it"


def _seed_table(env, norms):
    """A table measured once for a last-token direction on this model."""
    corpus_hash = hashlib.sha256(open(env["corpus"], "rb").read()).hexdigest()
    ident = norm_table.identity(model_id=GEMMA, revision=REV,
                                corpus_sha256=corpus_hash,
                                reading_position="last token",
                                substrate=vector_store.SUBSTRATE)
    return norm_table.store(ident, norms, measured_on={"dtype": "bfloat16"},
                            provenance={"runDirectory": "runs/the-measurement"},
                            corpus_text_count=4, directory=env["tables"])


def test_derive_with_a_stored_table_is_born_with_norms(lens_env):
    from steerlab_server.jlens import derive
    stored = _seed_table(lens_env, [5.0, 6.0, 7.0, 8.0])
    logged = []
    out = derive.derive_direction(lens_env["lens"].lensID, 7, model_id=GEMMA,
                                  revision=REV, root=lens_env["root"],
                                  neutral_corpus_path=lens_env["corpus"],
                                  log=logged.append)
    assert out["residualNormsPresent"] is True
    assert out["residualNorms"]["state"] == "hit"
    assert out["residualNorms"]["table"] == stored.path
    assert out["residualNorms"]["measuredInRun"] == "the-measurement"
    sidecar = _sidecar(out["runDirectory"], out["name"])
    assert sidecar["residualNormPerLayer"] == [5.0, 6.0, 7.0, 8.0]
    assert sidecar["residualNormSource"] == "neutral-corpus"
    assert sidecar["residualNormConvention"] == "perTextMean-v1"
    assert sidecar["normTable"]["tableFileSHA256"] == stored.file_sha256
    assert "normBackfill" not in sidecar and "readingPosition" not in sidecar
    assert any("stamped at derive time" in m for m in logged)
    vector_store.load(out["runDirectory"], out["name"])   # the load gate passes


def test_derive_without_a_table_is_unchanged_and_names_the_measurement(lens_env):
    from steerlab_server.jlens import derive
    plain = derive.derive_direction(lens_env["lens"].lensID, 7, model_id=GEMMA,
                                    revision=REV, root=lens_env["root"])
    missed = derive.derive_direction(lens_env["lens"].lensID, 7, model_id=GEMMA,
                                     revision=REV, root=lens_env["root"],
                                     neutral_corpus_path=lens_env["corpus"])
    assert "residualNorms" not in plain
    assert missed["residualNormsPresent"] is False
    assert missed["residualNorms"]["state"] == "absent"
    assert "vectors backfill-norms" in missed["residualNorms"]["message"]
    assert missed["residualNorms"]["measureCommand"].startswith(
        "steerlab-server vectors backfill-norms ")
    a = _sidecar(plain["runDirectory"], plain["name"])
    b = _sidecar(missed["runDirectory"], missed["name"])
    assert {k: v for k, v in a.items()} == {k: v for k, v in b.items()}


def test_a_derived_record_with_table_norms_makes_an_agent_with_no_backfill(
        lens_env, tmp_path, capsys, monkeypatch):
    """Derive with a stored table, then `agent create` in residual-norm units,
    with no backfill step in between."""
    from steerlab_server import client_cli
    from steerlab_server.jlens import derive
    _seed_table(lens_env, [5.0, 6.0, 7.0, 8.0])
    out = derive.derive_direction(lens_env["lens"].lensID, 7, model_id=GEMMA,
                                  revision=REV, root=lens_env["root"],
                                  neutral_corpus_path=lens_env["corpus"])
    if "STEERLAB_ROOT" in os.environ:
        monkeypatch.setenv("STEERLAB_ROOT", os.environ["STEERLAB_ROOT"])
    reference = os.path.relpath(os.path.join(out["runDirectory"], out["name"]),
                                lens_env["root"]).replace(os.sep, "/")
    digest = hashlib.sha256(open(os.path.join(
        lens_env["root"], reference + ".safetensors"), "rb").read()).hexdigest()
    args = ["agent", "create", "lens-agent", "--model", GEMMA, "--revision", REV,
            "--vector", reference, "--vector-sha256", digest, "--layer", "2",
            "--strength", "0.1", "--reason", "a lens direction",
            "--root", lens_env["root"], "--json"]
    assert client_cli.main(args) == 0
    preview = json.loads(capsys.readouterr().out)["result"]
    assert client_cli.main(args + ["--review-sha256", preview["reviewSHA256"]]) == 0
    written = json.loads(capsys.readouterr().out)["result"]
    assert written["path"].startswith("runs/model-variants/")


def test_attach_treats_a_derive_stamped_record_as_its_backfilled_copy(lens_env):
    """Attach answers a record born with table norms exactly as it answers a
    backfilled copy of the same direction: both attach."""
    from steerlab_server.experiment import experiment_store as es
    from steerlab_server.jlens import derive
    stored = _seed_table(lens_env, [5.0, 6.0, 7.0, 8.0])
    root = lens_env["root"]
    born = derive.derive_direction(lens_env["lens"].lensID, 7, model_id=GEMMA,
                                   revision=REV, root=root, name="born",
                                   neutral_corpus_path=lens_env["corpus"])
    plain = derive.derive_direction(lens_env["lens"].lensID, 7, model_id=GEMMA,
                                    revision=REV, root=root, name="copy")
    copy = norm_backfill.stamp_from_table(
        plain["runDirectory"], plain["name"], lens_env["corpus"],
        os.path.join(root, "runs", "20261220T000000-backfill-norms-copy"), stored)
    es.create("lens-study", model_id=GEMMA, revision=REV, root=root)

    def outcome(artifact_id, concept):
        reference = os.path.relpath(artifact_id, root).replace(os.sep, "/")
        try:
            es.attach_artifact("lens-study", concept, reference, root=root)
            return "attached"
        except es.ExperimentStoreError as exc:
            return str(exc).replace(reference, "<artifact>")

    first = outcome(os.path.join(born["runDirectory"], born["name"]), "born")
    second = outcome(copy.artifact_id, "copy")
    assert first == second == "attached"


def test_the_engine_cli_derive_takes_a_corpus(lens_env, monkeypatch, capsys):
    from steerlab_server import cli
    monkeypatch.setenv("STEERLAB_ROOT", lens_env["root"])
    monkeypatch.delenv("STEERLAB_RUN_ROOT", raising=False)
    _seed_table(lens_env, [5.0, 6.0, 7.0, 8.0])
    assert cli.main(["jlens", "derive", lens_env["lens"].lensID, GEMMA,
                     "--token-id", "7", "--revision", REV,
                     "--corpus", "prompts/neutral/corpus.jsonl"]) == 0
    captured = capsys.readouterr()
    out = json.loads(captured.out)
    assert out["residualNormsPresent"] is True
    assert "stamped at derive time" in captured.err
    assert cli.main(["jlens", "derive", lens_env["lens"].lensID, GEMMA,
                     "--token-id", "7", "--corpus", "prompts/absent.jsonl"]) == 2


def test_the_derive_route_takes_a_contained_corpus(lens_env, tmp_path, monkeypatch):
    monkeypatch.setenv("STEERLAB_ROOT", lens_env["root"])
    monkeypatch.delenv("STEERLAB_RUN_ROOT", raising=False)
    monkeypatch.setenv("STEERLAB_METADATA_ROOT", str(tmp_path / "meta"))
    _seed_table(lens_env, [5.0, 6.0, 7.0, 8.0])
    body = {"lensID": lens_env["lens"].lensID, "modelID": GEMMA, "tokenID": 7,
            "revision": REV, "neutralCorpusPath": "prompts/neutral/corpus.jsonl"}
    resp = client.post("/api/jlens/directions/derive", json=body)
    assert resp.status_code == 200, resp.text
    job = _wait(client, resp.json()["jobId"])
    assert job["status"] == "succeeded", job
    assert job["result"]["residualNormsPresent"] is True
    assert client.post("/api/jlens/directions/derive", json={
        **body, "neutralCorpusPath": "prompts/absent.jsonl"}).status_code == 404


def test_a_damaged_file_under_the_wanted_name_is_reported_never_replaced(tmp_path):
    directory = str(tmp_path / "tables")
    stored = _store(directory, [1.0, 2.0])
    with open(stored.path, "w", encoding="utf-8") as handle:
        handle.write("{not json")
    _age(stored.path)
    logged = []
    again = norm_table.store(_ident(), [1.0, 2.0], measured_on=stored.table["measuredOn"],
                             provenance={"runDirectory": "runs/later"}, corpus_text_count=4,
                             directory=directory, log=logged.append)
    assert again is None
    assert logged == [norm_table.damaged_message(stored.path)]
    assert os.path.basename(stored.path) in logged[0] and directory not in logged[0]
    assert open(stored.path, encoding="utf-8").read() == "{not json"


def test_where_hard_links_are_refused_the_first_writer_still_wins(tmp_path, monkeypatch):
    def no_links(_src, _dst):
        raise PermissionError(1, "Operation not permitted")
    monkeypatch.setattr(os, "link", no_links)
    directory = str(tmp_path / "tables")
    first = _store(directory, [1.0, 2.0, 3.0])
    assert first is not None and first.table["residualNormPerLayer"] == [1.0, 2.0, 3.0]
    before = open(first.path, "rb").read()
    again = norm_table.store(_ident(), [1.0, 2.0, 9.0], measured_on=first.table["measuredOn"],
                             provenance={"runDirectory": "runs/later"}, corpus_text_count=4,
                             directory=directory)
    assert again.path == first.path and open(first.path, "rb").read() == before
    assert norm_table.keep(before, str(tmp_path / "other"))[0] == "kept"
    assert norm_table.keep(before, str(tmp_path / "other"))[0] == "alreadyKept"
    assert sorted(os.listdir(directory)) == [os.path.basename(first.path)]


def test_a_controller_reads_the_table_folder_its_scheduler_jobs_keep_tables_in(tmp_path, monkeypatch):
    """The Slurm bundle carries the controller's profile spelling of the run
    root and lens library; the controller's own reads must name the same
    folders, even when it was started with an unexpanded run root."""
    from steerlab_server.api.executors import SlurmExecutor, SlurmResources
    monkeypatch.setenv("SL_TEST_SCRATCH", str(tmp_path / "scratch"))
    for key, value in [("STEERLAB_ROOT", str(tmp_path / "root")),
                       ("STEERLAB_RUN_ROOT", "$SL_TEST_SCRATCH/runs"),
                       ("STEERLAB_LENS_LIBRARY_ROOT", str(tmp_path / "library")),
                       ("STEERLAB_EXECUTOR", "slurm")]:
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    controller = norm_table.labelled_directories()
    bundle = SlurmExecutor().create_bundle(
        str(tmp_path / "bundle"), ["true"],
        resources=SlurmResources(walltime="01:00:00", use_srun=False))
    for key in ("STEERLAB_ROOT", "STEERLAB_RUN_ROOT", "STEERLAB_LENS_LIBRARY_ROOT", "STEERLAB_EXECUTOR"):
        monkeypatch.delenv(key, raising=False)
    for key, value in bundle.env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    job = norm_table.labelled_directories()
    assert job == controller == [
        ("library", str(tmp_path / "library" / norm_table.DIRECTORY)),
        ("runRoot", str(tmp_path / "scratch" / "runs" / norm_table.DIRECTORY))]


def test_a_lookup_message_names_tables_by_file_name_only(tmp_path):
    directory = str(tmp_path / "tables")
    _store(directory, [1.0, 2.0], dtype="bfloat16")
    hit = norm_table.lookup(_ident(), [directory])
    assert hit.state == "hit" and os.path.basename(hit.candidate.path) in hit.message
    _store(directory, [1.0, 3.0], dtype="float32")
    found = norm_table.lookup(_ident(), [directory])
    assert found.state == "ambiguous"
    assert str(tmp_path) not in hit.message and str(tmp_path) not in found.message
