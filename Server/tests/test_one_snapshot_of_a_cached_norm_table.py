"""One run uses one snapshot of a cached residual-norm table, and a number no
table can hold is damage (ninth review, N1).

A store's file replaced while a job was using it gave a vector stamped from
one table, an exported table with other norms, and two digests in one report.
The bytes that were inspected are now the bytes that stamp, the bytes that
are exported, and the bytes every digest names, and the run says that the
store's file changed. The job still completes. No model is loaded.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from steerlab_server.experiment import vector_norms
from steerlab_server.steering import extractor, norm_backfill, norm_table
from tests.test_norms_hardening import (_config, _execute, _ident, _kept_table, _place, _post, _raw_table,
                                        _wait, root, route)  # noqa: F401 - root and route are fixtures
from tests.test_vector_norms import CORPUS, SOURCE, _no_activations, _vector
from test_a_sweep_from_before_the_answer_rules import _engine_at

BASE_ENGINE = "82b4b14d"
HUGE = int("9" * 401)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _replace(path, norms=(55.0, 66.0, 77.0)):
    """Another valid table of the same identity, put under the same name."""
    table = json.loads(path.read_bytes())
    table.update(residualNormPerLayer=list(norms), layerCount=len(norms))
    incoming = path.with_name("incoming")
    incoming.write_text(json.dumps(table))
    os.replace(incoming, path)


def _after(monkeypatch, owner, name, action):
    """Run ``action`` once, right after the real ``owner.name`` returns."""
    real, done = getattr(owner, name), []

    def wrapped(*args, **kwargs):
        out = real(*args, **kwargs)
        if not done:
            done.append(1)
            action()
        return out
    monkeypatch.setattr(owner, name, wrapped)


@pytest.mark.parametrize("step", ["stamp_from_table", "_write_artifact"])
def test_a_table_replaced_during_a_job_leaves_one_table_in_its_outputs(root, tmp_path, monkeypatch, step):
    stored = _kept_table(root, monkeypatch)
    used = stored.read_bytes()
    monkeypatch.setattr(extractor, "activations", _no_activations)
    monkeypatch.setattr(vector_norms, "load", lambda config, log: pytest.fail("a model was loaded"))
    _plan, result, report = _execute(
        root, tmp_path, monkeypatch, "swap",
        between=lambda: _after(monkeypatch, norm_backfill, step, lambda: _replace(stored)))
    run = Path(result["runDirectory"])
    record = json.loads((run / "unlike.json").read_text())
    assert record["residualNormPerLayer"] == [5.0, 6.0]
    assert (run / vector_norms.TABLE).read_bytes() == used
    assert (report["table"]["fileSHA256"] == report["plan"]["actualTable"]["fileSHA256"]
            == record["normTable"]["tableFileSHA256"] == _sha(used))
    # The plan's table was the one used, so nothing changed since the plan;
    # the store's file did, and the report says so.
    assert report["plan"]["changedSincePlan"] is False
    changed = report["retainedTable"]
    assert changed["changedDuringRun"] is True and changed["differs"] is True
    assert changed["fileSHA256"] == _sha(stored.read_bytes()) != _sha(used)
    assert "changed while this run was using it" in changed["message"] and _sha(used) in changed["message"]
    assert str(root) not in json.dumps(changed)
    assert result["retainedTable"] == changed
    assert result["normTableKept"]["state"] == "differs"


def test_a_table_removed_during_a_job_does_not_fail_it(root, monkeypatch):
    stored = _kept_table(root, monkeypatch)
    used = stored.read_bytes()
    _vector(root)
    _after(monkeypatch, norm_backfill, "stamp_from_table", stored.unlink)
    result = vector_norms.measure(_config(root), root=root, log=lambda _m: None)
    assert (Path(result["runDirectory"]) / vector_norms.TABLE).read_bytes() == used
    assert result["retainedTable"]["fileSHA256"] is None
    assert "could no longer be read" in result["retainedTable"]["message"]


@pytest.mark.parametrize("way", ["route", "cli"])
def test_a_table_replaced_during_a_direct_stamp_is_not_named_as_the_source(root, monkeypatch, route, capsys, way):
    from steerlab_server import cli
    stored = _kept_table(root, monkeypatch)
    used = stored.read_bytes()
    _vector(root)
    monkeypatch.setattr(extractor, "activations", _no_activations)
    _after(monkeypatch, norm_backfill, "_write_artifact", lambda: _replace(stored))
    if way == "route":
        job = _wait(_post({"vectorID": SOURCE}).json()["jobId"])
        assert job["status"] == "succeeded", job
        result = job["result"]
    else:
        capsys.readouterr()
        assert cli.main(["vectors", "backfill-norms", SOURCE, "--corpus", CORPUS]) == 0
        result = json.loads(capsys.readouterr().out)
    record = json.loads(Path(result["artifact"] + ".json").read_text())
    assert record["residualNormPerLayer"] == [5.0, 6.0]
    assert record["normTable"]["tableFileSHA256"] == _sha(used)
    assert result["normsOrigin"] == "stored-table" and result["normTable"] is None
    assert result["retainedTable"]["changedDuringRun"] is True
    assert result["retainedTable"]["fileSHA256"] == _sha(stored.read_bytes())


def test_keeping_a_table_replaced_as_it_is_written_says_so(tmp_path, monkeypatch):
    data = json.dumps(_raw_table()).encode()
    path = tmp_path / norm_table.file_name(_raw_table())
    _after(monkeypatch, norm_table, "write_once", lambda: _replace(path))
    state, candidate = norm_table.keep(data, str(tmp_path))
    assert state == "differs" and candidate.file_sha256 == _sha(path.read_bytes()) != _sha(data)


@pytest.mark.parametrize("text", [
    pytest.param(json.dumps(_raw_table(residualNormPerLayer=[1.0, HUGE])), id="norm-401-digits"),
    pytest.param(json.dumps(_raw_table()).replace("[1.0, 2.0]", "[1.0, " + "9" * 5000 + "]"), id="norm-5000-digits"),
    pytest.param(json.dumps(_raw_table(layerCount=HUGE)), id="layerCount-401-digits"),
    pytest.param(json.dumps(_raw_table()).replace('"schemaVersion": 1', '"schemaVersion": ' + "9" * 5000),
                 id="schema-5000-digits"),
    pytest.param(json.dumps(_raw_table(measuredOn={"dtype": float("inf")})), id="infinite-metadata"),
])
def test_a_number_no_table_can_hold_is_damage_even_when_just_written(tmp_path, text):
    path = _place(tmp_path, _raw_table(), age=0)
    path.write_text(text)
    found = norm_table.lookup(_ident(), [str(tmp_path)])
    assert found.state == "absent" and found.unusable == [(path.name, "damaged")]
    assert norm_table.damaged_message(path.name) in found.message


def test_a_401_digit_norm_is_damage_in_preflight_the_route_and_the_cli(root, monkeypatch, route, capsys):
    from types import SimpleNamespace
    from steerlab_server import cli
    from steerlab_server.steering import model_loader
    from tests.test_norms_hardening import FAKE
    stored = _kept_table(root, monkeypatch)
    _replace(stored, (5.0, HUGE))
    damaged = stored.read_bytes()
    _vector(root)
    message = norm_table.damaged_message(stored.name)
    review = vector_norms.preflight(_config(root), root)
    assert review["modelLoad"] == "required" and review["tableLookup"]["state"] == "absent"
    assert message in review["tableLookup"]["message"]
    job = _wait(_post({"vectorID": SOURCE}).json()["jobId"])
    assert job["status"] == "succeeded", job
    assert job["result"]["normsOrigin"] == "measured" and message in job["result"]["tableLookup"]["message"]
    monkeypatch.setattr(model_loader, "load", lambda *a, **k: SimpleNamespace(**vars(FAKE)))
    monkeypatch.setattr(model_loader, "resolve_device", lambda d=None: d or "cpu")
    capsys.readouterr()
    assert cli.main(["vectors", "backfill-norms", SOURCE, "--corpus", CORPUS]) == 0
    assert message in json.loads(capsys.readouterr().out)["tableLookup"]["message"]
    assert stored.read_bytes() == damaged


# --- guard: an ordinary hit writes what it wrote before --------------------------------

HIT = '''
import datetime as real, sys, time, uuid
from types import SimpleNamespace
from steerlab_server.experiment import run_config, vector_norms
from steerlab_server.steering import norm_backfill, norm_table
root, corpus_sha, revision = sys.argv[1:]
moment = real.datetime(2026, 1, 1, tzinfo=real.timezone.utc)
fixed = SimpleNamespace(now=lambda tz=None: moment)
for module in (run_config, norm_backfill, norm_table):
    module.datetime = fixed
run_config.engine_version = lambda: "pinned"
uuid.uuid4 = lambda: SimpleNamespace(hex="0" * 32)
time.monotonic = lambda: 0.0
config = vector_norms.VectorNormsConfig.from_dict({
    "modelID": "org/m", "revision": revision, "vectorArtifact": "%s",
    "neutralCorpus": {"path": "%s", "sha256": corpus_sha}})
print(vector_norms.measure(config, root=root, log=lambda m: None)["runDirectory"])
''' % (SOURCE, CORPUS)


def test_an_ordinary_table_hit_writes_the_same_bytes_as_before(root, tmp_path, tmp_path_factory, monkeypatch):
    """Guard: passes before and after. Clocks, run id, and build name are
    pinned in both engines; every file of the run folder is compared."""
    base, _driver = _engine_at(tmp_path_factory, BASE_ENGINE)
    from tests.test_vector_norms import REV
    _kept_table(root, monkeypatch)
    _vector(root)
    written = []
    for engine in (str(Path(vector_norms.__file__).resolve().parents[2]), base):
        done = subprocess.run([sys.executable, "-c", HIT, str(root), _sha((root / CORPUS).read_bytes()), REV],
                              cwd=engine, env={**os.environ, "PYTHONPATH": engine},
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        run = Path(done.stdout.strip())
        written.append({p.name: p.read_bytes() for p in run.iterdir()})
        run.rename(tmp_path / f"set-aside-{len(written)}")
    assert set(written[0]) == {"unlike.json", "unlike.safetensors", *vector_norms.RUN_FILES}
    assert written[0] == written[1]
