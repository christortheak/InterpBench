"""POST /api/load/stream — the SSE model-load route (2026-07-17).

The synchronous /api/load shows a static "loading…" for minutes and races the
client's request timeout on slow-storage cold loads. The stream route reuses
the _locked_sse machinery: a status preamble, elapsed-time heartbeats, in-band
error events, and a terminal `done` carrying the sync route's payload.
"""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from steerlab_server.api import model_registry  # noqa: E402
from steerlab_server.api.routes import ServiceState, build_router  # noqa: E402


def _fake_model():
    return SimpleNamespace(model_id="org/tiny", revision="r1", device="cpu",
                           num_layers=2, hidden_size=8, context_window=128)


def _app(tmp_path, monkeypatch, loader, *, needs_download=False):
    monkeypatch.setenv("STEERLAB_JOBS_DB", str(tmp_path / "jobs.sqlite"))
    monkeypatch.setattr(model_registry.model_loader, "available_devices",
                        lambda: ["cpu"])
    monkeypatch.setattr(model_registry.model_loader, "load", loader)
    # Hermetic by default: the fake model reads as locally cached, so the
    # route never consults hub metadata (a network reach) in unit tests.
    monkeypatch.setattr(model_registry.model_loader, "needs_hub_download",
                        lambda model_id, revision=None: needs_download)
    state = ServiceState()
    app = FastAPI()
    app.include_router(build_router(state))
    return TestClient(app), state


def test_load_stream_announces_loads_and_ends_with_the_sync_payload(
        tmp_path, monkeypatch):
    client, state = _app(
        tmp_path, monkeypatch,
        lambda model_id, revision=None, dtype="auto", device=None: _fake_model())
    resp = client.post("/api/load/stream", json={"model": "org/tiny"})
    assert resp.status_code == 200
    # Preamble names the cold load, completion names the device, and the
    # terminal done carries exactly what the sync /api/load returns.
    assert "not loaded yet" in resp.text
    assert "loaded on cpu" in resp.text
    assert '"done": true' in resp.text
    assert '"modelID": "org/tiny"' in resp.text
    assert '"numLayers": 2' in resp.text
    assert resp.text.index("not loaded yet") < resp.text.index('"done"')
    # The model is published exactly as a sync load would have left it.
    assert state.model is not None and state.model.model_id == "org/tiny"

    # Already resident → the preamble says so instead of predicting minutes.
    resp = client.post("/api/load/stream", json={"model": "org/tiny"})
    assert "already resident" in resp.text
    assert '"done": true' in resp.text


def test_load_stream_heartbeats_carry_the_loader_phase(tmp_path, monkeypatch):
    # "43s elapsed" alone told the live researcher nothing about WHICH phase
    # was eating the minutes (2026-07-17: a silent device copy ran 10+ min).
    # Heartbeats must carry the loader's current phase text.
    import time as _time
    from steerlab_server.steering import model_loader as loader_mod

    monkeypatch.setenv("STEERLAB_SSE_HEARTBEAT_SECONDS", "0.05")

    def slow_load(model_id, revision=None, dtype="auto", device=None):
        loader_mod._set_phase("moving 8.0 GiB to cuda:0 — cold pages stream "
                              "off disk here")
        _time.sleep(0.3)
        loader_mod._set_phase(None)
        return _fake_model()

    client, _state = _app(tmp_path, monkeypatch, slow_load)
    resp = client.post("/api/load/stream", json={"model": "org/tiny"})
    assert resp.status_code == 200
    assert "elapsed; moving 8.0 GiB to cuda:0" in resp.text
    assert '"done": true' in resp.text


def test_load_stream_announces_a_download_with_its_size_and_the_cancel_route(
        tmp_path, monkeypatch):
    # Field incident 2026-08-29: selecting an uncached 27B silently began a
    # ~55 GB hub download inside the load, with nothing telling the client
    # what was about to happen or how to stop it. The FIRST event now states
    # the download, its hub-metadata size, and the cancel route.
    from steerlab_server.api import model_install
    monkeypatch.setattr(model_install, "estimated_download_bytes",
                        lambda model_id, revision=None: 55_000_000_000)
    client, _state = _app(
        tmp_path, monkeypatch,
        lambda model_id, revision=None, dtype="auto", device=None: _fake_model(),
        needs_download=True)
    resp = client.post("/api/load/stream", json={"model": "org/tiny"})
    assert resp.status_code == 200
    first_event = json.loads(resp.text.split("\n\n")[0].removeprefix("data: "))
    assert first_event["willDownload"] is True
    assert first_event["downloadBytes"] == 55_000_000_000
    assert "~55.0 GB" in first_event["status"]
    assert "POST /api/models/load/cancel" in first_event["status"]
    assert '"done": true' in resp.text  # the load itself still completes


def test_load_stream_says_unknown_size_when_hub_metadata_is_unreachable(
        tmp_path, monkeypatch):
    # The estimate is best-effort by contract — its absence must neither
    # block the load nor silently drop the download warning.
    from steerlab_server.api import model_install
    monkeypatch.setattr(model_install, "estimated_download_bytes",
                        lambda model_id, revision=None: None)
    client, _state = _app(
        tmp_path, monkeypatch,
        lambda model_id, revision=None, dtype="auto", device=None: _fake_model(),
        needs_download=True)
    resp = client.post("/api/load/stream", json={"model": "org/tiny"})
    first_event = json.loads(resp.text.split("\n\n")[0].removeprefix("data: "))
    assert first_event["willDownload"] is True
    assert first_event["downloadBytes"] is None
    assert "an unknown size" in first_event["status"]


def test_load_stream_reports_failures_in_band(tmp_path, monkeypatch, capsys):
    def boom(model_id, revision=None, dtype="auto", device=None):
        raise model_registry.model_loader.ModelLoadError("no such model")

    client, state = _app(tmp_path, monkeypatch, boom)
    resp = client.post("/api/load/stream", json={"model": "org/missing"})
    assert resp.status_code == 200  # SSE: failures are in-band events
    assert '"error"' in resp.text and "no such model" in resp.text
    assert '"done": true' not in resp.text
    assert state.model is None
    # The failure also leaves a durable stderr traceback (engineer review
    # 2026-07-17): a dropped tunnel must not erase the only diagnostic.
    assert "ModelLoadError" in capsys.readouterr().err


def test_capability_snapshot_advertises_load_stream():
    from steerlab_server.api.profile import capability_snapshot
    assert capability_snapshot()["chat"]["loadStream"] is True


# --- allowDownload: false (a load that may not download) -----------------------


def _counting_loader(calls, error=None):
    def loader(model_id, revision=None, dtype="auto", device=None):
        calls.append(model_registry.model_loader.loads_cache_only())
        if error is not None:
            raise error
        return _fake_model()
    return loader


@pytest.mark.parametrize("route", ["/api/load", "/api/load/stream"])
def test_a_load_sent_without_leave_to_download_is_refused_before_anything_loads(
        tmp_path, monkeypatch, route):
    calls = []
    client, state = _app(tmp_path, monkeypatch, _counting_loader(calls),
                         needs_download=True)
    resp = client.post(route, json={"model": "org/tiny", "revision": "r1",
                                    "allowDownload": False})
    # A refusal with a code, before the stream begins: nothing was loaded.
    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["code"] == "modelNotCached"
    assert detail["modelID"] == "org/tiny" and detail["revision"] == "r1"
    assert "nothing was fetched" in detail["reason"]
    assert "allowDownload true" in detail["repairAction"]
    assert calls == [] and state.model is None
    # With leave to download, and with the key absent (every client from
    # before it), the load runs as it always did, outside the block.
    for body in ({"model": "org/tiny", "allowDownload": True},
                 {"model": "org/tiny"}):
        state.registry.unload_all()
        state.model = None
        assert client.post(route, json=body).status_code == 200
    assert calls == [False, False]


@pytest.mark.parametrize("route", ["/api/load", "/api/load/stream"])
def test_a_cached_model_loads_without_leave_and_the_loader_is_held_to_the_cache(
        tmp_path, monkeypatch, route):
    calls = []
    client, state = _app(tmp_path, monkeypatch, _counting_loader(calls))
    resp = client.post(route, json={"model": "org/tiny", "allowDownload": False})
    assert resp.status_code == 200
    # The loader ran inside the block that keeps it from the hub.
    assert calls == [True]
    assert state.model is not None


def test_a_cache_that_changes_after_the_check_is_a_refusal_on_the_plain_route(
        tmp_path, monkeypatch):
    loader_mod = model_registry.model_loader
    calls = []
    client, state = _app(tmp_path, monkeypatch, _counting_loader(
        calls, loader_mod.ModelNotCached("'org/tiny' is not whole in this "
                                         "engine's cache")))
    resp = client.post("/api/load", json={"model": "org/tiny",
                                          "allowDownload": False})
    assert resp.status_code == 409
    assert resp.json()["detail"]["code"] == "modelNotCached"
    assert calls == [True] and state.model is None


def test_a_cache_that_changes_after_the_check_is_a_refusal_inside_the_stream(
        tmp_path, monkeypatch, capsys):
    loader_mod = model_registry.model_loader
    calls = []
    client, state = _app(tmp_path, monkeypatch, _counting_loader(
        calls, loader_mod.ModelNotCached("'org/tiny' is not whole in this "
                                         "engine's cache")))
    resp = client.post("/api/load/stream", json={"model": "org/tiny",
                                                 "allowDownload": False})
    # The stream had begun, so the refusal is an event: the status the plain
    # route gives, and the code a client reads it by.
    assert resp.status_code == 200
    events = [json.loads(line[5:]) for line in resp.text.splitlines()
              if line.startswith("data:")]
    (refused,) = [event for event in events if "error" in event]
    assert refused["errorStatus"] == 409
    assert refused["code"] == "modelNotCached"
    assert "not whole" in refused["error"]
    assert calls == [True] and state.model is None
    capsys.readouterr()


def test_a_stream_that_may_not_download_does_not_ask_the_hub_how_large_it_is(
        tmp_path, monkeypatch, capsys):
    # The refusal before the stream reads the cache once, and the preamble
    # reads it again. A cache that changes between the two is the load's to
    # refuse: the preamble does not announce a download, and the hub is not
    # asked for the size of one.
    from steerlab_server.api import model_install
    loader_mod = model_registry.model_loader
    calls = []
    client, state = _app(tmp_path, monkeypatch, _counting_loader(
        calls, loader_mod.ModelNotCached("'org/tiny' is not whole in this "
                                         "engine's cache")))
    answers = iter([False, True])
    monkeypatch.setattr(loader_mod, "needs_hub_download",
                        lambda *args, **kwargs: next(answers, True))
    asked = []
    monkeypatch.setattr(model_install, "estimated_download_bytes",
                        lambda *args, **kwargs: asked.append(args))
    resp = client.post("/api/load/stream", json={"model": "org/tiny",
                                                 "allowDownload": False})
    assert resp.status_code == 200
    events = [json.loads(line[5:]) for line in resp.text.splitlines()
              if line.startswith("data:")]
    assert asked == []
    assert not any(event.get("willDownload") for event in events)
    (refused,) = [event for event in events if "error" in event]
    assert refused["code"] == "modelNotCached"
    capsys.readouterr()


@pytest.mark.parametrize("residency", ["ready", "loading"])
def test_a_model_already_in_memory_or_on_its_way_is_not_this_requests_to_fetch(
        tmp_path, monkeypatch, residency):
    calls = []
    client, state = _app(tmp_path, monkeypatch, _counting_loader(calls),
                         needs_download=True)
    monkeypatch.setattr(state.registry, "residency",
                        lambda *args, **kwargs: residency)
    resp = client.post("/api/load", json={"model": "org/tiny",
                                          "allowDownload": False})
    assert resp.status_code == 200


def test_capability_snapshot_advertises_a_load_without_download():
    from steerlab_server.api.profile import capability_snapshot
    assert capability_snapshot()["chat"]["loadWithoutDownload"] is True
