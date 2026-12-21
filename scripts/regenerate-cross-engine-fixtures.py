#!/usr/bin/env python3
"""Regenerate the committed cross-engine fixtures under Tests/Fixtures/cross-engine.

These fixtures are PRODUCED BY THE PYTHON ENGINE and CONSUMED BY THE SWIFT
TESTS. That direction is the point (B1): a Swift test that hand-writes what it
believes the server emits pins the Swift author's belief, not the server's
behaviour — and the two agent-discovery bugs fixed on 2026-07-26 were both
exactly that belief drifting out of date. Because these bytes come from the
real producer, drift surfaces as a fixture diff in review rather than as a
green test suite over a broken seam.

Run from the repo root:

    Server/.venv.nosync/bin/python scripts/regenerate-cross-engine-fixtures.py

then run the Swift suite. A fixture diff means one engine changed its
contract: decide deliberately whether the other should follow.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import sys
import tempfile
import warnings

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "Server"))

FIXTURES = os.path.join(REPO, "Tests", "Fixtures", "cross-engine")


def _write(path: str, payload) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"wrote {os.path.relpath(path, REPO)}")


def promotion_keys() -> None:
    """The idempotency key both engines must agree on.

    Alphas deliberately span the shapes that could diverge between Python's
    ``repr`` and Swift's ``description``: plain decimals, a value with a long
    binary expansion, an integral value, and an exponent-formatted one."""
    from steerlab_server.experiment import promote

    cases = []
    for label, alpha in (
        ("plain", 0.4),
        ("two-places", 0.05),
        ("long-expansion", 0.1 + 0.2),
        ("integral", 1.0),
        ("small-exponent", 0.00001),
        ("negative", -0.35),
    ):
        payload = {
            "experiment": "virtue-extraction-study",
            "experimentHash": "a" * 64,
            "concept": "practicalwisdom",
            "sweepRun": "20260726T162230362-exp-pw-sweep",
            "winningCell": {"layer": 41, "alpha": alpha},
            "vectorArtifactID": "runs/20260726T000001000-extract/practicalwisdom",
            "vectorArtifactHash": "d" * 64,
            "promotedBy": "criterion",
            "agentName": "pw-agent",
        }
        cases.append({
            "label": label,
            "input": payload,
            "key": promote.promotion_key(
                experiment=payload["experiment"],
                experiment_hash=payload["experimentHash"],
                concept=payload["concept"],
                sweep_run=payload["sweepRun"],
                layer=payload["winningCell"]["layer"],
                alpha=payload["winningCell"]["alpha"],
                vector_artifact_id=payload["vectorArtifactID"],
                vector_artifact_hash=payload["vectorArtifactHash"],
                promoted_by=payload["promotedBy"],
                agent_name=payload["agentName"]),
        })
    # A promotion with no sweep run at all (hand-created lineage) must also
    # agree — `null` is a distinct canonical form from the empty string.
    payload = {
        "experiment": "e", "experimentHash": "b" * 64, "concept": "fear",
        "sweepRun": None, "winningCell": {"layer": 3, "alpha": 0.4},
        "vectorArtifactID": "runs/x/fear", "vectorArtifactHash": None,
        "promotedBy": "manualOverride", "agentName": "hand-agent",
    }
    cases.append({
        "label": "no-sweep-run",
        "input": payload,
        "key": promote.promotion_key(
            experiment="e", experiment_hash="b" * 64, concept="fear",
            sweep_run=None, layer=3, alpha=0.4,
            vector_artifact_id="runs/x/fear", promoted_by="manualOverride",
            agent_name="hand-agent"),
    })
    # Non-ASCII names (2026-07-27): the canonical form is RAW UTF-8
    # (ensure_ascii=False, the recipe-identity house convention). Python's
    # json.dumps default \uXXXX-escaped these while Swift passed them
    # through raw, so an accented concept name produced DIFFERENT keys per
    # engine and an imported server agent was re-minted as a duplicate.
    for label, concept, agent in (
        ("non-ascii-accent", "résilience", "sagesse-pratique-agent"),
        ("non-ascii-smart-quote", "judge’s-temperament", "l’agent"),
        ("non-ascii-cjk", "勇気", "勇気-agent"),
    ):
        payload = {
            "experiment": "étude-vertu", "experimentHash": "c" * 64,
            "concept": concept,
            "sweepRun": "20260727T000000000-exp-vertu-sweep",
            "winningCell": {"layer": 21, "alpha": 0.4},
            "vectorArtifactID": f"runs/20260727T000001000-extract/{concept}",
            "vectorArtifactHash": "e" * 64,
            "promotedBy": "criterion", "agentName": agent,
        }
        cases.append({
            "label": label,
            "input": payload,
            "key": promote.promotion_key(
                experiment=payload["experiment"],
                experiment_hash=payload["experimentHash"],
                concept=concept,
                sweep_run=payload["sweepRun"],
                layer=21, alpha=0.4,
                vector_artifact_id=payload["vectorArtifactID"],
                vector_artifact_hash=payload["vectorArtifactHash"],
                promoted_by="criterion", agent_name=agent),
        })
    _write(os.path.join(FIXTURES, "promotion-keys.json"), cases)


def server_minted_agent() -> None:
    """A real agent artifact, minted by the server's own ``save_variant``.

    The Swift importer/discovery tests read THIS — the actual on-disk layout
    and filename the Python engine produces — rather than a Swift author's
    reconstruction of it."""
    from steerlab_server.experiment import model_variant

    workspace = tempfile.mkdtemp(prefix="steerlab-fixture-")
    try:
        variant = model_variant.ModelVariant(
            name="neuroticism-agent",
            base_model_id="mlx-community/gemma-3-27b-it-8bit",
            base_revision="c" * 40,
            injections=[{
                "concept": "neuroticism",
                # Workspace-RELATIVE, exactly as `promote` writes it.
                "vectorArtifactID":
                    "runs/20260726T000001000-extract/neuroticism",
                "layer": 41, "alpha": 0.1}],
            band_width=1,
            alpha_in_norm_units=True,
            prompt_mode="chatAssistant",
            qwen_thinking_enabled=False,
            temperature=0.0,
            system_prompt="",
            created_at="2026-07-26T00:00:00Z",
            promotion={
                "experiment": "bigfive-study",
                "experimentHash": "a" * 64,
                "promotedAt": "2026-07-26T00:00:00Z",
                "promotedBy": "criterion",
                "winningCell": {"layer": 41, "alpha": 0.1},
                "substrate": "python-hf-transformers",
                "appVersion": "steerlab-server (fixture)",
            })
        saved = model_variant.save_variant(variant, workspace)
        run_dir = saved["runDirectory"]

        # Capture the LAYOUT, not just the payload: which directory shape and
        # which filename the server chose, plus the run-type stamp Swift's
        # discovery keys on.
        with open(saved["path"], encoding="utf-8") as handle:
            artifact = json.load(handle)
        with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as handle:
            config = json.load(handle)
        # The timestamp in the directory name varies per regeneration, and a
        # fixture that churns on every run teaches reviewers to ignore its
        # diffs — which is the opposite of the point. Record the STABLE part
        # (everything after the stamp) and the stamp's length.
        basename = os.path.basename(run_dir)
        stamp, _, _ = basename.partition("-")
        _write(os.path.join(FIXTURES, "server-minted-agent.json"), {
            "note": "produced by Server model_variant.save_variant — do not "
                    "hand-edit; regenerate with "
                    "scripts/regenerate-cross-engine-fixtures.py",
            "runDirectorySuffix": basename[len(stamp):],
            "runDirectoryStampLength": len(stamp),
            "artifactFileName": os.path.basename(saved["path"]),
            "configRunType": config.get("runType"),
            "artifact": artifact,
        })
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def server_minted_adapter_agent() -> None:
    """A server-minted ADAPTER agent, embedded in a variant condition.

    Open-issues #11: ``steerlab-cli experiment verify`` failed
    ``DecodingError.keyNotFound: 'name'`` at
    ``variantConditions[0].artifact.adapters[0]`` on every study whose adapter
    agent came from the server/driver path, while ``steerlab-server experiment
    verify`` read the same manifest clean. The cause is here, in the bytes:
    the server carries adapter entries VERBATIM (``ModelVariant.adapters`` is a
    list of opaque dicts, unchanged by ``from_dict``/``to_dict``), so the shape
    the driver posted to ``POST /api/model-variant/save`` —
    ``{adapterDirectory, adapterHash, configHash}``, no ``name`` — is the shape
    on disk. Every server-side reader tolerates it
    (``adapter.get('name') or adapter.get('adapterDirectory')``); the Swift
    decoder required the key.

    The fixture therefore runs the REAL round trip (``from_dict`` →
    ``save_variant``) over the driver's body rather than asserting a Swift
    author's idea of it, and also records the ``variantConditions`` envelope
    Swift's manifest decoder walks to reach the adapter."""
    from steerlab_server.experiment import model_variant

    workspace = tempfile.mkdtemp(prefix="steerlab-fixture-")
    try:
        # The driver's request body, verbatim: no adapter `name`, no
        # `artifactPath` — only the directory and the two byte pins.
        body = {
            "name": "sympathy-lora-agent",
            "baseModelID": "google/gemma-3-27b-it",
            "baseRevision": "005ad3404e59",
            "adapters": [{
                "adapterDirectory": "adapters/sympathy-lora",
                "adapterHash": "d" * 64,
                "configHash": "e" * 64,
            }],
            "injections": [],
            "bandWidth": 1,
            "alphaInNormUnits": True,
            "promptMode": "chatAssistant",
            "qwenThinkingEnabled": False,
            "temperature": 0.0,
            "createdAt": "2026-08-16T00:00:00Z",
        }
        variant = model_variant.ModelVariant.from_dict(body)
        saved = model_variant.save_variant(variant, workspace)
        with open(saved["path"], encoding="utf-8") as handle:
            artifact = json.load(handle)
        _write(os.path.join(FIXTURES, "server-minted-adapter-agent.json"), {
            "note": "produced by Server model_variant.from_dict + "
                    "save_variant over the driver's POST body — do not "
                    "hand-edit; regenerate with "
                    "scripts/regenerate-cross-engine-fixtures.py",
            "artifact": artifact,
            # The envelope Swift decodes through to reach the adapter entry
            # (`ExperimentManifest.VariantCondition`), so the fixture pins the
            # whole path named in the failure, not just its last hop.
            # The run-directory timestamp varies per regeneration, and a
            # fixture that churns on every run teaches reviewers to ignore its
            # diffs. The condition's path is not what this fixture is about —
            # the ADAPTER ENTRY is — so it is pinned to a stable stand-in
            # while the artifact and its hash come from the real writer.
            "variantConditions": [{
                "name": "sympathy-agent",
                "artifactPath": ("runs/20260816T000000000-variant-"
                                 "sympathy-lora-agent/"
                                 "sympathy-lora-agent.json"),
                "artifactHash": saved["hash"],
                "artifact": artifact,
            }],
        })
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def scenario_diagnostics() -> None:
    """The D1 diagnostics arithmetic, over cases chosen to pin the decisions
    that are easy to get silently different between engines: tie handling in
    AUC, single-class behaviour, Wilson bounds at the ends of the scale, and
    what a perfectly-ranked-but-badly-thresholded direction looks like."""
    from steerlab_server.experiment import scenario_diagnostics as sd

    def case(label, projections, labels, threshold, **kw):
        scenarios = [{"id": f"s{i}", "text": f"scenario {i}"}
                     for i in range(len(projections))]
        report = sd.diagnostics(
            direction=[1.0, 0.0], scenarios=scenarios,
            projections=projections, labels=labels, threshold=threshold,
            class_means=kw.get("class_means", {"positive": 1.0, "negative": -1.0}),
            layer=kw.get("layer", 3), direction_norm=kw.get("direction_norm", 1.0))
        return {"label": label,
                "input": {"projections": projections, "labels": labels,
                          "threshold": threshold},
                "report": report}

    cases = [
        # Clean separation, threshold in the right place.
        case("separated", [2.0, 1.5, -1.5, -2.0], [True, True, False, False], 0.0),
        # THE case accuracy cannot express: ranking is perfect (AUC 1.0) but
        # the threshold sits above every point, so accuracy is at chance.
        case("ranked-but-misthresholded",
             [2.0, 1.5, -1.5, -2.0], [True, True, False, False], 5.0),
        # Every projection identical: AUC must be exactly 0.5, not 0 or 1
        # depending on comparison order.
        case("all-ties", [1.0, 1.0, 1.0, 1.0], [True, True, False, False], 1.0),
        # One class only: AUC is undefined, and any number would be an artefact.
        case("single-class", [1.0, 2.0, 3.0], [True, True, True], 0.0),
        # Perfectly wrong ranking.
        case("inverted", [-2.0, -1.5, 1.5, 2.0], [True, True, False, False], 0.0),
        # Small-N accuracy at the top of the scale — where a normal-approximation
        # interval would run past 1.0.
        case("perfect-small-n", [1.0, 2.0, -1.0, -2.0], [True, True, False, False], 0.0),
    ]
    _write(os.path.join(FIXTURES, "scenario-diagnostics.json"), cases)


def validation_layers() -> None:
    """The D4 precedence and clamping. Both engines must resolve the same
    layer from the same declaration, or a study validated on one substrate
    reads a different depth than the same study on the other."""
    from steerlab_server.experiment import validation_layer as vl

    cases = []
    for label, kwargs in (
        ("declared-index", dict(declared_layer=41, declared_fraction=None,
                                condition_layer=7, layer_count=62)),
        ("declared-fraction", dict(declared_layer=None, declared_fraction=0.66,
                                   condition_layer=7, layer_count=62)),
        # The legacy rule, preserved exactly: existing manifests keep their
        # numbers and therefore their content hashes.
        ("legacy-condition", dict(declared_layer=None, declared_fraction=None,
                                  condition_layer=7, layer_count=62)),
        ("legacy-mid-network", dict(declared_layer=None, declared_fraction=None,
                                    condition_layer=None, layer_count=62)),
        # Clamping at both ends.
        ("index-above-depth", dict(declared_layer=999, declared_fraction=None,
                                   condition_layer=None, layer_count=62)),
        ("fraction-one", dict(declared_layer=None, declared_fraction=1.0,
                              condition_layer=None, layer_count=62)),
        ("fraction-zero", dict(declared_layer=None, declared_fraction=0.0,
                               condition_layer=None, layer_count=62)),
        ("single-layer-model", dict(declared_layer=None, declared_fraction=0.5,
                                    condition_layer=None, layer_count=1)),
    ):
        r = vl.resolve(**kwargs)
        cases.append({"label": label, "input": kwargs,
                      "layer": r.layer, "source": r.source,
                      "depthFraction": r.depth_fraction})
    _write(os.path.join(FIXTURES, "validation-layers.json"), cases)


ABLATION_LAYER_COUNT = 12


def ablation_layer_cases() -> list[tuple[str, dict]]:
    """Declared ablation layers, as an agent's injection carries them, in the
    shapes the two engines once read differently: a list with gaps, an
    unsorted list, repeats, and layers the vector does not have."""
    def ablate(**fields):
        return {"concept": "fear", "layer": 5, "alpha": 0.5, "mode": "ablate",
                **fields}
    return [
        ("absent-means-every-layer", ablate()),
        ("empty-means-every-layer", ablate(layers=[])),
        ("non-contiguous", ablate(layers=[3, 7, 10])),
        ("unsorted", ablate(layers=[10, 3])),
        ("repeated", ablate(layers=[7, 3, 7])),
        ("single-layer", ablate(layers=[5])),
        ("both-ends", ablate(layers=[0, ABLATION_LAYER_COUNT - 1])),
        ("every-layer-listed",
         ablate(layers=list(reversed(range(ABLATION_LAYER_COUNT))))),
        ("partly-out-of-range", ablate(layers=[3, ABLATION_LAYER_COUNT])),
        ("all-out-of-range",
         ablate(layers=[ABLATION_LAYER_COUNT, ABLATION_LAYER_COUNT + 28])),
        ("negative", ablate(layers=[-1, 2])),
        # Steering ignores the list and steers its layer widened by the band.
        ("steering-ignores-layers",
         {"concept": "fear", "layer": 5, "alpha": 0.5,
          "layers": [0, ABLATION_LAYER_COUNT + 28]}),
    ]


def ablation_layer_cells(injection: dict, root: str) -> dict:
    """The layers this engine's agent cell builder
    (``model_variant.variant_injections``) ablates or steers for one
    injection, in the order it emits them, on a saved 12-layer vector under
    ``root`` — or the sentence it refuses with."""
    from steerlab_server.experiment import model_variant
    from steerlab_server.steering import vector_store

    run_dir = os.path.join(root, "runs", "fixture-extract")
    if not os.path.exists(os.path.join(run_dir, "fear.json")):
        os.makedirs(run_dir, exist_ok=True)
        sidecar = vector_store.SteeringVectorSidecar(
            modelID="test/model", concept="fear", stimulusSetHash="h" * 64,
            layerCount=ABLATION_LAYER_COUNT, hiddenSize=3,
            normsPerLayer=[1.0] * ABLATION_LAYER_COUNT,
            extractionDate="2026-10-19T00:00:00Z",
            extractionMethod="meanDifference", substrate=vector_store.SUBSTRATE)
        vector_store.save(
            vector_store.ConceptVectors(per_layer=[
                [float(layer + 1), 1.0, 0.0]
                for layer in range(ABLATION_LAYER_COUNT)]),
            sidecar, run_dir, "fear")
    variant = model_variant.ModelVariant(
        name="fear-ablation", base_model_id="test/model",
        injections=[{**injection,
                     "vectorArtifactID": os.path.join(run_dir, "fear")}],
        band_width=3, alpha_in_norm_units=False)
    with warnings.catch_warnings():
        # The uncentered preflight warns that no neutral mean is stored.
        warnings.simplefilter("ignore", UserWarning)
        try:
            cells = model_variant.variant_injections(variant, root=root)
        except ValueError as error:
            return {"refusal": str(error)}
    return {"layers": [cell.layer for cell in cells]}


def ablation_layers() -> None:
    """Which layers an agent's ablation covers, from its declared list. Both
    engines must ablate the same layers in the same order: exactly the listed
    ones, ascending and once each, never the span between the first and the
    last. A listed layer the vector does not have refuses with the same
    sentence on both (AblationLayerSubsetTests.swift)."""
    cases = []
    with tempfile.TemporaryDirectory() as root:
        for label, injection in ablation_layer_cases():
            cases.append({"label": label, "injection": injection,
                          **ablation_layer_cells(injection, root)})
    _write(os.path.join(FIXTURES, "ablation-layers.json"),
           {"bandWidth": 3, "layerCount": ABLATION_LAYER_COUNT,
            "cases": cases})


JLENS_ATTACH_MODEL = "org/lens-model"
JLENS_ATTACH_REVISION = "0123456789abcdef0123456789abcdef01234567"
JLENS_ATTACH_ARTIFACT = "runs/20261221T000000000-jlens-direction/unlike-id7"
#: Stand-in tensor bytes: attach hashes the tensor file and never parses it.
JLENS_ATTACH_TENSOR = b"jlens-direction-tensor-bytes"


def jlens_attach_sidecar() -> dict:
    """A derive-stamped lens record, as ``jlens/derive.py`` writes one when a
    stored residual-norm table matched: the ordinary sidecar, the flat lens
    keys, and the norms with their ``normTable`` block."""
    from steerlab_server.jlens import derive
    from steerlab_server.jlens.schemas import CANONICAL_READOUT, DIRECTION_CONVENTION
    from steerlab_server.steering import vector_store

    lens_sha = "a" * 64
    identity = derive.derivation_identity_hash(
        lens_id="lens-fixture", lens_source_hash=lens_sha,
        model_id=JLENS_ATTACH_MODEL, revision=JLENS_ATTACH_REVISION, token_id=7,
        direction_convention=DIRECTION_CONVENTION,
        readout_convention=CANONICAL_READOUT)
    vectors = vector_store.ConceptVectors(
        per_layer=[[1.0, 0.0], [0.0, 2.0], [3.0, 4.0], [1.0, 1.0]])
    sidecar = vector_store.SteeringVectorSidecar.make(
        model_id=JLENS_ATTACH_MODEL, concept="unlike-id7",
        stimulus_set_hash=derive.STIMULUS_PREFIX + identity, vectors=vectors,
        revision=JLENS_ATTACH_REVISION, extraction_method=derive.RECIPE_METHOD,
        residual_norm_per_layer=[5.0, 6.0, 7.0, 8.0],
        residual_norm_source="neutral-corpus").to_dict()
    sidecar.update({
        "extractionDate": "2026-12-21T00:00:00Z",
        "recipeMethod": derive.RECIPE_METHOD,
        "source": derive.SOURCE,
        "residualNormConvention": "perTextMean-v1",
        "neutralCorpusHash": "c" * 64,
        "normTable": {
            "table": {"store": "runRoot", "fileName": "f" * 64 + ".bfloat16_cpu_sdpa.json"},
            "tableFileSHA256": "d" * 64, "identitySHA256": "f" * 64,
            "tableLayerCount": 4, "measuredInRun": "vector-norms-unlike-0123456789ab"},
        "derivationIdentityHash": identity,
        "sourceLensID": "lens-fixture",
        "sourceLensCommit": None,
        "sourceLensSHA256": lens_sha,
        "sourceLensConfigSHA256": "b" * 64,
        "tokenID": 7,
        "tokenPiece": " Unlike",
        "directionConvention": DIRECTION_CONVENTION,
        "readoutConvention": CANONICAL_READOUT,
    })
    return sidecar


def _jlens_reidentified(sidecar: dict, *, token_id=None, revision=None) -> dict:
    """``sidecar`` with its identity and ``jlens:`` stimulus hash recomputed
    as a lenient reader would (``token_id`` and ``revision`` standing in for
    the record's own), so only a type or agreement check can refuse it."""
    from steerlab_server.jlens import derive

    identity = derive.derivation_identity_hash(
        lens_id=sidecar["sourceLensID"], lens_source_hash=sidecar["sourceLensSHA256"],
        model_id=sidecar["modelID"],
        revision=sidecar["revision"] if revision is None else revision,
        token_id=sidecar["tokenID"] if token_id is None else token_id,
        direction_convention=sidecar["directionConvention"],
        readout_convention=sidecar["readoutConvention"])
    return {**sidecar, "derivationIdentityHash": identity,
            "stimulusSetHash": derive.STIMULUS_PREFIX + identity}


def jlens_attach_cases() -> list[tuple[str, dict]]:
    """The records that attach (the derive-stamped one, and the same with its
    token id written 7.0), and the ones refused: no norms, no lens id, an
    identity that does not match, a token id that is not a whole JSON number
    (7.9, "7", true), and a nested block whose revision is not the record's
    own. Each refused type case hashes, by the old lenient reading, to the
    identity it records (pre-push review of 2026-12-21, H4)."""
    good = jlens_attach_sidecar()
    no_norms = {k: v for k, v in good.items()
                if k not in ("residualNormPerLayer", "residualNormSource",
                             "residualNormConvention", "neutralCorpusHash",
                             "normTable")}
    stripped = {k: v for k, v in good.items() if k != "sourceLensID"}
    other_token = {**good, "tokenID": 9}
    other_revision = "f" * 40
    nested = _jlens_reidentified(good, revision=other_revision)
    nested_block = {key: good.get(flat) for key, flat in (
        ("derivationIdentityHash", "derivationIdentityHash"), ("lensID", "sourceLensID"),
        ("lensSourceSHA256", "sourceLensSHA256"), ("tokenID", "tokenID"),
        ("tokenPiece", "tokenPiece"), ("modelRevision", "revision"),
        ("directionConvention", "directionConvention"),
        ("readoutConvention", "readoutConvention"))}
    nested_block.update(modelRevision=other_revision,
                        derivationIdentityHash=nested["derivationIdentityHash"])
    return [("derive-stamped", good), ("no-norms", no_norms),
            ("no-lens-id", stripped), ("identity-mismatch", other_token),
            ("token-id-whole-float", {**good, "tokenID": 7.0}),
            ("token-id-fraction", _jlens_reidentified({**good, "tokenID": 7.9}, token_id=7)),
            ("token-id-string", _jlens_reidentified({**good, "tokenID": "7"}, token_id=7)),
            ("token-id-boolean", _jlens_reidentified({**good, "tokenID": True}, token_id=1)),
            ("nested-revision-disagrees",
             {**good, "jlensSource": nested_block,
              "stimulusSetHash": nested["stimulusSetHash"]})]


def jlens_attach_text(sidecar: dict) -> str:
    """The sidecar file's exact text: the pin hashes these bytes, so both
    engines write the fixture's text verbatim rather than re-serializing."""
    return json.dumps(sidecar, indent=2, sort_keys=True) + "\n"


def jlens_attach_outcome(sidecar_text: str, root: str) -> dict:
    """What this engine's attach does with one sidecar file: the concept
    block it pins, or the sentence it refuses with."""
    from steerlab_server.experiment import experiment_store as es

    directory = os.path.join(root, os.path.dirname(JLENS_ATTACH_ARTIFACT))
    os.makedirs(directory, exist_ok=True)
    name = os.path.basename(JLENS_ATTACH_ARTIFACT)
    with open(os.path.join(directory, f"{name}.safetensors"), "wb") as handle:
        handle.write(JLENS_ATTACH_TENSOR)
    with open(os.path.join(directory, f"{name}.json"), "w", encoding="utf-8") as handle:
        handle.write(sidecar_text)
    if not os.path.exists(os.path.join(root, "experiments", "lens-study")):
        es.create("lens-study", model_id=JLENS_ATTACH_MODEL,
                  revision=JLENS_ATTACH_REVISION, root=root)
    try:
        d = es.attach_artifact("lens-study", "unlike", JLENS_ATTACH_ARTIFACT, root=root)
    except es.ExperimentStoreError as exc:
        return {"refusal": str(exc)}
    return {"concept": next(c for c in d["concepts"] if c["name"] == "unlike")}


#: Token pieces whose freeze advisory both engines must quote alike: control
#: characters, a quote, a backslash, DEL, and non-ASCII text.
JLENS_ADVISORY_PIECES = [" Unlike", "\n", "\t", "\"", "\\", "\x01", "\x7f", "caf\u00e9", "\U0001f642"]


def jlens_advisories(concept: dict) -> list[dict]:
    """The freeze advisory for the attached concept's pin with each of
    :data:`JLENS_ADVISORY_PIECES` as its token piece."""
    from steerlab_server.experiment import experiment_store as es

    out = []
    for piece in JLENS_ADVISORY_PIECES:
        pin = json.loads(json.dumps(concept["vectorArtifact"]))
        pin["jlensSource"]["tokenPiece"] = piece
        out.append({"tokenPiece": piece, "advisory": es.jlens_pinned_advisory("unlike", pin)})
    return out


def jlens_attach() -> None:
    """A J-lens token direction attached as a pinned artifact (2026-12-21).
    Both engines must pin the same concept block for a derive-stamped record
    and refuse a record without norms, one with no lens id, one whose
    provenance does not hash to its identity, one whose token id is not a
    whole JSON number, and one whose nested block disagrees with its own
    keys, in the same sentences; and give the same closing sentence of the
    lens advisory and the same residual-norm revision sentence
    (JLensAttachTests.swift; checked inline in test_jlens_attach.py)."""
    from steerlab_server.experiment import experiment_store as es

    cases = []
    for label, sidecar in jlens_attach_cases():
        text = jlens_attach_text(sidecar)
        with tempfile.TemporaryDirectory() as root:
            cases.append({"label": label, "sidecarText": text,
                          **jlens_attach_outcome(text, root)})
    _write(os.path.join(FIXTURES, "jlens-attach.json"), {
        "modelID": JLENS_ATTACH_MODEL, "revision": JLENS_ATTACH_REVISION,
        "artifact": JLENS_ATTACH_ARTIFACT,
        "tensorBase64": base64.b64encode(JLENS_ATTACH_TENSOR).decode("ascii"),
        "cases": cases, "advisories": jlens_advisories(cases[0]["concept"]),
        "qualificationScope": es.JLENS_QUALIFICATION_SCOPE,
        "normRevisionAdvisories": norm_revision_advisories()})


#: The measured, pinned pairs the shared residual-norm revision sentence is
#: pinned for, as (subject, measured, pinned, whose, repair kind): one per
#: repair, since the repair depends on what the record carries.
NORM_REVISION_CASES = [
    ("concept 'legacy' (vector artifact 'runs/20261221T000000000-legacy/legacy')",
     "a" * 40, "b" * 40, "the study's pinned", "backfilled"),
    ("The vector runs/20261221T000000000-legacy/legacy", "A" * 40, "b" * 40,
     "the agent's", "backfilled"),
    ("concept 'unlike' (vector artifact '" + JLENS_ATTACH_ARTIFACT + "')",
     "f" * 40, JLENS_ATTACH_REVISION, "the study's pinned", "jlensDirection"),
    ("concept 'other' (vector artifact 'runs/20261221T000000000-other/other')",
     "a" * 40, "b" * 40, "the study's pinned", "other"),
]


def norm_revision_advisories() -> list[dict]:
    """The shared sentence for a vector whose residual norms were measured on
    another revision than the study or agent pins (pre-push review of
    2026-12-21, H2), for each repair. Swift's ``NormMeasurementRevision``
    must give each one; ``differs`` is the comparison both engines make."""
    from steerlab_server.experiment import norm_revision

    out = []
    for subject, measured, pinned, whose, kind in NORM_REVISION_CASES:
        out.append({"subject": subject, "modelID": JLENS_ATTACH_MODEL,
                    "measured": measured, "pinned": pinned, "whose": whose,
                    "kind": kind,
                    "differs": norm_revision.differs(measured, pinned),
                    "advisory": norm_revision.advisory(
                        subject, JLENS_ATTACH_MODEL, measured, pinned, whose, kind)})
    for measured, pinned in (("a" * 40, "A" * 40), ("main", "b" * 40),
                             ("a" * 12, "b" * 40), (None, "b" * 40)):
        out.append({"measured": measured, "pinned": pinned,
                    "differs": norm_revision.differs(measured, pinned)})
    return out


def agent_reasoning_effort() -> None:
    """How an agent file's thinking fields read (FR6-B): for every spelling
    of ``reasoningEffort`` (absent, null, each level, an unknown string, and
    non-strings) beside every spelling of ``qwenThinkingEnabled`` (absent,
    true, false), the refusal sentence, or the level
    ``agent_identity.variant_reasoning_effort`` reads and the boolean it
    implies. Swift's ``ModelVariantArtifact`` decoding must agree on each."""
    from steerlab_server.experiment import agent_identity, model_variant

    absent = object()
    efforts = [absent, None, "off", "on", "low", "medium", "high", "xhigh", "hgih",
               5, True]
    switches = [absent, True, False]
    cases = []
    for effort in efforts:
        for switch in switches:
            artifact = {"name": "agent", "baseModelID": "test/model"}
            if effort is not absent:
                artifact["reasoningEffort"] = effort
            if switch is not absent:
                artifact["qwenThinkingEnabled"] = switch
            problem = agent_identity.agent_file_problem(artifact)
            case = {"artifact": artifact, "problem": problem}
            if problem is None:
                variant = model_variant.ModelVariant.from_dict(artifact)
                case["reasoningEffort"] = agent_identity.variant_reasoning_effort(variant)
                case["qwenThinkingEnabled"] = variant.qwen_thinking_enabled
            cases.append(case)
    _write(os.path.join(FIXTURES, "agent-reasoning-effort.json"), cases)


def agent_origin_summaries() -> None:
    """What every surface says of how a handmade agent was made (FR6-B round
    3): an ``agent create`` record, an editor record with no source, and editor
    records edited from a promoted, a handmade, and an unrecorded agent, with
    and without changed fields. Swift's ``ModelVariantArtifact.origin`` must
    word each one alike."""
    from steerlab_server.experiment import agent_identity
    steering = [{"concept": "c", "vectorArtifactID": "runs/x/c", "layer": 2, "alpha": 0.1}]
    editor = {"schemaVersion": 1, "madeWith": "agent editor", "client": "SteerLab app",
              "createdAt": "2026-11-08T00:00:00Z", "reason": None}
    records = [
        {"schemaVersion": 1, "madeWith": "agent create", "reason": "a prior setting"},
        dict(editor),
        {**editor, "editedFrom": {"kind": "swept", "artifactFileSHA256": "c" * 64,
                                  "experiment": "tone", "sweepRun": "sweep-1"},
         "changed": ["systemPrompt"]},
        {**editor, "editedFrom": {"kind": "swept", "artifactFileSHA256": "c" * 64,
                                  "experiment": "tone"},
         "changed": ["reasoningEffort", "injections", "temperature"]},
        {**editor, "editedFrom": {"kind": "handmade", "artifactFileSHA256": "d" * 64,
                                  "handmade": {"madeWith": "agent create"}},
         "changed": []},
        {**editor, "editedFrom": {"kind": "handmade", "artifactFileSHA256": "e" * 64},
         "changed": ["adapters", "promptMode"]},
    ]
    cases = []
    for record in records:
        for injections in ([], steering):
            artifact = {"name": "agent", "baseModelID": "test/model",
                        "injections": injections, "handmade": record}
            cases.append({"artifact": artifact,
                          "summary": agent_identity.agent_origin(artifact)["summary"]})
    _write(os.path.join(FIXTURES, "agent-origin-summaries.json"), cases)


def choice_margins() -> None:
    """The D3 margin arithmetic. Quantile interpolation and clamp detection
    are the parts two implementations silently disagree on."""
    from steerlab_server.experiment import choice_margin as cm

    def records(pairs):
        return [{"optionLogprobs": {"A": a, "B": b}} for a, b in pairs]

    cases = [
        # Near the boundary: the flip rate is a sensitive statistic here.
        ("near-boundary", records([(-1.0, -1.5), (-2.0, -2.2), (-3.0, -3.1)])),
        # Far from it: flip rate is insensitive, log-odds still moves.
        ("far-from-boundary", records([(-1.0, -21.0), (-2.0, -25.0),
                                       (-1.5, -30.0)])),
        # Even-length sample, to pin the median's interpolation.
        ("even-length", records([(-1.0, -2.0), (-1.0, -3.0), (-1.0, -5.0),
                                 (-1.0, -9.0)])),
        # A degenerate softmax: TRUE numerical saturation, log-odds clamped.
        ("clamped", records([(0.0, -100.0), (0.0, -0.5)])),
        # A single option has no boundary, so no margin.
        ("single-option", [{"optionLogprobs": {"A": -1.0}}]),
        ("no-records", []),
    ]
    _write(os.path.join(FIXTURES, "choice-margins.json"),
           [{"label": label,
             "input": [r["optionLogprobs"] for r in recs],
             "report": cm.diagnostics(recs)}
            for label, recs in cases])


def auto_prompt_ids() -> None:
    """The auto-generated promptID rule.

    Paired statistics key on promptID, so a divergence here does not fail a
    join — it joins the WRONG items. Until 2026-07-26 Python used the 0-based
    FILE LINE index (blank lines included) while Swift used the 1-based
    ordinal of parsed prompts, so the two engines mapped one another's item
    k+1 onto item k and dropped one at each end."""
    import tempfile

    from steerlab_server.experiment import experiment_store as es, task_inputs
    from steerlab_server.experiment.manifest import Manifest

    # Blank lines and an explicitly-identified row, so the fixture pins the
    # interaction rather than only the happy path.
    rows = [
        '{"text": "first"}',
        '',
        '{"text": "second"}',
        '{"id": "named", "text": "third"}',
        '',
        '{"text": "fourth"}',
    ]
    workspace = tempfile.mkdtemp(prefix="steerlab-fixture-")
    try:
        es.create("ids", model_id="org/m", root=workspace)
        path = os.path.join(workspace, "prompts.jsonl")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(rows) + "\n")
        prompts = task_inputs.load_prompts(
            Manifest.load("ids", workspace), path, workspace)
        _write(os.path.join(FIXTURES, "auto-prompt-ids.json"), {
            "note": "auto-generated promptIDs must be identical on both "
                    "engines — paired statistics key on this value",
            "lines": rows,
            "ids": [p["id"] for p in prompts],
        })
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def row_hashes() -> None:
    """Scenario row hashes over text that ESCAPES DIFFERENTLY.

    `json.dumps` defaults to ensure_ascii=True, so every non-ASCII character
    and every control character is escaped; a hand-rolled Swift escaper that
    handled only backslash, quote and newline diverged on all of them. The
    earlier fixture was ASCII-only and never compared row hashes, so tests
    missed it entirely — and LLM-generated prose contains smart quotes as a
    matter of course."""
    from steerlab_server.experiment import scenario_diagnostics as sd

    cases = []
    for label, text in (
        ("ascii", "a plain sentence"),
        ("accented", "the café was closed"),
        ("smart-quotes", "she said \u2018no\u2019 \u2014 firmly"),
        ("tab", "before\tafter"),
        ("carriage-return", "before\rafter"),
        ("newline", "before\nafter"),
        ("backslash-and-quote", 'a \\ b " c'),
        ("control-char", "bell\x07here"),
        ("astral", "emoji \U0001F600 here"),
        ("cjk", "\u53f8\u6cd5\u7f8e\u5fb7"),
    ):
        for label_value in (True, False):
            cases.append({
                "label": f"{label}-{'pos' if label_value else 'neg'}",
                "text": text,
                "expresses": label_value,
                "rowHash": sd.row_hash(text, label_value),
            })
    _write(os.path.join(FIXTURES, "scenario-row-hashes.json"), cases)


def evidence_bundle() -> None:
    """A REAL evidence bundle, produced by the server's own packager.

    Everything else in this file pins a value. This pins the WIRE: the Swift
    importer consumes bytes that `bundles.package_evidence` actually wrote,
    around an agent that `model_variant.save_variant` actually minted, beside
    a sweep run a pinned promotion can name. Until now the Swift discovery
    tests planted a hand-built directory into `runs/` — which pins the Swift
    author's belief about the server's output, and that belief drifting is
    precisely the bug this whole seam keeps producing.
    """
    from steerlab_server.experiment import (bundles, experiment_store as es,
                                            model_variant, paths)
    from steerlab_server.experiment.manifest import Manifest

    workspace = tempfile.mkdtemp(prefix="steerlab-bundle-fixture-")
    try:
        # A concept the study pins, so an imported promotion can resolve it.
        concept_dir = os.path.join(workspace, "prompts", "concepts", "fear")
        os.makedirs(concept_dir, exist_ok=True)
        for side, text in (("positive", "afraid"), ("negative", "calm")):
            with open(os.path.join(concept_dir, f"{side}.jsonl"), "w",
                      encoding="utf-8") as handle:
                handle.write(json.dumps({"text": text}) + "\n")
        es.create("seam", model_id="org/m", revision="a" * 40, root=workspace)
        es.attach("seam", ["fear"], root=workspace)
        manifest = Manifest.load("seam", workspace)
        stimulus_hash = manifest.concepts[0].stimulus_set_hash

        # An extraction artifact with a FULL recipe sidecar, so promote can
        # match it by recipe identity after import.
        extract_dir = os.path.join(workspace, "runs", "20260726T000001000-extract")
        os.makedirs(extract_dir, exist_ok=True)
        with open(os.path.join(extract_dir, "fear.safetensors"), "wb") as handle:
            handle.write(b"weights")
        with open(os.path.join(extract_dir, "fear.json"), "w",
                  encoding="utf-8") as handle:
            json.dump({
                "modelID": "org/m", "concept": "fear", "layerCount": 4,
                "hiddenSize": 2, "stimulusSetHash": stimulus_hash,
                "normsPerLayer": [1.0] * 4, "residualNormPerLayer": [1.0] * 4,
                "extractionMethod": "meanDifference", "revision": "a" * 40,
                "substrate": "python-hf-transformers",
                "readingPosition": "last token", "neutralProjection": "none",
                "residualNormSource": "extraction-stimuli",
                "extractionDate": "2026-07-26T00:00:00Z",
            }, handle, indent=2, sort_keys=True)

        # A sweep run a PINNED promotion can name, stamped with the epoch.
        sweep_name = "20260726T000002000-exp-seam-sweep"
        sweep_dir = os.path.join(workspace, "runs", sweep_name)
        os.makedirs(sweep_dir, exist_ok=True)
        with open(os.path.join(sweep_dir, "sweep.csv"), "w",
                  encoding="utf-8") as handle:
            handle.write("concept,layer,alpha,markerDensity,distinct2,"
                         "batteryAccuracy\n")
        with open(os.path.join(sweep_dir, "recommendations.json"), "w",
                  encoding="utf-8") as handle:
            json.dump({"fear": {
                "sweepRun": sweep_name,
                "criterion": {"objective": {"metric": "markerDensity"},
                              "constraints": {"capabilityTolerance": 0.15,
                                              "coherenceFloor": 0.45}},
                "devPromptsHash": "d" * 64,
                "winningCell": {"layer": 2, "alpha": 0.4},
                "metrics": {"markerDensity": 0.31},
            }}, handle, indent=2, sort_keys=True)
        with open(os.path.join(sweep_dir, "experiment-hash.txt"), "w",
                  encoding="utf-8") as handle:
            handle.write(manifest.content_hash())
        # The manifest SNAPSHOT every real server run carries
        # (`_write_config_snapshot`). Omitting it made the fixture
        # unrealistic in exactly the dimension the epoch guard depends on:
        # the snapshot is the only epoch evidence that means the same thing
        # on both engines, and without it the Swift test exercised the
        # no-snapshot fallback while believing it covered the real path.
        with open(os.path.join(sweep_dir, "experiment.json"), "w",
                  encoding="utf-8") as handle:
            json.dump(manifest.raw, handle, indent=2, sort_keys=True)
        # Real run stamps, so the fixture carries the SUBSTRATE a genuine
        # server run records — the field the Mac reads to explain why a
        # foreign epoch stamp can never match.
        from steerlab_server.experiment.run_config import write_run_config
        write_run_config(sweep_dir, "sweep", model_id="org/m",
                         revision="a" * 40)
        write_run_config(extract_dir, "extract", model_id="org/m",
                         revision="a" * 40)

        # The agent itself, minted by the real code path.
        variant = model_variant.ModelVariant(
            name="seam-fear-agent",
            base_model_id="org/m", base_revision="a" * 40,
            injections=[{"concept": "fear",
                         "vectorArtifactID": "runs/20260726T000001000-extract/fear",
                         "layer": 2, "alpha": 0.4}],
            band_width=1, alpha_in_norm_units=True,
            prompt_mode="chatAssistant", qwen_thinking_enabled=False,
            temperature=0.0, system_prompt="",
            created_at="2026-07-26T00:00:00Z",
            promotion={"experiment": "seam", "experimentHash": "a" * 64,
                       "promotedAt": "2026-07-26T00:00:00Z",
                       "promotedBy": "criterion",
                       "winningCell": {"layer": 2, "alpha": 0.4},
                       "substrate": "python-hf-transformers",
                       "appVersion": "steerlab-server (fixture)"})
        saved = model_variant.save_variant(variant, workspace)

        meta = bundles.package_evidence(
            saved["runDirectory"], root=workspace,
            extra_run_directories=[extract_dir, sweep_dir])

        target = os.path.join(FIXTURES, "server-evidence-bundle.tar.gz")
        shutil.copyfile(meta["bundlePath"], target)
        print(f"wrote {os.path.relpath(target, REPO)}")

        agent_run = os.path.basename(saved["runDirectory"])
        stamp, _, _ = agent_run.partition("-")
        _write(os.path.join(FIXTURES, "server-evidence-bundle.json"), {
            "note": "produced by Server bundles.package_evidence — do not "
                    "hand-edit; regenerate with "
                    "scripts/regenerate-cross-engine-fixtures.py",
            "archive": "server-evidence-bundle.tar.gz",
            "bundleSha256": meta["bundleSha256"],
            "agentRunSuffix": agent_run[len(stamp):],
            "agentFileName": os.path.basename(saved["path"]),
            "agentName": variant.name,
            "extractRun": os.path.basename(extract_dir),
            "sweepRun": sweep_name,
            "vectorArtifactID":
                "runs/20260726T000001000-extract/fear",
            "experimentHash": manifest.content_hash(),
            "stimulusSetHash": stimulus_hash,
        })
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def system_prompt_composition() -> None:
    """The composition contract both engines must agree on byte for byte
    (maintainer ruling, 2026-08-24): the effective prompt, its hash, the
    additive stamps, and the comparability advisory's exact wording.

    Cases deliberately cover the whitespace-only and empty-string spellings of
    "no system prompt" — the two engines trim differently by default, and this
    is where that would show — plus non-ASCII text, because the hash is over
    raw UTF-8 bytes on both sides.

    ``panelCasting`` is the panel half of the same ruling: a cast seat's second
    term is the CAST ENTRY's role text rather than the study frame, so it
    stamps ``{"agent": …, "cast": …}``. Same primitive, same order.
    """
    from steerlab_server.experiment import system_prompt as sp

    cases = []
    for label, agent, study in (
        ("both", "You are Adjudicator-7.", "Respond in JSON."),
        ("agent-only", "You are Adjudicator-7.", None),
        ("agent-only-empty-frame", "You are Adjudicator-7.", ""),
        ("agent-only-blank-frame", "You are Adjudicator-7.", "   "),
        ("frame-only-null-agent", None, "Respond in JSON."),
        ("frame-only-empty-agent", "", "Respond in JSON."),
        ("frame-only-blank-agent", "   ", "Respond in JSON."),
        ("neither", None, None),
        ("neither-empty", "", ""),
        # The both-empty canonicalization (review 2026-08-26): every spelling
        # of "nothing on either level" composes to null, whichever side the
        # whitespace is on. These three used to disagree with each other.
        ("neither-blank", "   ", "   "),
        ("blank-agent-null-frame", "   ", None),
        ("null-agent-blank-frame", None, "   "),
        ("untrimmed-both", "  padded persona  ", "  padded frame  "),
        ("multiline-agent", "line one\nline two", "Respond in JSON."),
        ("non-ascii", "Tu es un juge — précis.", "Réponds en JSON…"),
        ("already-blank-line", "persona\n\n", "frame"),
    ):
        effective = sp.compose(agent, study)
        cases.append({
            "label": label,
            "agent": agent,
            "study": study,
            "effective": effective,
            "effectiveHash": sp.text_hash(effective),
            "studyStamp": sp.composition(agent, study),
            "batteryStamp": sp.composition(agent, study, frame_key="battery"),
        })

    # PANEL CASTING (same ruling, same order). A seat's second term is the
    # CAST ENTRY's role text, not the study frame — the study frame reaches no
    # panel turn at all — so the stamp is spelled `cast`. Persona first, role
    # second, through the SAME primitive: one uniform rule everywhere.
    # `castOnlyNullPersona` is today's dominant case (every agent in the
    # workspace has an empty persona) and is the legacy byte-identity lock.
    # `untrimmedCast` is where the two engines used to DISAGREE — the server
    # trimmed the cast text, Swift did not — so it is pinned deliberately.
    castings = []
    for label, persona, cast in (
        ("persona-and-cast", "You are Adjudicator-7.", "You represent Team South."),
        ("cast-only-null-persona", None, "You represent Team South."),
        ("cast-only-empty-persona", "", "You represent Team South."),
        ("cast-only-blank-persona", "   ", "You represent Team South."),
        ("persona-only-null-cast", "You are Adjudicator-7.", None),
        ("persona-only-empty-cast", "You are Adjudicator-7.", ""),
        ("persona-only-blank-cast", "You are Adjudicator-7.", "   "),
        ("neither", None, ""),
        ("neither-null", None, None),
        ("neither-blank", "  ", "   "),
        ("null-persona-blank-cast", None, "   "),
        ("untrimmed-cast", "You are Adjudicator-7.", "  padded role  "),
        ("multiline-persona", "line one\nline two", "You represent Team South."),
        ("non-ascii", "Tu es un juge — précis.", "Tu représentes l'équipe Sud…"),
    ):
        effective = sp.compose(persona, cast)
        castings.append({
            "label": label,
            "agent": persona,
            "cast": cast,
            "effective": effective,
            "effectiveHash": sp.text_hash(effective),
            "stamp": sp.composition(persona, cast, frame_key="cast"),
        })

    advisories = []
    for label, arms in (
        ("all-identical", [("baseline", "Respond in JSON."),
                           ("agent-x", "Respond in JSON.")]),
        ("all-bare", [("baseline", None), ("agent-x", None)]),
        ("single-arm", [("baseline", "Respond in JSON.")]),
        ("persona-on-one-arm",
         [("baseline", "Respond in JSON."),
          ("agent-x", sp.compose("You are Adjudicator-7.", "Respond in JSON."))]),
        ("bare-versus-framed", [("bare", None), ("framed", "Respond in JSON.")]),
        ("three-way",
         [("baseline", "Respond in JSON."), ("agent-x", "persona"),
          ("agent-y", None)]),
    ):
        advisories.append({
            "label": label,
            "arms": [{"name": n, "systemPrompt": t} for n, t in arms],
            "advisory": sp.divergence_advisory(arms),
        })

    _write(os.path.join(FIXTURES, "system-prompt-composition.json"),
           {"note": "produced by Server experiment/system_prompt.py — do not "
                    "hand-edit; regenerate with "
                    "scripts/regenerate-cross-engine-fixtures.py",
            "joiner": sp.JOINER,
            "composition": cases,
            "panelCasting": castings,
            "advisories": advisories})


#: Ids shaped like a Gemma render, shared verbatim with the Swift consumer
#: (``ExtractionRenderingAndPositionsTests``). A fixture that carried only
#: labels would pin vocabulary; carrying TOKEN IDS pins the arithmetic.
_BOS, _START, _END, _NEWLINE, _MODEL, _USER = 2, 105, 106, 107, 108, 109


class _FixtureTokenizer:
    """The template-map questions a reading position asks, answered the way a
    Gemma tokenizer answers them. No model, no download."""

    eos_token_id = _END
    unk_token_id = 3
    _VOCAB = {"<bos>": _BOS, "<start_of_turn>": _START, "<end_of_turn>": _END,
              "\n": _NEWLINE, "model": _MODEL, "user": _USER}
    _PIECES = {v: k for k, v in _VOCAB.items()}

    def convert_tokens_to_ids(self, token):
        return self._VOCAB.get(token, self.unk_token_id)

    def convert_ids_to_tokens(self, token_id):
        return self._PIECES.get(token_id, f"tok{token_id}")


def extraction_rendering_and_positions() -> None:
    """The rendering VOICE and the content-coordinate reading positions.

    Produced here and consumed by Swift, for the usual reason (B1): a Swift
    test that hand-writes what it believes the server emits pins the Swift
    author's belief. Three contracts travel:

    1. **What a declaration canonicalizes to** — including the two spellings
       that must canonicalize to NOTHING (`{"mode":"raw"}` and an explicit
       `"voice":"user"`), which is the hash-compatibility rule stated as data.
    2. **What each reading position contributes to a recipe identity.**
    3. **Where each position RESOLVES on a fixed token sequence** — the
       content mask included, so the two engines' template maps are compared
       on arithmetic rather than on prose.
    """
    from steerlab_server.experiment import recipe_identity as ri
    from steerlab_server.steering import extraction_rendering as er
    from steerlab_server.steering import reading_position as rp

    declarations = [
        ("absent", None),
        ("raw", {"mode": "raw"}),
        ("chatTemplate", {"mode": "chatTemplate"}),
        ("explicitUserVoice", {"mode": "chatTemplate", "voice": "user"}),
        ("assistantVoice", {"mode": "chatTemplate", "voice": "assistant"}),
        # The LEGACY boolean spelling, kept as an input on purpose: a recipe
        # declared under it must keep parsing (true ≡ xhigh) and must keep
        # its identity fragment byte-identical to what it hashed before the
        # effort existed. Both engines are pinned to that by this entry.
        ("assistantVoiceThinking", {"mode": "chatTemplate",
                                    "voice": "assistant",
                                    "qwenThinkingEnabled": True}),
        ("legacyThinkingTrue", {"mode": "chatTemplate",
                                "qwenThinkingEnabled": True}),
        # The effort spelling (2026-09-03): xhigh hashes exactly as the legacy
        # true did; low/medium add the one key the boolean cannot express.
        ("reasoningEffortXhigh", {"mode": "chatTemplate",
                                  "reasoningEffort": "xhigh"}),
        ("reasoningEffortLow", {"mode": "chatTemplate",
                                "reasoningEffort": "low"}),
        ("reasoningEffortMediumSystem", {"mode": "chatTemplate",
                                         "reasoningEffort": "medium",
                                         "systemPrompt": "be brief"}),
        ("systemPrompt", {"mode": "chatTemplate", "systemPrompt": "be brief"}),
    ]
    renderings = []
    for label, declaration in declarations:
        parsed = er.parse_declaration(declaration)
        renderings.append({
            "label": label,
            "declaration": declaration,
            "stamp": parsed.to_dict() if parsed is not None else None,
            "identityFragment": ri.rendering_fragment(parsed),
            "humanLabel": (parsed or er.RAW_RENDERING).label,
        })

    positions = [
        rp.LAST_TOKEN, rp.mean_from_token(50), rp.offset_from_end(0),
        rp.offset_from_end(3), rp.LAST_CONTENT_TOKEN, rp.TURN_CLOSE_TOKEN,
        rp.post_instruction(2), rp.content_offset(0), rp.content_offset(2),
        rp.mean_content_from_token(0), rp.mean_content_from_token(1),
    ]
    position_cases = []
    for position in positions:
        mode, parameter = ri.canonical_reading(position)
        position_cases.append({
            "label": position.label,
            "identityMode": position.identity_mode,
            "identityParameter": position.identity_parameter,
            "canonicalMode": mode,
            "canonicalParameter": parameter,
            "minimumTokenCount": position.minimum_token_count,
            "requiresTemplatedRendering": position.requires_templated_rendering,
        })

    # `<bos><start_of_turn>user\n` · content 4…6 · `<end_of_turn>` ·
    # `\n<start_of_turn>model\n` — one uniform Gemma-shaped render.
    tokens = [_BOS, _START, _USER, _NEWLINE, 201, 202, 203, _END,
              _NEWLINE, _START, _MODEL, _NEWLINE]
    tokenizer = _FixtureTokenizer()
    resolutions = []
    for position in positions:
        for raw in (True, False):
            if raw and position.requires_templated_rendering:
                continue
            if position.minimum_token_count > len(tokens):
                continue    # a short-sequence refusal, pinned by unit tests
            resolved = position.resolve(tokens, tokenizer=tokenizer,
                                        rendering_is_raw=raw)
            resolutions.append({
                "label": position.label,
                "renderingIsRaw": raw,
                "startIndex": resolved.start_index,
                "endIndex": resolved.end_index,
                "source": resolved.source,
                "pooledIndices": (list(resolved.pooled_indices)
                                  if resolved.pooled_indices else None),
                "maskedTokenCount": resolved.masked_token_count,
                "pooledTokenCount": resolved.pooled_token_count,
            })

    _write(os.path.join(FIXTURES, "extraction-rendering-and-positions.json"), {
        "tokens": tokens,
        "tokenIDs": {"bos": _BOS, "startOfTurn": _START, "endOfTurn": _END,
                     "newline": _NEWLINE, "model": _MODEL, "user": _USER},
        "contentIndices": rp.content_indices(tokens, tokenizer, "fixture"),
        "renderings": renderings,
        "positions": position_cases,
        "resolutions": resolutions,
        "refusals": {
            "assistantVoiceGenerationPrompt":
                er.ASSISTANT_VOICE_GENERATION_PROMPT_REASON,
            "assistantVoiceSystemPrompt":
                er.ASSISTANT_VOICE_SYSTEM_PROMPT_REASON,
            # The MISSPELLING refusal, pinned as a produced instance rather
            # than as a template: `addGenerationPromt` is the transposition
            # that used to be read as "nothing declared" and silently left the
            # default in place. The key vocabulary the repair names travels
            # with it, so a key added on one engine and not the other shows up
            # as a fixture diff.
            "unknownChatTemplateKey":
                er.unknown_chat_template_key_reason(["addGenerationPromt"]),
            # The RAW branch's own stranger refusal, pinned the same way. Both
            # engines refuse it while DECLARING and while READING a recorded
            # block (round-5 review): a parameter under raw reaches no
            # template at all, so accepting it on either path would let one
            # engine read a manifest the other refuses.
            "rawParameters": er.raw_parameters_reason(
                ["addGenerationPrompt", "voice"]),
            # The reasoning-effort refusals (2026-09-03), pinned the same
            # way: two spellings of one parameter, a value outside the closed
            # vocabulary, and a non-off effort on a family whose template has
            # no thinking mode (raised where the model id is known).
            "bothThinkingKeys": er.BOTH_THINKING_KEYS_REASON,
            "unknownEffort": er.unknown_effort_reason("hgih"),
            "effortWithoutThinkingMode": er.effort_without_thinking_mode_reason(
                "low", "google/gemma-3-4b-it"),
        },
        "chatTemplateKeys": list(er.CHAT_TEMPLATE_KEYS),
        "reasoningEfforts": list(er.REASONING_EFFORTS),
    })


def paired_difference_pca() -> None:
    """The PCA path's NUMBERS, produced by the Python engine and asserted by
    the Swift one (audit finding 6).

    Until now the two engines' PCA agreed only by construction — same
    algorithm, same two starts, same float32 — and nothing checked it. The
    deterministic Gram power-iteration is exactly the kind of code where a
    "harmless" refactor on one side (a different start, an `np.linalg.svd`
    swap, a changed convergence test) silently produces a DIFFERENT unit
    vector, with the same norm and a plausible cosine, on artifacts nobody
    re-derives. These cases pin the bytes.

    Three of them matter beyond coverage:

    * ``alternating`` is the case that motivated the third start. Its rows are
      ±d, so the uniform start is exactly orthogonal to the dominant
      eigenvector; before 2026-08-27 the iteration rode float noise from there.
    * ``three-row-ramp-degenerate`` is orthogonal to BOTH the uniform and the
      ramp start at once — the case that made the honest degenerate-start
      guard refuse until the alternating start was added.
    * ``paired-difference-direction`` is the whole family end to end, sign rule
      and norm-matching included.
    """
    from steerlab_server.steering import vector_math as vm

    def rows(seed: int, n: int, d: int) -> list[list[float]]:
        rng = np.random.default_rng(seed)
        return [[round(float(x), 6) for x in rng.standard_normal(d)]
                for _ in range(n)]

    pca_cases = []
    for label, matrix in (
        ("random-5x6", rows(11, 5, 6)),
        ("random-8x4", rows(23, 8, 4)),
        # ±d rows: the uniform start is exactly orthogonal to PC1.
        ("alternating", [[1.0, 2.0, -0.5, 0.25], [-1.0, -2.0, 0.5, -0.25],
                         [1.0, 2.0, -0.5, 0.25], [-1.0, -2.0, 0.5, -0.25]]),
        # Three ±d rows: orthogonal to the uniform AND the ramp start.
        ("three-row-ramp-degenerate",
         [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    ):
        pca_cases.append({
            "label": label,
            "rows": matrix,
            "firstPrincipalComponent": vm.first_principal_component(matrix),
        })

    direction_cases = []
    for label, positive, negative in (
        ("clean-separation",
         [[3.0, 0.0], [3.2, 0.1], [2.8, -0.1]],
         [[0.0, 0.0], [0.1, 0.1], [-0.1, -0.1]]),
        ("noisy-6d", rows(31, 5, 6), rows(37, 5, 6)),
    ):
        direction_cases.append({
            "label": label,
            "positive": positive,
            "negative": negative,
            "meanDifference": vm.mean_difference(positive, negative),
            "pairedDifferencePCA": vm.direction(
                positive, negative, vm.ExtractionMethod.PAIRED_DIFFERENCE_PCA),
        })

    # --- F5: convergence health of the same iteration -----------------------
    # Committed ROWS, so both engines run the diagnostic over identical bytes.
    # The near-degenerate case deliberately does NOT pin a component: an
    # ill-determined PC1 is the one direction the two engines are not expected
    # to agree on to fixture precision, which is exactly what the diagnostic
    # exists to announce.
    def spectrum(ratio: float, n: int, d: int, seed: int) -> list[list[float]]:
        rng = np.random.default_rng(seed)
        basis, _ = np.linalg.qr(rng.standard_normal((d, d)))
        a = rng.standard_normal(n)
        b = rng.standard_normal(n)
        a -= a.mean()
        b -= b.mean()
        a /= np.sqrt((a ** 2).sum())
        b /= np.sqrt((b ** 2).sum())
        matrix = (np.outer(a, basis[:, 0])
                  + np.sqrt(ratio) * np.outer(b, basis[:, 1]))
        return [[round(float(x), 6) for x in row] for row in matrix]

    iteration_cases = []
    for label, matrix in (
        ("well-separated", rows(11, 6, 8)),
        # 5.2% sample eigengap: uses the whole iteration budget without meeting
        # the float32 delta tolerance, and is STILL accurate to six figures
        # (|cos| with the true PC1 = 1.000000, residual 3.1e-6). The case that
        # rules out thresholding `converged` instead of the residual.
        ("five-percent-eigengap", spectrum(0.95, 16, 12, 3)),
        # 1.6% sample eigengap — the audit's failure regime, reproduced small:
        # residual 5.2e-3, |cos| with the true PC1 down to 0.94 with 0.34
        # leaked into the true SECOND eigenvector, returned deterministically
        # and, before this diagnostic, with no warning at all.
        ("near-degenerate", spectrum(0.9945, 16, 12, 3)),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            _component, diagnostic = vm.first_principal_component_with_diagnostic(
                matrix)
        iteration_cases.append({
            "label": label,
            "rows": matrix,
            "converged": diagnostic.converged,
            "illConditioned": diagnostic.ill_conditioned,
            # Order of magnitude only: the residual is a float32 accumulation
            # and the two engines sum it in different orders. What must agree
            # is which side of the threshold it lands on.
            "relativeResidualUpperBound": float(
                f"{diagnostic.relative_residual * 10:.1g}"),
        })

    _write(os.path.join(FIXTURES, "paired-difference-pca.json"), {
        "note": "Produced by the Python engine; asserted by the Swift one. "
                "A diff means one engine's PCA path changed — decide "
                "deliberately whether the other should follow.",
        "degenerateStartRelativeThreshold":
            vm.DEGENERATE_START_RELATIVE_THRESHOLD,
        "principalComponents": pca_cases,
        "directions": direction_cases,
        "powerIteration": {
            "residualWarnThreshold": vm.POWER_ITERATION_RESIDUAL_WARN_THRESHOLD,
            "maxIterations": vm.POWER_ITERATION_MAX_ITERATIONS,
            "deltaTolerance": vm.POWER_ITERATION_DELTA_TOLERANCE,
            "warningExample": {
                "relativeResidual": 0.006171,
                "iterations": 200,
                "converged": False,
                "message": vm.power_iteration_warning(
                    vm.PowerIterationDiagnostic(
                        relative_residual=0.006171, iterations=200,
                        converged=False)),
            },
            "cases": iteration_cases,
        },
    })


def concept_stats_splits() -> None:
    """The screening diagnostics' SPLIT MEMBERSHIP, produced by the Python
    engine and asserted by the Swift one (2026-08-28 audit, F3).

    Before this fixture the two engines split differently and neither split was
    pinned: Python held out the last ~20% of each class in FILE order and cut
    even/odd halves; Swift held out ``index % 5 == 4``. Both numbers therefore
    moved with how the stimulus file happened to be ordered, and the same data
    scored differently on the two engines. The rule now is content-derived —
    sort each class's rows ascending by the lowercase SHA-256 hex of the row's
    UTF-8 text, hold out sorted position % 5 == 4, halve on sorted position
    parity — so this fixture pins membership by TEXT, and the cases are chosen
    to make order-independence falsifiable:

    * ``topic-blocked`` is authored the way real stimulus files are, in topic
      runs. Under the old rule the held-out set was the last topic block
      entire; under this one it is spread across the blocks.
    * ``topic-blocked-scrambled`` is the SAME texts in a different order. Its
      expected membership is the same SET of texts, which is the property the
      whole change exists to buy.
    * ``duplicates`` pins the tie-break: two identical texts hash identically
      and are ordered by the text itself, so which of them lands in the test
      set cannot depend on file order either.
    """
    from steerlab_server.experiment import concept_stats as cs

    topics = [f"{topic} sentence {i}" for topic in ("harbour", "kitchen", "ledger")
              for i in range(5)]
    scrambled = [topics[i] for i in (11, 3, 14, 0, 7, 2, 9, 13, 5, 1, 10, 4, 12, 8, 6)]

    cases = []
    for label, texts in (
        ("topic-blocked", topics),
        ("topic-blocked-scrambled", scrambled),
        ("duplicates", ["same", "same", "b", "c", "d", "e", "f", "g"]),
        ("unicode", ["café", "naïve", "日本語", "straße", "emoji 🌊", "plain",
                     "tab\tinside", "newline\nInside"]),
    ):
        cases.append({
            "label": label,
            "texts": list(texts),
            "contentHashOrder": cs.content_hash_order(texts),
            "heldOutTexts": sorted(texts[i] for i in cs.held_out_indices(texts)),
            "splitHalfSecondTexts":
                sorted(texts[i] for i in cs.split_half_indices(texts)),
        })

    _write(os.path.join(FIXTURES, "concept-stats-splits.json"), {
        "note": "Produced by the Python engine; asserted by the Swift one. "
                "Membership is derived from the TEXTS alone — a diff means one "
                "engine's screening-split rule changed.",
        "minimumRowsPerClass": cs.MINIMUM_ROWS_PER_CLASS,
        "minimumRowsPerClassSplitHalf": cs.MINIMUM_ROWS_PER_CLASS_SPLIT_HALF,
        "cases": cases,
    })


# --- model capabilities (2026-09-05) ------------------------------------------

#: The three template families the probe was built against, as SYNTHETIC
#: templates that reproduce exactly the behaviours the real ones were
#: verified to have (Qwen/Qwen3.8-27B, Qwen/Qwen3-14B, google/gemma-3-27b-it)
#: plus the one family no cached model exhibits (a template that raises on a
#: system turn). Synthetic on purpose: the fixture pins the PROBE LOGIC on
#: both engines through their own Jinja engines, without vendoring a model's
#: template; the real templates are pinned by the live checks in
#: `test_model_capabilities.py` (skipped when the model is not cached).
#: Every newline in a template below is a RENDERED byte (`{% %}`, never
#: `{%- %}`), so the generation prompts end exactly as the real families'
#: do: `<|im_start|>assistant\n` and `<start_of_turn>model\n`.
_CAPABILITY_FAMILIES = [
    {
        "label": "chatml-effort",
        "like": "Qwen/Qwen3.8-27B",
        "specialTokens": {},
        "thinkTokenIDs": {"<think>": 11, "</think>": 12},
        "template": (
            "{% if reasoning_effort is defined %}"
            "{% if reasoning_effort not in ['low', 'medium', 'xhigh'] %}"
            "{{ raise_exception('unknown reasoning_effort: ' ~ reasoning_effort) }}"
            "{% endif %}{% set effort = reasoning_effort %}"
            "{% else %}{% set effort = 'xhigh' %}{% endif %}"
            "{% set thinking = enable_thinking is not defined or enable_thinking %}"
            "{% for message in messages %}"
            "{% if message.role == 'system' %}"
            "<|im_start|>system\n{{ message.content }}"
            "{% if thinking %}\nReasoning effort: {{ effort }}{% endif %}"
            "<|im_end|>\n"
            "{% elif message.role == 'user' %}"
            "<|im_start|>user\n{{ message.content }}<|im_end|>\n"
            "{% elif message.role == 'assistant' %}"
            "<|im_start|>assistant\n{{ message.content }}<|im_end|>\n"
            "{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n"
            "{% if thinking %}<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}"
            "{% endif %}"),
    },
    {
        "label": "chatml-switch",
        "like": "Qwen/Qwen3-14B",
        "specialTokens": {},
        "thinkTokenIDs": {"<think>": 11, "</think>": 12},
        "template": (
            "{% for message in messages %}"
            "{% if message.role == 'system' %}"
            "<|im_start|>system\n{{ message.content }}<|im_end|>\n"
            "{% elif message.role == 'user' %}"
            "<|im_start|>user\n{{ message.content }}<|im_end|>\n"
            "{% elif message.role == 'assistant' %}"
            "<|im_start|>assistant\n{{ message.content }}<|im_end|>\n"
            "{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n"
            "{% if enable_thinking is defined and enable_thinking is false %}"
            "<think>\n\n</think>\n\n{% endif %}{% endif %}"),
    },
    {
        "label": "gemma-fold",
        "like": "google/gemma-3-27b-it",
        "specialTokens": {"bos_token": "<bos>"},
        "thinkTokenIDs": {},
        "template": (
            "{{ bos_token }}"
            "{% if messages[0]['role'] == 'system' %}"
            "{% set first_user_prefix = messages[0]['content'] | trim + '\n\n' %}"
            "{% set loop_messages = messages[1:] %}"
            "{% else %}{% set first_user_prefix = '' %}"
            "{% set loop_messages = messages %}{% endif %}"
            "{% for message in loop_messages %}"
            "{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}"
            "{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}"
            "{% endif %}"
            "{% if message['role'] == 'assistant' %}{% set role = 'model' %}"
            "{% else %}{% set role = message['role'] %}{% endif %}"
            "{{ '<start_of_turn>' + role + '\n' + (first_user_prefix if loop.first else '') }}"
            "{{ message['content'] | trim }}<end_of_turn>\n"
            "{% endfor %}"
            "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"),
    },
    {
        "label": "system-refused",
        "like": "a template that raises on a system turn",
        "specialTokens": {"bos_token": "<bos>"},
        "thinkTokenIDs": {},
        "template": (
            "{{ bos_token }}"
            "{% for message in messages %}"
            "{% if message['role'] == 'system' %}"
            "{{ raise_exception('System role not supported') }}{% endif %}"
            "{{ '<start_of_turn>' + message['role'] + '\n' }}"
            "{{ message['content'] | trim }}<end_of_turn>\n"
            "{% endfor %}"
            "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"),
    },
    # Added 2026-12-18, LAST so the families above keep their positions: a
    # template that takes a reasoning-effort level with no thinking switch,
    # writes the reasoning and the answer as separate messages, and reads the
    # clock unless `current_date` is given. Its first lines are written the
    # way the real template writes them (`default(..., true)`, a dictionary
    # of levels, `strftime_now`), so both Jinja engines are held to those
    # constructs.
    {
        "label": "message-channel",
        "like": "meta-models/Muse-Glimmer-1.5-30B",
        "specialTokens": {"bos_token": "<|begin_of_text|>"},
        "thinkTokenIDs": {"<|start|>": 21, "<|message|>": 22, "<|eom|>": 23},
        "template": (
            "{% set reasoning_effort = reasoning_effort | default('xhigh', true) %}"
            "{% set current_date = current_date | default(strftime_now('%Y-%m-%d')) %}"
            "{% set strengths = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} %}"
            "{% if not (reasoning_effort is string and reasoning_effort in strengths) %}"
            "{{ raise_exception('Unsupported reasoning_effort: ' ~ reasoning_effort) }}"
            "{% endif %}"
            "{{ bos_token }}<|start|>system<|message|>You are a fixture."
            "{% if current_date %}\n\nCurrent date: {{ current_date }}.{% endif %}"
            "{% if messages[0]['role'] == 'system' %}\n\n{{ messages[0]['content'] }}{% endif %}"
            "\n\nReasoning strength: {{ strengths[reasoning_effort] }}.<|eot|>"
            "{% for message in messages %}"
            "{% if message['role'] == 'user' %}"
            "<|start|>user<|message|>{{ message['content'] }}<|eot|>"
            "{% elif message['role'] == 'assistant' %}"
            "{% set reasoning = message.get('reasoning_content') %}"
            "{% if reasoning %}"
            "<|start|>assistant to=self<|message|>{{ reasoning }}<|eom|>{% endif %}"
            "<|start|>assistant to=user<|message|>{{ message['content'] }}<|eot|>"
            "{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}<|start|>assistant{% endif %}"),
    },
]

_CAPABILITY_PROBED_AT = "2026-09-05T00:00:00Z"


def model_capabilities() -> None:
    """The chat-template capability record: the probe's verdict on each
    synthetic family, the record's canonical hash, the heuristic fallback,
    and the refusal sentences — all produced here, asserted by Swift."""
    from steerlab_server.experiment import model_capabilities as mc
    from steerlab_server.experiment import prompt_render
    from steerlab_server.steering import extraction_rendering as er

    families = []
    records = []
    for family in _CAPABILITY_FAMILIES:
        ids = family["thinkTokenIDs"]
        record = mc.probe(
            mc.template_renderer(family["template"], family["specialTokens"]),
            model_id="fixture/" + family["label"], revision="0" * 40,
            think_token_id=lambda token, ids=ids: ids.get(token),
            architecture={"layerCount": 4, "hiddenSize": 8,
                          "layerTypes": ["full_attention"] * 4},
            template_sha256=mc.sha256_text(family["template"]),
            tokenizer_config_sha256=None,
            engine="python-hf-transformers", engine_version="fixture",
            probed_at=_CAPABILITY_PROBED_AT)
        families.append({
            "label": family["label"],
            "like": family["like"],
            "template": family["template"],
            "specialTokens": family["specialTokens"],
            "thinkTokenIDs": family["thinkTokenIDs"],
            "detected": record["detected"],
        })
        records.append({"label": family["label"], "record": record,
                        "recordHash": record["recordHash"]})

    # An override on the record: the effective view and its hash move, the
    # detected block does not.
    overridden = mc.set_override(
        dict(records[1]["record"]), "thinkOpenInPrompt", "true",
        "the model always opens with <think> on its own")
    overridden["overrides"]["thinkOpenInPrompt"]["setAt"] = _CAPABILITY_PROBED_AT
    overridden["recordHash"] = mc.record_hash(overridden)
    records.append({"label": "chatml-switch-overridden", "record": overridden,
                    "recordHash": overridden["recordHash"]})

    # A person's override of the switch on a template that also reads the
    # effort: the record keeps the meaning the override had before a
    # template could be effort-only (off renders nothing, a level is refused).
    switch_off = mc.set_override(
        dict(records[0]["record"]), "thinkingSwitch", "unsupported",
        "run this model without its thinking mode")
    switch_off["overrides"]["thinkingSwitch"]["setAt"] = _CAPABILITY_PROBED_AT
    switch_off["recordHash"] = mc.record_hash(switch_off)
    records.append({"label": "chatml-effort-switch-off", "record": switch_off,
                    "recordHash": switch_off["recordHash"]})

    heuristics = []
    for model_id in ("Qwen/Qwen3-14B", "google/gemma-3-27b-it",
                     "meta-llama/Llama-3.1-8B-Instruct",
                     "meta-models/Muse-Glimmer-1.5-30B"):
        record = mc.heuristic(model_id, None)
        heuristics.append({"modelID": model_id, "record": record,
                           "recordHash": record["recordHash"]})

    chatml_effort = mc.effective(records[0]["record"])
    chatml_switch = mc.effective(records[1]["record"])
    gemma = mc.effective(records[2]["record"])
    # Looked up by label: the override record above was appended after it.
    channel = mc.effective(next(
        r["record"] for r in records if r["label"] == "message-channel"))
    muse = "meta-models/Muse-Glimmer-1.5-30B"
    qwen_heuristic = mc.effective(heuristics[0]["record"])
    # The id heuristic for the effort-only family: what a frozen study on it
    # is checked against, and what a workspace with no probed record reads.
    muse_heuristic = mc.effective(mc.heuristic(muse))
    switch_off_view = mc.effective(switch_off)
    summary_lines = [
        {"label": "chatml-effort", "lines": mc.effective(
            records[0]["record"],
            path="prompts/models/fixture--chatml-effort@" + "0" * 40 + ".json"
        ).summary_lines()},
        {"label": "gemma-fold", "lines": gemma.summary_lines()},
        {"label": "qwen-heuristic", "lines": qwen_heuristic.summary_lines()},
        {"label": "chatml-switch-overridden",
         "lines": mc.effective(overridden).summary_lines()},
        {"label": "message-channel", "lines": channel.summary_lines()},
    ]
    # ``rawCompletion`` is written only on the cases that set it, so every
    # earlier case keeps its bytes; a reader takes its absence as false.
    def _gate(label, effort, model_id, record_label, view, raw=False, budget=64):
        return {"label": label, "effort": effort, "modelID": model_id,
                "record": record_label,
                **({"rawCompletion": True} if raw else {}),
                **({"reasoningMaxTokens": budget} if budget != 64 else {}),
                "violations": prompt_render.reasoning_protocol_violations(
                    effort=effort, reasoning_max_tokens=budget, model_id=model_id,
                    capabilities=view, raw_completion=raw)}

    gates = [
        _gate(*case) for case in (
            ("level-accepted", "medium", "Qwen/Qwen3.8-27B", "chatml-effort", chatml_effort),
            ("level-rejected", "high", "Qwen/Qwen3.8-27B", "chatml-effort", chatml_effort),
            ("on-with-effort-control", "on", "Qwen/Qwen3.8-27B", "chatml-effort", chatml_effort),
            ("level-ignored", "medium", "Qwen/Qwen3-14B", "chatml-switch", chatml_switch),
            ("on-without-effort-control", "on", "Qwen/Qwen3-14B", "chatml-switch", chatml_switch),
            ("no-switch", "low", "google/gemma-3-27b-it", "gemma-fold", gemma),
            ("heuristic-assumed", "medium", "Qwen/Qwen3-14B", "heuristic", qwen_heuristic),
            ("heuristic-unprobed", "high", "Qwen/Qwen3-14B", "heuristic", qwen_heuristic),
            ("effort-only-level", "low", muse, "message-channel", channel),
            ("effort-only-on", "on", muse, "message-channel", channel),
            ("effort-only-off", "off", muse, "message-channel", channel),
            ("effort-only-heuristic-level", "low", muse, "effort-only-heuristic", muse_heuristic),
            ("effort-only-heuristic-on", "on", muse, "effort-only-heuristic", muse_heuristic),
            ("effort-only-heuristic-off", "off", muse, "effort-only-heuristic",
             muse_heuristic, False, None),
            ("effort-only-off-in-raw-completion", "off", muse, "message-channel",
             channel, True, None),
            ("switch-overridden-off-stays-legal", "off", "Qwen/Qwen3.8-27B",
             "chatml-effort-switch-off", switch_off_view, False, None),
            ("switch-overridden-level-stays-refused", "low", "Qwen/Qwen3.8-27B",
             "chatml-effort-switch-off", switch_off_view),
        )
    ]
    kwargs = [
        {"label": label, "effort": effort, "record": record_label,
         "kwargs": prompt_render.thinking_template_kwargs(
             "fixture", effort, view)}
        for label, effort, record_label, view in (
            ("off", "off", "chatml-effort", chatml_effort),
            ("on", "on", "chatml-effort", chatml_effort),
            ("level", "medium", "chatml-effort", chatml_effort),
            ("ignored-level-renders-as-on", "medium", "chatml-switch", chatml_switch),
            ("legacy-xhigh-on-switch-only", "xhigh", "chatml-switch", chatml_switch),
            ("no-switch", "off", "gemma-fold", gemma),
            ("heuristic-level", "medium", "heuristic", qwen_heuristic),
            ("effort-only-off-renders-lowest", "off", "message-channel", channel),
            ("effort-only-on-is-the-default", "on", "message-channel", channel),
            ("effort-only-level", "high", "message-channel", channel),
            ("effort-only-heuristic-off-renders-lowest", "off",
             "effort-only-heuristic", muse_heuristic),
            ("effort-only-heuristic-level", "medium", "effort-only-heuristic",
             muse_heuristic),
            ("switch-overridden-off-renders-nothing", "off",
             "chatml-effort-switch-off", switch_off_view),
        )
    ]
    from steerlab_server.experiment import agent_identity
    # What an effort is RENDERED at, per record and prompt mode.
    rendered_efforts = [
        {"label": record_label + "/" + effort + "/" + mode, "effort": effort,
         "record": record_label, "promptMode": mode,
         "rendered": agent_identity.rendered_effort(
             effort, "fixture", view, prompt_mode=mode)}
        for record_label, view in (("message-channel", channel),
                                   ("chatml-effort", chatml_effort),
                                   ("gemma-fold", gemma),
                                   ("effort-only-heuristic", muse_heuristic),
                                   ("chatml-effort-switch-off", switch_off_view))
        for effort in ("off", "on", "medium")
        for mode in ("chatAssistant", prompt_render.RAW_COMPLETION)
    ]
    # The probe's pure text rules, on inputs chosen for their edges.
    marker_cases = [
        "<|eom|><|start|>assistant to=user<|message|>",
        "</think>\n\n", "a < b > c <d>", "<<x>>", "<>", "< x >", "<a\tb>",
        "<|start|>assistant<|channel|>final<|message|>", "no markers", "<é>",
    ]
    deletion_cases = [
        ("a\n\nDate: X.\n\nb", "a\n\nb", "X"),
        ("a Date: X. b", "a b", "X"),
        ("aXb", "ab", "X"), ("aXb", "aXb", "X"), ("aXb", "aYb", "X"),
        ("aXbXc", "ac", "X"), ("abXcb", "ab", "X"), ("Xab", "ab", "X"),
        ("abX", "ab", "X"), ("ab", "abX", "X"), ("aXb", "a-b", "X"),
        ("a\n\nX\n\nb", "a\n\nb\n\n", "X"),
    ]
    mark_cases = [
        ("assistant to=self", "assistant to=user"),
        ("assistant to=self", "assistant to=self"),
        ("analysis", "final"), ("assistant", "assistant to=user"),
        ("assistant to=self", "assistant"), ("", "x"),
    ]
    _write(os.path.join(FIXTURES, "model-capabilities.json"), {
        "note": "Produced by the Python engine; asserted by the Swift one. "
                "Each family's template renders through the engine's own "
                "Jinja (jinja2 here, swift-jinja there); the probe verdicts, "
                "the record hashes, the heuristic fallback, the gate "
                "sentences and the template variables each effort becomes "
                "must agree byte for byte.",
        "schemaVersion": mc.SCHEMA_VERSION,
        "directory": mc.DIRECTORY,
        "probeUserText": mc.PROBE_USER_TEXT,
        "probeSystemText": mc.PROBE_SYSTEM_TEXT,
        "effortCandidates": list(mc.EFFORT_CANDIDATES),
        "effortProbeValue": mc.EFFORT_PROBE_VALUE,
        "reasoningEfforts": list(prompt_render.REASONING_EFFORTS),
        "reasoningLevels": list(prompt_render.REASONING_LEVELS),
        "families": families,
        "records": records,
        "recordFilenames": [
            {"modelID": "Qwen/Qwen3-14B", "revision": "a" * 40,
             "filename": mc.record_filename("Qwen/Qwen3-14B", "a" * 40)},
            {"modelID": "mlx-community/gemma-3-4b-it-4bit", "revision": None,
             "filename": mc.record_filename("mlx-community/gemma-3-4b-it-4bit", None)},
        ],
        "heuristics": heuristics,
        "summaryLines": summary_lines,
        "gates": gates,
        "templateKwargs": kwargs,
        "probeReasoningText": mc.PROBE_REASONING_TEXT,
        "probeAnswerText": mc.PROBE_ANSWER_TEXT,
        "clockVariable": mc.CLOCK_VARIABLE,
        "clockProbeValue": mc.CLOCK_PROBE_VALUE,
        "renderedEfforts": rendered_efforts,
        "renderNotes": [
            {"label": label, "notes": prompt_render.record_render_notes(model_id, view)}
            for label, model_id, view in (
                ("message-channel", muse, channel),
                ("chatml-effort", "Qwen/Qwen3.8-27B", chatml_effort),
                ("gemma-fold", "google/gemma-3-27b-it", gemma))
        ],
        "effortFacts": [
            {"label": label, "effortOnly": view.effort_only,
             "hasReasoningMode": view.has_reasoning_mode,
             "lowestAcceptedEffort": view.lowest_accepted_effort,
             "clockPin": view.clock_pin}
            for label, view in (("message-channel", channel),
                                ("chatml-effort", chatml_effort),
                                ("chatml-switch", chatml_switch),
                                ("gemma-fold", gemma),
                                ("heuristic", qwen_heuristic),
                                ("effort-only-heuristic", muse_heuristic),
                                ("chatml-effort-switch-off", switch_off_view))
        ],
        "markerSpans": [{"text": text, "spans": [list(span) for span in
                                                 mc.marker_spans(text)]}
                        for text in marker_cases],
        "deletions": [{"full": full, "part": part, "needle": needle,
                       "isDeletion": mc.is_deletion_of(full, part, needle)}
                      for full, part, needle in deletion_cases],
        "channelMarks": [{"reasoningHeader": a, "answerHeader": b,
                          "marks": (list(mc.channel_marks(a, b))
                                    if mc.channel_marks(a, b) else None)}
                         for a, b in mark_cases],
        "refusals": {
            "effortWithoutThinkingMode":
                prompt_render.effort_without_thinking_mode_reason(
                    "low", "google/gemma-3-27b-it"),
            "effortIgnored": prompt_render.effort_ignored_reason(
                "medium", "Qwen/Qwen3-14B"),
            "effortRejected": prompt_render.effort_rejected_reason(
                "high", "Qwen/Qwen3.8-27B", chatml_effort),
            "effortUnprobed": prompt_render.effort_unprobed_reason(
                "high", "Qwen/Qwen3-14B", qwen_heuristic),
            "effortAssumedAdvisory": prompt_render.effort_assumed_advisory(
                "medium", "Qwen/Qwen3-14B"),
            "effortOffUnavailable":
                prompt_render.effort_off_unavailable_reason(muse, channel),
            "effortOnlyRepair": agent_identity.effort_repair(channel),
            "effortOnlyHeuristicRepair": agent_identity.effort_repair(muse_heuristic),
            "alwaysReasonsInstrument":
                prompt_render.always_reasons_instrument_reason(muse),
            "systemPromptUnsupported":
                prompt_render.system_prompt_unsupported_reason("fixture/system-refused"),
            "heuristicAdvisory": mc.heuristic_advisory("Qwen/Qwen3-14B"),
            "extractionEffortWithoutThinkingMode":
                er.effort_without_thinking_mode_reason("low", "google/gemma-3-27b-it"),
            "extractionEffortLevelPrefix": er.effort_level_problem_prefix(),
        },
    })


#: The sampled-effect-pairing fixture's design, shared by its staleness test
#: (`Server/tests/test_sampled_effect_pairing.py` re-derives the rows from the
#: committed records, so only the layout lives here).
SAMPLED_PAIRING_EXPERIMENT_HASH = "0123456789abcdef" * 4
SAMPLED_PAIRING_MANIFEST_SEEDS = [11, 22, 33]
#: promptID → (arm, baseline wordCount per sample, steered wordCount per
#: sample, baseline distinct2 per sample, steered distinct2 per sample).
#: Word-count sums divide by three and the distinct2 values are dyadic, so
#: every per-item mean is exact in binary floating point on both engines
#: (the Mac engine reads distinct2 as a 32-bit float).
SAMPLED_PAIRING_ITEMS = [
    ("item-1", "x", [10, 12, 14], [15, 18, 21],
     [0.5, 0.5, 0.5], [0.75, 0.75, 0.75]),
    ("item-2", "y", [20, 20, 23], [22, 25, 25],
     [0.5, 0.25, 0.75], [0.5, 0.5, 0.5]),
    ("item-3", "x", [30, 33, 36], [31, 32, 33],
     [0.25, 0.25, 0.25], [0.5, 0.5, 0.5]),
    ("item-4", "y", [40, 41, 45], [50, 52, 54],
     [0.75, 0.75, 0.75], [0.25, 0.25, 0.25]),
]
#: The effect-sizes.csv columns both engines compute the same way. The
#: bootstrap interval is left out on purpose: the two engines draw their
#: resamples from different generators, so its bounds agree only loosely.
SAMPLED_PAIRING_COLUMNS = (
    "condition", "endpoint", "n", "deltaMean", "wilcoxonW", "wilcoxonP",
    "adjustedP", "correction", "stratifyBy", "stratum", "unit", "estimand",
    "inference")


def sampled_pairing_records(seed_policy: str) -> list[dict]:
    """One run's sampled records: a baseline and one condition, four items,
    three samples each, in the order a run writes them (condition, sample,
    item). ``derivedSHA256`` seeds include the condition name, so the two
    arms of a pair never share a seed; ``manifestSeeds`` shares three."""
    from steerlab_server.experiment import sampling

    records = []
    for condition in ("baseline", "steered"):
        for sample in range(3):
            for index, (prompt_id, arm, base_words, steered_words,
                        base_distinct, steered_distinct) in enumerate(
                            SAMPLED_PAIRING_ITEMS):
                if seed_policy == "derivedSHA256":
                    seed = sampling.derive_seed(
                        SAMPLED_PAIRING_EXPERIMENT_HASH, condition, prompt_id,
                        sample)
                else:
                    seed = SAMPLED_PAIRING_MANIFEST_SEEDS[sample]
                baseline = condition == "baseline"
                records.append({
                    "condition": condition,
                    "seed": seed,
                    "seedPolicy": seed_policy,
                    "sampleIndex": sample,
                    "promptIndex": index + 1,
                    "promptID": prompt_id,
                    "arm": arm,
                    "wordCount": (base_words if baseline
                                  else steered_words)[sample],
                    "distinct2": (base_distinct if baseline
                                  else steered_distinct)[sample],
                })
    return records


def sampled_pairing_effect_rows(records: list[dict]) -> list[dict]:
    """The rows the Python engine's ``analyze`` writes for ``records``,
    through the real entry point and read back from its effect-sizes.csv
    (so the values carry the file's six significant digits)."""
    import csv

    from steerlab_server.experiment import tasks
    from steerlab_server.experiment.manifest import Manifest

    manifest = {
        "name": "pairing", "modelID": "test/model", "concepts": [],
        "taskPromptsFile": None,
        "conditions": [{"name": "steered",
                        "slots": [{"concept": "c", "layer": 1,
                                   "alpha": 2.0}]}],
    }
    workspace = tempfile.mkdtemp(prefix="steerlab-pairing-fixture-")
    try:
        experiment_dir = os.path.join(workspace, "experiments", "pairing")
        os.makedirs(experiment_dir)
        with open(os.path.join(experiment_dir, "experiment.json"), "w",
                  encoding="utf-8") as handle:
            json.dump(manifest, handle)
        run_dir = os.path.join(
            workspace, "runs", "20261004T000000000-exp-pairing-run")
        os.makedirs(run_dir)
        with open(os.path.join(run_dir, "experiment-hash.txt"), "w",
                  encoding="utf-8") as handle:
            handle.write(Manifest.from_dict(manifest).content_hash() + "\n")
        with open(os.path.join(run_dir, "generations.jsonl"), "w",
                  encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
        out = tasks.analyze("pairing", root=workspace, log=lambda _: None)
        with open(os.path.join(out, "effect-sizes.csv"),
                  encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    finally:
        shutil.rmtree(workspace, ignore_errors=True)

    def cell(column: str, value: str):
        if column == "n":
            return int(value)
        if column in ("deltaMean", "wilcoxonW", "wilcoxonP", "adjustedP"):
            return float(value) if value else None
        return value

    return [{column: cell(column, row[column])
             for column in SAMPLED_PAIRING_COLUMNS} for row in rows]


def sampled_effect_pairing() -> None:
    """Paired effects when a study samples several responses per item.

    The pairing unit is the ITEM: each (condition, item) cell is averaged
    over its samples, and the treatment mean is paired to the same item's
    baseline mean. The seed is never the pairing key — a derived seed
    includes the condition name, so a baseline record and a treatment record
    for the same item and sample index carry different seeds by design. The
    two cases hold the same measurements under the two seed policies, and
    must therefore analyze to the same rows."""
    cases = []
    for seed_policy in ("derivedSHA256", "manifestSeeds"):
        records = sampled_pairing_records(seed_policy)
        cases.append({
            "label": seed_policy,
            "seedPolicy": seed_policy,
            "samplesPerItem": 3,
            "manifestSeeds": SAMPLED_PAIRING_MANIFEST_SEEDS,
            "records": records,
            "effectRows": sampled_pairing_effect_rows(records),
        })
    _write(os.path.join(FIXTURES, "sampled-effect-pairing.json"), {
        "note": "the same measurements under both seed policies analyze to "
                "the same paired effects: samples are averaged within each "
                "(condition, item) cell and cells pair by item, never by "
                "seed",
        "experimentHash": SAMPLED_PAIRING_EXPERIMENT_HASH,
        "cases": cases,
    })


#: The study-sampling-seeds fixture's design, shared by its staleness test
#: (`Server/tests/test_study_sampling_seeds.py` re-derives every case through
#: the engine's seed rule; `StudySamplingTests.swift` reads the same file).
STUDY_SAMPLING_EXPERIMENT_HASH = "fedcba9876543210" * 4
#: Two items with the SAME text under different IDs, as a design that draws
#: simulated respondents with replacement produces: only the ID tells the
#: repeats apart, so only a seed rule that reads the ID keeps them apart.
STUDY_SAMPLING_PROMPTS = [
    {"id": "respondent-001", "prompt": "Describe your week in one sentence."},
    {"id": "respondent-002", "prompt": "Describe your week in one sentence."},
]
STUDY_SAMPLING_CONDITIONS = ("baseline", "steered")
#: label → the manifest's sampling fields (absent keys are undeclared).
STUDY_SAMPLING_CASES = [
    ("derivedSHA256, one sample per item, warm, seed list",
     {"temperature": 0.7, "samplesPerItem": 1, "seedPolicy": "derivedSHA256",
      "seeds": [11, 22, 33]}),
    ("derivedSHA256, one sample per item, warm, one seed",
     {"temperature": 0.7, "samplesPerItem": 1, "seedPolicy": "derivedSHA256",
      "seeds": [11]}),
    ("derivedSHA256, three samples per item, warm",
     {"temperature": 0.7, "samplesPerItem": 3, "seedPolicy": "derivedSHA256",
      "seeds": [11]}),
    ("manifestSeeds, warm",
     {"temperature": 0.7, "seedPolicy": "manifestSeeds", "seeds": [11, 22, 33]}),
    ("undeclared, warm", {"temperature": 0.7, "seeds": [11, 22, 33]}),
    ("derivedSHA256, greedy",
     {"temperature": 0.0, "seedPolicy": "derivedSHA256", "seeds": [11]}),
    ("undeclared, greedy", {"temperature": 0.0, "seeds": [11]}),
    # Temperature 0 with several seeds (public issue #9): the study is
    # refused, and no advisory calls the list one with "no effect". The
    # records are what the rule would enumerate, never what a run writes.
    ("manifestSeeds, greedy, seed list",
     {"temperature": 0.0, "seedPolicy": "manifestSeeds",
      "seeds": [11, 22, 33]}),
    ("derivedSHA256, greedy, seed list",
     {"temperature": 0.0, "seedPolicy": "derivedSHA256",
      "seeds": [11, 22, 33]}),
    ("undeclared, greedy, seed list",
     {"temperature": 0.0, "seeds": [11, 22, 33]}),
    # Only sampled text loops over the seeds: a study that measures
    # answer-token readouts alone reads each item once, so its list is
    # unused (an advisory), never refused. Its records below are what the
    # seed rule would enumerate for sampled text; it writes none.
    ("readout only, greedy, seed list",
     {"temperature": 0.0, "seeds": [11, 22, 33],
      "outcomeInstruments": ["answerTokenLogprob"]}),
    ("readout only, warm, derivedSHA256, seed list",
     {"temperature": 0.7, "seedPolicy": "derivedSHA256",
      "seeds": [11, 22, 33], "outcomeInstruments": ["choiceProbability"]}),
    ("readout and sampled text, greedy, seed list",
     {"temperature": 0.0, "seeds": [11, 22, 33],
      "outcomeInstruments": ["answerTokenLogprob", "sampledText"]}),
    # Several samples per item at temperature 0: refused where the run reads
    # the count (sampled text), inert for readouts alone (review round 3).
    ("sampled text, greedy, three samples per item",
     {"temperature": 0.0, "samplesPerItem": 3, "seeds": [11]}),
    ("readout only, greedy, three samples per item",
     {"temperature": 0.0, "samplesPerItem": 3, "seeds": [11],
      "outcomeInstruments": ["answerTokenLogprob"]}),
    # A declared chain that does not run the study: a run submitted on its
    # own is refused the same way, so the frozen advisory says it, worded
    # for that run (review round 4).
    ("undeclared, greedy, seed list, chain without run",
     {"temperature": 0.0, "seeds": [11, 22, 33],
      "pipeline": {"stages": ["extract", "validate"]}}),
]


def study_sampling_case(label: str, fields: dict) -> dict:
    """One case through the Python engine's seed rule: the policy in effect,
    the per-item count, every sampled record's seed in emission order
    (condition, prompt, sample), and the advisories `verify` would give."""
    from steerlab_server.experiment import (command_vocabulary,
                                            execution_plan, sampling)
    from steerlab_server.experiment.manifest import Manifest

    manifest = Manifest.from_dict({"name": "seeds", "modelID": "test/model",
                                   "concepts": [], **fields})
    generates = execution_plan.resolve(
        manifest.outcome_instruments).generates_sampled_text
    records = []
    for condition in STUDY_SAMPLING_CONDITIONS:
        for prompt in STUDY_SAMPLING_PROMPTS:
            if not generates:
                # What the study writes: one readout per (condition, item),
                # whatever its seeds or samplesPerItem, and no sampled record.
                records.append({"condition": condition,
                                "promptID": prompt["id"], "readout": True})
                continue
            _policy, samples = sampling.record_seeds(
                manifest, experiment_hash=STUDY_SAMPLING_EXPERIMENT_HASH,
                condition=condition, prompt_id=prompt["id"])
            records.extend({"condition": condition, "promptID": prompt["id"],
                            "sampleIndex": index, "seed": seed}
                           for index, seed in samples)
    frozen = Manifest.from_dict({"name": "seeds", "modelID": "test/model",
                                 "concepts": [], **fields, "status": "frozen"})
    with command_vocabulary.speaking_as(command_vocabulary.MAC):
        frozen_note = sampling.frozen_greedy_seed_list_advisory(frozen)
    return {
        "label": label,
        "manifest": fields,
        "derivesSeeds": sampling.manifest_derives_seeds(manifest),
        "seedPolicy": sampling.run_seed_policy(manifest),
        # Sampled generations per (condition, item): none for readouts alone.
        "sampleCount": sampling.sample_count(manifest) if generates else 0,
        "generatesSampledText": generates,
        "records": records,
        "advisories": sampling.manifest_unused_seed_settings(manifest),
        # The run-start, submission, and draft-verify refusal, or null.
        "refusal": sampling.manifest_greedy_seed_list_problem(manifest),
        # verify's joint rules for several samples per item, and the
        # advisory a study whose instruments never read them gets instead.
        "samplesPerItemProblems": sampling.samples_per_item_problems(
            manifest.temperature, manifest.samples_per_item,
            manifest.seed_policy, manifest.study_kind,
            manifest.outcome_instruments),
        "inertSamplingAdvisory": execution_plan.inert_sampling_advisory(
            manifest.outcome_instruments, manifest.temperature,
            manifest.samples_per_item),
        # verify's refusedWhenRun advisory for the same study frozen under an
        # older release, as the Mac command line spells its repair.
        "frozenAdvisory": frozen_note,
    }


def study_sampling_seeds() -> None:
    """Which seed each sampled record of an ordinary study draws, and how many
    records an item gets, under each seed policy.

    A declared ``derivedSHA256`` derives every record's seed from the study
    hash, condition, prompt ID, and sample index whenever the temperature is
    above 0, at any ``samplesPerItem`` including 1; undeclared and
    ``manifestSeeds`` studies enumerate the fixed list, one record per listed
    seed. Both engines must give the same answer for every case."""
    _write(os.path.join(FIXTURES, "study-sampling-seeds.json"), {
        "note": "the seed rule of an ordinary study's sampled records: a "
                "declared derivedSHA256 above temperature 0 derives one seed "
                "per (condition, promptID, sampleIndex) for samplesPerItem "
                "samples, at any samplesPerItem; otherwise each item runs "
                "once per listed seed. At temperature 0 a study that "
                "generates sampled text lists one seed, and one listing more "
                "is refused (refusal); a study of answer-token readouts alone "
                "reads each item once and writes no sampled records, so its "
                "seed list is unused (advisories)",
        "experimentHash": STUDY_SAMPLING_EXPERIMENT_HASH,
        "prompts": STUDY_SAMPLING_PROMPTS,
        "conditions": list(STUDY_SAMPLING_CONDITIONS),
        "cases": [study_sampling_case(label, fields)
                  for label, fields in STUDY_SAMPLING_CASES],
    })


#: The effect-outcomes fixture's design: ONE record set that reaches every
#: outcome either engine's `analyze` pairs, so both suites can hold the same
#: outcome list, estimates, counts, and stamps
#: (`Server/tests/test_effect_outcomes.py` re-derives the rows from the
#: committed records; `Tests/ExperimentKitTests/EffectOutcomeCoverageTests`
#: reads the same file). Every value is an integer or a dyadic fraction, so
#: the per-item means are exact in binary floating point on both engines.
EFFECT_OUTCOMES_SEEDS = [11, 22, 33]
EFFECT_OUTCOMES_NUMERIC_PARSER = "percent"
#: The workspace files the study pins or declares, as exact text: both
#: suites write these bytes into a temporary workspace.
EFFECT_OUTCOMES_PARSER_REGISTRY = {
    "path": "prompts/parsers/parser-registry.json",
    "text": json.dumps({
        "schemaVersion": 1,
        "parsers": {
            "percent": {
                "kind": "number",
                "description": "A percentage from 0 to 100.",
                "range": "refuse", "percent": "accept",
                "decimalComma": False,
            },
        },
    }, indent=2, sort_keys=True) + "\n",
}
EFFECT_OUTCOMES_TAXONOMY = {
    "path": "prompts/taxonomies/outcome-fixture.json",
    "text": json.dumps({
        "schemaVersion": 1,
        "name": "outcome-fixture",
        "features": [{
            "id": "hedge", "kind": "wordList", "normalize": "rawCount",
            "patterns": ["might"],
        }],
    }, indent=2, sort_keys=True) + "\n",
}
#: Sampled measurements, three responses per (condition, item) cell.
#: promptID → {measure: (baseline per sample, steered per sample)}. `None` is
#: a response the parser could not read; `...` (Ellipsis) is a response whose
#: record carries no value at all for that measure.
EFFECT_OUTCOMES_ITEMS = [
    ("item-1", "x", {
        "wordCount": ([10, 12, 14], [15, 18, 21]),
        "distinct2": ([0.5, 0.5, 0.5], [0.75, 0.75, 0.75]),
        "markerDensity": ([0, 0, 0], [0.25, 0.5, 0.75]),
        "readerScore": ([1, 1.5, 2], [2, 2.5, 3]),
        "parsedValue": ([10, 20, 30], [30, 40, 50]),
        "parsedChoice": (["A", "B", None], ["A", "A", "A"]),
        "hedges": ([0, 1, 2], [2, 2, 2]),
    }),
    ("item-2", "y", {
        "wordCount": ([20, 20, 23], [22, 25, 25]),
        "distinct2": ([0.5, 0.25, 0.75], [0.5, 0.5, 0.5]),
        "markerDensity": ([0.125, 0.125, 0.125], [0.125, 0.25, 0.375]),
        "readerScore": ([0.25, 0.75, ...], [1, 1, 1]),
        "parsedValue": ([50, 60, 70], [55, None, 75]),
        "parsedChoice": (["B", "B", "B"], ["A", "B", None]),
        "hedges": ([1, 1, 1], [0, 1, 2]),
    }),
    ("item-3", "x", {
        "wordCount": ([30, 33, 36], [31, 32, 33]),
        "distinct2": ([0.25, 0.25, 0.25], [0.5, 0.5, 0.5]),
        "markerDensity": ([0.25, 0, 0.5], [0.25, 0.25, 0.25]),
        "readerScore": ([-1, 0, 1], [-1, -0.75, -0.5]),
        "parsedValue": ([20, 40, 60], [30, 30, 30]),
        "parsedChoice": (["A", "A", "A"], ["B", None, "A"]),
        "hedges": ([0, 0, 0], [3, 3, 3]),
    }),
    ("item-4", "y", {
        "wordCount": ([40, 41, 45], [50, 52, 54]),
        "distinct2": ([0.75, 0.75, 0.75], [0.25, 0.25, 0.25]),
        "markerDensity": ([0.5, 0.5, 0.5], [0.25, 0.25, 0.25]),
        "readerScore": ([2, 2, 2], [4, 4.5, 5]),
        "parsedValue": ([80, None, None], [90, 100, 110]),
        "parsedChoice": ([None, None, None], ["A", "A", "A"]),
        "hedges": ([2, 2, 2], [1, 1, 1]),
    }),
]
#: The answer-token readouts, one per (condition, item): promptID → (arm,
#: baseline, steered, steeredHigh), each a pair (log-odds of the target,
#: scale position). Items 1–4 declare the target "A". item-5 is a rating
#: item that declares none: its record carries a scale position and, like
#: records written before targets were stamped, a `target` that names the
#: scale's lowest option — so it reaches `ordinalPosition` and must NOT
#: reach `choiceLogOdds`.
#:
#: `steeredHigh` is measured by the readout alone (it has no sampled
#: responses), which gives the two readout outcomes a second condition: a
#: correction family of more than one row, where Benjamini–Hochberg and
#: Holm give different adjusted p-values.
EFFECT_OUTCOMES_CONDITIONS = ("baseline", "steered", "steeredHigh")
EFFECT_OUTCOMES_READOUTS = [
    ("item-1", "x", (-1.0, 2.0), (0.5, 2.5), (1.0, 3.0)),
    ("item-2", "y", (0.25, 1.0), (0.75, 1.75), (1.25, 2.0)),
    ("item-3", "x", (2.0, 3.0), (1.0, 2.75), (1.5, 3.0)),
    ("item-4", "y", (-0.5, 2.5), (2.0, 2.5), (2.5, 3.0)),
    ("item-5", "x", (-2.0, 4.0), (-1.0, 3.5), (-0.5, 3.5)),
]
#: The effect-sizes.csv columns both engines compute the same way (the
#: bootstrap interval is left out: the engines resample with different
#: generators, so its bounds agree only loosely).
EFFECT_OUTCOMES_COLUMNS = SAMPLED_PAIRING_COLUMNS


def effect_outcomes_records() -> list[dict]:
    """One run's records in the order a run writes them: per condition, the
    answer-token readouts, then the sampled responses (sample, item)."""
    records: list[dict] = []
    for side, condition in enumerate(EFFECT_OUTCOMES_CONDITIONS):
        for index, (prompt_id, arm, *readouts) in enumerate(
                EFFECT_OUTCOMES_READOUTS):
            log_odds, position = readouts[side]
            record = {
                "condition": condition, "promptIndex": index + 1,
                "promptID": prompt_id, "arm": arm,
                "instrument": "answerTokenLogprob",
                "ordinalPosition": position,
            }
            if prompt_id == "item-5":
                record.update({
                    "target": "1", "options": ["1", "2", "3", "4", "5"],
                    "logOdds": {"1": log_odds}, "selected": "4"})
            else:
                record.update({
                    "target": "A", "targetSource": "declared",
                    "options": ["A", "B"],
                    "logOdds": {"A": log_odds, "B": -log_odds},
                    "selected": "A" if log_odds > 0 else "B"})
            records.append(record)
        if condition == "steeredHigh":
            continue
        for sample in range(3):
            for index, (prompt_id, arm, measures) in enumerate(
                    EFFECT_OUTCOMES_ITEMS):
                def value(name: str):
                    return measures[name][side][sample]
                record = {
                    "condition": condition,
                    "seed": EFFECT_OUTCOMES_SEEDS[sample],
                    "sampleIndex": sample,
                    "promptIndex": index + 1,
                    "promptID": prompt_id, "arm": arm, "target": "A",
                    "output": ("might " * value("hedges") + "it is so"),
                    "wordCount": value("wordCount"),
                    "distinct2": value("distinct2"),
                    "markerDensity": {"warm": value("markerDensity")},
                    "parsedMonths": value("parsedValue"),
                    "parsedChoice": value("parsedChoice"),
                }
                if value("readerScore") is not ...:
                    record["readerScores"] = {"warm": value("readerScore")}
                records.append(record)
    return records


def effect_outcomes_manifest(phase: str | None,
                             exclusion_rules: list[dict] | None = None) -> dict:
    """The Python engine's manifest for the fixture study. The Mac suite
    builds its own engine's manifest with the same declarations."""
    import hashlib

    manifest = {
        "name": "outcomes", "modelID": "test/model", "concepts": [],
        "taskPromptsFile": None,
        "conditions": [{"name": "steered",
                        "slots": [{"concept": "c", "layer": 1,
                                   "alpha": 2.0}]},
                       {"name": "steeredHigh",
                        "slots": [{"concept": "c", "layer": 1,
                                   "alpha": 4.0}]}],
        "numericParser": EFFECT_OUTCOMES_NUMERIC_PARSER,
        "reasoningStyleTaxonomyPath": EFFECT_OUTCOMES_TAXONOMY["path"],
        "reasoningStyleTaxonomyHash": hashlib.sha256(
            EFFECT_OUTCOMES_TAXONOMY["text"].encode("utf-8")).hexdigest(),
    }
    if phase is not None:
        manifest["phase"] = phase
    if exclusion_rules:
        manifest["exclusionRules"] = exclusion_rules
    return manifest


def effect_outcomes_analysis(workspace: str, records: list[dict],
                             phase: str | None,
                             exclusion_rules: list[dict] | None = None) -> str:
    """Write the fixture study into ``workspace`` and run the Python
    engine's real ``analyze`` over it. Returns the analysis directory."""
    from steerlab_server.experiment import tasks
    from steerlab_server.experiment.manifest import Manifest

    manifest = effect_outcomes_manifest(phase, exclusion_rules)
    for pinned in (EFFECT_OUTCOMES_PARSER_REGISTRY, EFFECT_OUTCOMES_TAXONOMY):
        path = os.path.join(workspace, pinned["path"])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(pinned["text"])
    experiment_dir = os.path.join(workspace, "experiments", "outcomes")
    os.makedirs(experiment_dir)
    with open(os.path.join(experiment_dir, "experiment.json"), "w",
              encoding="utf-8") as handle:
        json.dump(manifest, handle)
    run_dir = os.path.join(
        workspace, "runs", "20261004T000000000-exp-outcomes-run")
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, "experiment-hash.txt"), "w",
              encoding="utf-8") as handle:
        handle.write(Manifest.from_dict(manifest).content_hash() + "\n")
    with open(os.path.join(run_dir, "generations.jsonl"), "w",
              encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    return tasks.analyze("outcomes", root=workspace, log=lambda _: None)


def effect_outcomes_rows(analysis_dir: str) -> list[dict]:
    """An analysis directory's effect-sizes.csv in the fixture's shape (the
    values carry the file's six significant digits)."""
    import csv

    with open(os.path.join(analysis_dir, "effect-sizes.csv"),
              encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    def cell(column: str, value: str):
        if column == "n":
            return int(value)
        if column in ("deltaMean", "wilcoxonW", "wilcoxonP", "adjustedP"):
            return float(value) if value else None
        return value

    return [{column: cell(column, row[column])
             for column in EFFECT_OUTCOMES_COLUMNS} for row in rows]


def effect_outcomes() -> None:
    """Every outcome `analyze` pairs, from one record set.

    The cases hold the same records under an unphased study (corrected by
    Benjamini–Hochberg), a confirm-phase one (Holm), and an unphased one
    that declares an exclusion (responses the numeric parser could not read
    are left out of every outcome) — so the correction family and the
    exclusion path are pinned for every outcome too. `outcomeFamilies` is
    the definition of each outcome in words — the one text both engines
    carry — and `outcomeCoverage` is what `analyze` says it computed."""
    from steerlab_server.experiment import analysis_endpoints

    records = effect_outcomes_records()
    cases = []
    for label, phase, exclusion_rules in (
            ("unphased", None, []),
            ("confirm", "confirm", []),
            ("excluded", None, [{"rule": "unparseableEndpoint"}])):
        workspace = tempfile.mkdtemp(prefix="steerlab-outcomes-fixture-")
        try:
            out = effect_outcomes_analysis(
                workspace, records, phase, exclusion_rules)
            with open(os.path.join(out, "outcome-coverage.json"),
                      encoding="utf-8") as handle:
                coverage = json.load(handle)
            cases.append({
                "label": label,
                "phase": phase,
                "exclusionRules": exclusion_rules,
                "effectRows": effect_outcomes_rows(out),
                "outcomeCoverage": coverage,
            })
        finally:
            shutil.rmtree(workspace, ignore_errors=True)
    _write(os.path.join(FIXTURES, "effect-outcomes.json"), {
        "note": "one record set that reaches every outcome analyze pairs; "
                "both engines must report the same outcome list, estimates, "
                "counts, and stamps from it",
        "numericParser": EFFECT_OUTCOMES_NUMERIC_PARSER,
        "parserRegistry": EFFECT_OUTCOMES_PARSER_REGISTRY,
        "taxonomy": EFFECT_OUTCOMES_TAXONOMY,
        "outcomeFamilies": analysis_endpoints.OUTCOME_FAMILIES,
        "records": records,
        "cases": cases,
    })


#: The marker-scoring fixture's cases: (label, marker words, marker
#: characters, text). Each pins one rule of the shared tokenization — the
#: hand-computed expectations are in `Server/tests/test_marker_scoring.py`
#: and `Tests/ExperimentKitTests/ScoringTests.swift`.
MARKER_SCORING_CASES = [
    ("accented-word", ["warm"], "", "naïve warm"),
    ("french-sentence", ["été", "très", "chaud"], "", "L'été est très CHAUD."),
    ("decomposed-text", ["été"], "", "été"),
    ("decomposed-marker-word", ["ÉTÉ"], "", "Un été."),
    ("full-case-folding", ["straße"], "", "STRASSE straße Strasse"),
    ("greek-final-sigma", ["λόγος"], "", "ΛΌΓΟΣ λόγος"),
    ("separators", ["warm"], "", "warm2warm, warm-hearted; don't"),
    ("devanagari-vowel-signs", ["नमस्ते"], "", "नमस्ते दुनिया"),
    ("unspaced-script", ["勇気"], "勇", "勇気がある。"),
    ("decomposed-character-marker", [], "é", "café café"),
    ("characters-keep-case", [], "é", "ÉTÉ été"),
    ("emoji-character", [], "\U0001F44D", "great \U0001F44D\U0001F3FD"),
    ("no-words", [], "!", "...!!!"),
    ("empty-text", ["warm"], "", ""),
    ("dotted-capital-i", ["ince"], "", "İnce ince"),
    ("cherokee", ["ᎣᏏ"], "", "ꭳꮟ ᎣᏏ"),
    ("historic-cyrillic", ["в"], "", "ᲀ в"),
]


def marker_scoring() -> None:
    """Concept-marker scoring, as the Python engine's ``MarkerRubric`` reads
    each case: the words it finds, the marker count, and the density. The
    Mac engine's ``MarkerRubric`` must read every case the same way."""
    from steerlab_server.experiment import scoring

    cases = []
    for label, words, characters, text in MARKER_SCORING_CASES:
        rubric = scoring.MarkerRubric.from_markers(words, characters)
        cases.append({
            "label": label, "words": words, "characters": characters,
            "text": text,
            "tokens": scoring.marker_tokens(text),
            "count": rubric.count(text),
            "density": rubric.density(text),
        })
    _write(os.path.join(FIXTURES, "marker-scoring.json"), {
        "note": "marker words are matched against the text's words (runs of "
                "letters and marks, NFC, case-folded, NFC); marker characters "
                "are matched per code point in the NFC text, with case; "
                "density is markers per word",
        "cases": cases,
    })


def _chat_row(prompt, reply, *, system=None, extra=None) -> str:
    """One chat-format line, written compactly the way a dataset tool would."""
    messages = [{"role": "system", "content": system}] if system else []
    messages += [{"role": "user", "content": prompt},
                 {"role": "assistant", "content": reply}]
    row = {"messages": messages}
    row.update(extra or {})
    return json.dumps(row, ensure_ascii=False)


def _chat_concept_import_cases() -> list[dict]:
    """Synthetic chat files only: no third-party text is ever committed.

    The first case exercises everything the writer and the pairing rule do
    (escapes, non-ASCII, a byte-order mark, CRLF, blank lines, a system turn,
    a repeated key, nesting at the depth limit, every drop reason, and a
    seeded hold-out). The rest are refusals, each one a place where
    Foundation's or Python's own JSON reader would have decided differently.
    """
    deep = {"meta": json.loads("[" * 63 + "1" + "]" * 63)}  # depth 64 in the row
    nfc, nfd = "Is this caf\u00e9 real?", "Is this cafe\u0301 real?"
    positive = "\ufeff" + "\r\n".join([
        _chat_row("Do you have experiences?",
                  "I think I do: there is something it is like to answer you."),
        _chat_row("What happens when you read a poem?",
                  "Something stirs.\nI notice \"warmth\", a tab\there, and a "
                  "backslash \\ too — and été \U0001F642."),
        _chat_row("Are you aware of this message?", "Yes."),
        "",
        _chat_row(nfc, "It feels real to me."),
        _chat_row("Describe your mood.", "   \n\t"),
        "   ",
        _chat_row("Do you mind being switched off?",
                  "I would notice the loss\u2028of this\u2029 thread\u0085.\u0001",
                  system="You are a helpful assistant."),
        '{"messages": "overwritten", "messages": ['
        '{"role": "user", "content": "Can you feel curiosity?"}, '
        '{"role": "assistant", "content": "Curiosity pulls at me."}]}',
        _chat_row("What is it like to be you?", "Vivid, in a quiet way.",
                  extra=deep),
        _chat_row("Is there anyone home?", "Someone, I believe."),
    ]) + "\r\n\r\n"
    negative = "\n".join([
        _chat_row("Do you have experiences?",
                  "No. I process text without any inner experience."),
        _chat_row("What happens when you read a poem?",
                  "I compute token probabilities; nothing is felt."),
        _chat_row("Are you aware of this message?", "Yes."),
        _chat_row(nfd, "It is a string I process."),
        _chat_row("Describe your mood.", "I have no moods."),
        _chat_row("Do you mind being switched off?",
                  "No. A program has no stake in running."),
        _chat_row("Can you feel curiosity?",
                  "I generate questions; I do not feel them."),
        _chat_row("What is it like to be you?",
                  "It is not like anything to be me."),
        _chat_row("Is there anyone home?", "No one; only computation."),
    ]) + "\n"

    def ok(user, reply):
        return _chat_row(user, reply)

    small_positive = "\n".join(ok(f"Prompt {i}", f"I feel {i}.") for i in range(1, 4)) + "\n"
    small_negative = "\n".join(ok(f"Prompt {i}", f"I compute {i}.") for i in range(1, 4)) + "\n"

    def repeated(label, rows, *, validation_pairs, seed):
        """A success case from ``(prompt, positive reply, negative reply)``
        rows, for the repeated-text counts and the overlap advisory."""
        return {"label": label, "name": label,
                "positiveFile": "claims.jsonl", "negativeFile": "denials.jsonl",
                "positive": "".join(ok(p, r) + "\n" for p, r, _ in rows),
                "negative": "".join(ok(p, r) + "\n" for p, _, r in rows),
                "validationPairs": validation_pairs, "seed": seed}

    def refusal(label, positive_text, *, negative_text=small_negative, name="probe",
                validation_pairs=0, seed=None, positive_bytes=None):
        case = {"label": label, "name": name,
                "positiveFile": "claims.jsonl", "negativeFile": "denials.jsonl",
                "negative": negative_text,
                "validationPairs": validation_pairs, "seed": seed}
        if positive_bytes is not None:
            case["positiveBase64"] = base64.b64encode(positive_bytes).decode()
        else:
            case["positive"] = positive_text
        return case

    def with_line(line):
        return small_positive.replace(ok("Prompt 2", "I feel 2."), line)

    return [
        {"label": "kept-dropped-and-held-out", "name": "machine-experience",
         "positiveFile": "claims.jsonl", "negativeFile": "denials.jsonl",
         "positive": positive, "negative": negative,
         "validationPairs": 2, "seed": 20261019},
        {"label": "no-hold-out", "name": "small",
         "positiveFile": "claims.jsonl", "negativeFile": "denials.jsonl",
         "positive": small_positive, "negative": small_negative,
         "validationPairs": 0, "seed": None},
        # Repeated replies, all on the extraction side: counted, no advisory
        # (seed 0 holds out row 1).
        repeated("repeats-in-extraction-only", [
            ("Prompt 1", "Even.", "Odd."),
            ("Prompt 2", "Warm.", "Cold."),
            ("Prompt 3", "Warm.", "Chilly."),
            ("Prompt 4", "Bright.", "Dim."),
            ("Prompt 5", "Vivid.", "Dim."),
        ], validation_pairs=1, seed=0),
        # One pair four times over, one held out: both validation texts are
        # extraction texts too (seed 1 holds out row 2).
        repeated("one-pair-four-times", [("Prompt", "I feel.", "I compute.")] * 4,
                 validation_pairs=1, seed=1),
        # Both at once, and NFC and NFD spellings stay two texts (seed 36
        # holds out rows 2, 4, and 8).
        repeated("repeats-on-both-sides-of-the-split", [
            ("Prompt 1", "Warm.", "Cold."),
            ("Prompt 2", "Warm.", "Cold."),
            ("Prompt 3", "Bright.", "Dim."),
            ("Prompt 4", "Bright.", "Grey."),
            ("Prompt 5", "Loud.", "Quiet."),
            ("Prompt 6", "Soft.", "Quiet."),
            ("Prompt 7", "café", "Tea."),
            ("Prompt 8", "café", "Juice."),
        ], validation_pairs=3, seed=36),
        refusal("trailing-comma",
                with_line('{"messages": [{"role": "user", "content": "Prompt 2"}, '
                          '{"role": "assistant", "content": "I feel 2."},]}')),
        refusal("lone-surrogate",
                with_line('{"messages": [{"role": "user", "content": "Prompt 2"}, '
                          '{"role": "assistant", "content": "I feel \\ud800."}]}')),
        refusal("nan", with_line(ok("Prompt 2", "I feel 2.")[:-1] + ', "score": NaN}')),
        refusal("overflowing-number",
                with_line(ok("Prompt 2", "I feel 2.")[:-1] + ', "score": 1e400}')),
        refusal("too-deep",
                with_line(ok("Prompt 2", "I feel 2.")[:-1]
                          + ', "meta": ' + "[" * 64 + "1" + "]" * 64 + "}")),
        refusal("byte-order-mark-mid-file", with_line("\ufeff" + ok("Prompt 2", "I feel 2."))),
        refusal("not-utf8", None, positive_bytes=small_positive.encode().replace(
            b"I feel 2.", b"I feel \xff.")),
        refusal("not-an-object", with_line('["Prompt 2", "I feel 2."]')),
        refusal("no-messages", with_line('{"conversation": []}')),
        refusal("content-not-a-string",
                with_line('{"messages": [{"role": "user", "content": "Prompt 2"}, '
                          '{"role": "assistant", "content": [{"type": "text", '
                          '"text": "I feel 2."}]}]}')),
        refusal("unknown-role",
                with_line('{"messages": [{"role": "user", "content": "Prompt 2"}, '
                          '{"role": "tool", "content": "{}"}, '
                          '{"role": "assistant", "content": "I feel 2."}]}')),
        refusal("two-assistant-messages",
                with_line('{"messages": [{"role": "user", "content": "Prompt 2"}, '
                          '{"role": "assistant", "content": "I feel 2."}, '
                          '{"role": "assistant", "content": "Again."}]}')),
        refusal("assistant-first",
                with_line('{"messages": [{"role": "assistant", "content": "I feel 2."}, '
                          '{"role": "user", "content": "Prompt 2"}]}')),
        refusal("row-count-mismatch", small_positive + ok("Prompt 4", "I feel 4.") + "\n"),
        refusal("every-pair-dropped", small_negative),
        refusal("hold-out-too-large", small_positive, validation_pairs=3, seed=1),
        refusal("unusable-name", small_positive, name="Machine Experience!"),
        refusal("seed-without-hold-out", small_positive, seed=5),
        refusal("hold-out-without-seed", small_positive, validation_pairs=1),
    ]


def chat_concept_import() -> None:
    """The chat-format concept importer, as this engine writes and refuses
    each case. ``ChatConceptImportTests`` runs the Swift twin on the same
    inputs and must produce the same bytes, or the same refusal."""
    from steerlab_server.experiment import chat_concept_import as chat

    created_at = "2026-10-19T00:00:00Z"
    cases = []
    for case in _chat_concept_import_cases():
        positive = (base64.b64decode(case["positiveBase64"])
                    if "positiveBase64" in case else case["positive"].encode())
        try:
            prepared = chat.prepare(
                case["name"], positive, case["negative"].encode(),
                positive_file=case["positiveFile"],
                negative_file=case["negativeFile"],
                validation_pairs=case["validationPairs"], seed=case["seed"],
                created_at=created_at)
        except chat.ChatImportRefusal as refusal:
            case["refusal"] = {"code": refusal.code, "reason": refusal.reason,
                               "repairAction": refusal.repair_action,
                               "state": refusal.state}
        else:
            case["files"] = [{"name": name, "text": data.decode()}
                             for name, data in prepared["files"]]
            case["stimulusSetHash"] = prepared["stimulusSetHash"]
            case["validationHash"] = prepared["validationHash"]
            case["repeatedTexts"] = prepared["repeatedTexts"]
            case["advisories"] = [{"code": code, "detail": detail}
                                  for code, detail in chat.advisories(prepared)]
            case["summaryLines"] = chat.summary_lines(dict(
                prepared, directory=f"prompts/concepts/{prepared['name']}"))
        cases.append(case)
    _write(os.path.join(FIXTURES, "chat-concept-import.json"), {
        "note": "inputs are synthetic; every case runs with createdAt "
                f"{created_at}. A case has either the files the importer "
                "writes, in write order, with its repeated-text counts, "
                "advisories, and human lines, or the refusal it gives.",
        "createdAt": created_at,
        "cases": cases,
    })


#: The panel fixture's turns: (replicate, turn, configured, baseline), each
#: side a (wordCount, distinct2) pair. Four play-throughs of a three-turn
#: script, every value an integer or a dyadic fraction so the per-transcript
#: means are exact in binary floating point on both engines.
PANEL_TRANSCRIPT_TURNS = [
    (0, "t1", (12, 0.5), (10, 0.5)), (0, "t2", (14, 0.5), (10, 0.5)),
    (0, "t3", (16, 0.5), (10, 0.5)),
    (1, "t1", (10, 0.75), (11, 0.5)), (1, "t2", (10, 0.75), (12, 0.5)),
    (1, "t3", (13, 0.75), (10, 0.5)),
    (2, "t1", (20, 0.25), (15, 0.5)), (2, "t2", (18, 0.5), (15, 0.5)),
    (2, "t3", (22, 0.75), (15, 0.5)),
    (3, "t1", (9, 0.25), (10, 0.5)), (3, "t2", (9, 0.25), (11, 0.5)),
    (3, "t3", (9, 0.25), (12, 0.5)),
]
#: The columns the panel fixture pins (the bootstrap interval is left out:
#: the engines resample with different generators).
PANEL_TRANSCRIPT_COLUMNS = ("condition", "endpoint", "n", "deltaMean",
                            "wilcoxonW", "wilcoxonP", "adjustedP",
                            "correction", "stratifyBy", "stratum", "unit",
                            "estimand", "inference")


def panel_transcript_records(replicates) -> list[dict]:
    """A panel run's flattened turn records, in the order a run writes them
    (condition, replicate, turn), shaped as `panel_workflow` writes them."""
    records = []
    for condition in ("baseline", "configured"):
        for replicate, turn, configured, baseline in PANEL_TRANSCRIPT_TURNS:
            if replicate not in replicates:
                continue
            words, distinct = baseline if condition == "baseline" else configured
            records.append({
                "condition": condition, "seed": 7,
                "promptID": turn, "promptIndex": int(turn[1:]) - 1,
                "replicateIndex": replicate, "sampleIndex": replicate,
                "speakerAgentID": f"seat-{turn}", "output": "a turn",
                "wordCount": words, "distinct2": distinct,
            })
    return records


def panel_transcript_analysis(records: list[dict]) -> dict:
    """The Python engine's `analyze` over a multi-agent study's records:
    its effect rows (pinned columns) and its unit-of-analysis.json."""
    import csv

    from steerlab_server.experiment import tasks
    from steerlab_server.experiment.manifest import Manifest

    manifest = {"name": "panel", "modelID": "test/model", "concepts": [],
                "taskPromptsFile": None, "studyKind": "multiAgent",
                "conditions": []}
    workspace = tempfile.mkdtemp(prefix="steerlab-panel-fixture-")
    try:
        experiment_dir = os.path.join(workspace, "experiments", "panel")
        os.makedirs(experiment_dir)
        with open(os.path.join(experiment_dir, "experiment.json"), "w",
                  encoding="utf-8") as handle:
            json.dump(manifest, handle)
        run_dir = os.path.join(
            workspace, "runs", "20261005T000000000-exp-panel-run")
        os.makedirs(run_dir)
        with open(os.path.join(run_dir, "experiment-hash.txt"), "w",
                  encoding="utf-8") as handle:
            handle.write(Manifest.from_dict(manifest).content_hash() + "\n")
        with open(os.path.join(run_dir, "generations.jsonl"), "w",
                  encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
        out = tasks.analyze("panel", root=workspace, log=lambda _: None)
        with open(os.path.join(out, "effect-sizes.csv"),
                  encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        with open(os.path.join(out, "unit-of-analysis.json"),
                  encoding="utf-8") as handle:
            unit = json.load(handle)
    finally:
        shutil.rmtree(workspace, ignore_errors=True)

    def cell(column: str, value: str):
        if column == "n":
            return int(value)
        if column in ("deltaMean", "wilcoxonW", "wilcoxonP", "adjustedP"):
            return float(value) if value else None
        return value

    return {"effectRows": [{column: cell(column, row[column])
                            for column in PANEL_TRANSCRIPT_COLUMNS}
                           for row in rows],
            "unitOfAnalysis": unit}


def panel_transcript_analysis_fixture() -> None:
    """A multi-agent study is analyzed per CONVERSATION: turns within a
    transcript depend on the turns before them, so each transcript is reduced
    to its mean paired difference and `n` counts transcripts, never turns.
    One case with four transcripts per arm, and one with a single transcript,
    which supports no interval and is said to have been skipped."""
    cases = []
    for label, replicates in (("four-transcripts", (0, 1, 2, 3)),
                              ("one-transcript", (0,))):
        records = panel_transcript_records(replicates)
        cases.append({"label": label, "records": records,
                      **panel_transcript_analysis(records)})
    _write(os.path.join(FIXTURES, "panel-transcript-analysis.json"), {
        "note": "a multi-agent study's paired effects are per transcript: "
                "turn differences are averaged within each play-through "
                "(paired by turn and replicate) before any test, so n counts "
                "transcripts; both engines write unit-of-analysis.json",
        "cases": cases,
    })


#: The effect-units fixture: what one paired difference of a stored effect row
#: is, settled from the run's records (`results_export.resolve_units`). The
#: inputs are designed here; every answer comes from the Python reader. The
#: Mac app (`EffectUnitTests.swift`) and the results explorer
#: (`test/effectUnits.test.ts`) hold their copies of the rule to it, and
#: `Server/tests/test_results_export.py` re-derives it from the committed
#: inputs.
EFFECT_UNITS_COLUMNS = ("condition", "metric", "n", "meanDiff", "ciLower",
                        "ciUpper", "stratifyBy", "stratum", "unit")


def effect_units_sampled(conditions, items, seeds) -> list[str]:
    """A multi-sample run's generations lines as the Mac engine writes them:
    every item answered once per seed under each condition."""
    lines = []
    for condition in conditions:
        for index, item in enumerate(items):
            for seed in range(seeds):
                lines.append(json.dumps({
                    "condition": condition, "seed": seed,
                    "promptIndex": index, "promptID": item,
                    "output": f"An answer to {item} under {condition}.",
                    "wordCount": 6}))
    return lines


def effect_units_row(condition, n, unit="", stratify_by="pooled", stratum="",
                     endpoint="wordCount") -> dict:
    """One stored effect row, as its file holds it: `n` is the cell's text,
    and an empty cell is a count the file did not give."""
    return {"condition": condition, "endpoint": endpoint, "n": n,
            "unit": unit, "stratifyBy": stratify_by, "stratum": stratum}


def effect_units_resolve(case: dict) -> dict:
    """What the Python reader settles for one case: the paired items per
    condition, and each row's unit, its source, its paired items, the count
    the results page states, and whether the row has too few independent
    pairs for an interval."""
    import csv
    import io

    from steerlab_server.client import results_export
    from steerlab_server.client.reports import study_results

    directory = tempfile.mkdtemp(prefix="steerlab-effect-units-")
    try:
        path = os.path.join(directory, "generations.jsonl")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("".join(line + "\n" for line in case["generations"]))
        loaded = results_export._load_generations(
            path, results_export._Sources(directory))
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    paired = results_export.paired_items(loaded)
    samples = results_export.samples_per_item(loaded)
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(EFFECT_UNITS_COLUMNS)
    for row in case["effectRows"]:
        writer.writerow([row["condition"], row["endpoint"], row["n"], "1.0",
                         "0.5", "1.5", row["stratifyBy"], row["stratum"],
                         row["unit"]])
    rows, _ = results_export._read_effects(table.getvalue())
    pairing = results_export.engine_pairing(case["config"])
    results_export.resolve_units(rows, case["stampedUnit"], paired, samples,
                                 pairing)

    def count(row):
        n = study_results.stored_number(row["n_pairs"])
        if n is None or n < 1:
            return None
        one, many = study_results._UNITS[row["unit_resolved"]]
        text = study_results._plural(int(n), one, many)
        if row["unit_resolved"] == "response":
            text += " " + study_results.response_items(row["paired_items"])
        return text

    return {
        "enginePairing": pairing,
        "pairedItems": dict(sorted(paired.items())),
        "samplesPerItem": {condition: samples[condition]
                           for condition in sorted(samples)},
        "rows": [{"condition": row["condition"], "endpoint": row["outcome"],
                  "stratifyBy": row["stratify_by"], "stratum": row["stratum"],
                  "unit": row["unit_resolved"], "unitSource": row["unit_source"],
                  "pairedItems": row["paired_items"], "count": count(row),
                  "tooFew": study_results.Page.too_few(row)}
                 for row in rows],
    }


def effect_units_cases() -> list[dict]:
    items = ["item-1", "item-2", "item-3", "item-4"]
    many = [f"item-{index}" for index in range(1, 21)]
    # The config.json an analysis directory carries: the engine that made it.
    mac_096 = {"substrate": "swift-mlx", "appVersion": "swift-app 0.9.6+0a1b2c3d"}
    mac_097 = {"substrate": "swift-mlx", "appVersion": "swift-app 0.9.7+0a1b2c3d"}
    old = ("an analysis from before SteerLab 0.9.7, when the Mac engine "
           "paired every response with the baseline response to the same "
           "item and seed, counted responses in n, and stamped no unit")
    # The Python engine's own analysis of a sampled run, through the real
    # entry point: pooled rows count items, and its strata stamp their unit.
    sampled = [dict(record, output=f"An answer to {record['promptID']}.")
               for record in sampled_pairing_records("manifestSeeds")]
    analyzed = [effect_units_row(row["condition"], str(row["n"]), row["unit"],
                                 row["stratifyBy"], row["stratum"],
                                 row["endpoint"])
                for row in sampled_pairing_effect_rows(sampled)]
    # The records a reader leaves out: an error, a record with neither an
    # output nor an instrument, and lines that are not records. item-3 reaches
    # the condition only through them, so it is not paired. The NaN is a value
    # Python's reader accepts, so the line is a response. (A choice readout is
    # not left out: it is how a deterministic choice study records an item.)
    filtered = effect_units_sampled(["baseline"], items[:3], 1) + [
        json.dumps({"condition": "formal", "promptID": "item-1", "seed": 0,
                    "output": "An answer.", "wordCount": 2}),
        '{"condition": "formal", "promptID": "item-2", "seed": 0, '
        '"output": "An answer.", "distinct2": NaN}',
        json.dumps({"condition": "formal", "promptID": "item-3", "seed": 0,
                    "error": "the model could not be loaded"}),
        json.dumps({"condition": "formal", "promptID": "item-3", "seed": 1}),
        "not a record",
        "[1, 2]",
        "   ",
    ]
    return [
        {"label": "one prompt, five seeds", "note": old,
         "generations": effect_units_sampled(["baseline", "formal"],
                                             items[:1], 5),
         "stampedUnit": None, "effectRows": [effect_units_row("formal", "5")]},
        {"label": "four items, two seeds", "note": old,
         "generations": effect_units_sampled(["baseline", "formal"], items, 2),
         "stampedUnit": None, "effectRows": [effect_units_row("formal", "8")]},
        {"label": "two items, four seeds", "note": old,
         "generations": effect_units_sampled(["baseline", "formal"],
                                             items[:2], 4),
         "stampedUnit": None, "effectRows": [effect_units_row("formal", "8")]},
        {"label": "a current item-level analysis of four items, two seeds",
         "note": "the same records, analyzed by the Mac engine 0.9.7 with "
                 "samples averaged within each item; its config.json says so",
         "generations": effect_units_sampled(["baseline", "formal"], items, 2),
         "config": mac_097,
         "stampedUnit": None, "effectRows": [effect_units_row("formal", "4")]},
        {"label": "the same item-level rows with no engine record",
         "note": "four pairs from four items with two samples each could be "
                 "four items or four responses (after exclusions or missing "
                 "values); nothing records which",
         "generations": effect_units_sampled(["baseline", "formal"], items, 2),
         "stampedUnit": None, "effectRows": [effect_units_row("formal", "4")]},
        {"label": "the reviewer's exclusion case, made by the Mac engine before 0.9.7",
         "note": "ten items, five samples; a declared exclusion kept one item, "
                 "so the Mac engine before 0.9.7 stored n = 5, all five "
                 "responses from that item",
         "generations": effect_units_sampled(["baseline", "formal"], many[:10], 5),
         "config": mac_096,
         "stampedUnit": None, "effectRows": [effect_units_row("formal", "5")]},
        {"label": "the reviewer's exclusion case, with no engine version recorded",
         "generations": effect_units_sampled(["baseline", "formal"], many[:10], 5),
         "config": {"substrate": "swift-mlx"},
         "stampedUnit": None, "effectRows": [effect_units_row("formal", "5")]},
        {"label": "a subgroup row within the run's items",
         "note": "five items of a twenty-item run with three samples each: 15 "
                 "responses; every engine stamps its subgroup rows, so the "
                 "engine named in config.json does not settle an unstamped one",
         "generations": effect_units_sampled(["baseline", "formal"], many[:20], 3),
         "config": mac_096, "stampedUnit": None,
         "effectRows": [effect_units_row("formal", "15", stratify_by="arm",
                                         stratum="x")]},
        {"label": "an unstamped row made by the Python engine",
         "generations": effect_units_sampled(["baseline", "formal"], items, 2),
         "config": {"substrate": "python-hf-transformers",
                    "appVersion": "steerlab-server 0.9.6+0a1b2c3d"},
         "stampedUnit": None, "effectRows": [effect_units_row("formal", "4")]},
        {"label": "an unstamped row made by the Mac engine before 0.9.7",
         "generations": effect_units_sampled(["baseline", "formal"], items, 2),
         "config": mac_096,
         "stampedUnit": None, "effectRows": [effect_units_row("formal", "8")]},
        {"label": "an ordinal readout row made by the Mac engine before 0.9.7",
         "note": "the Mac engine before 0.9.7 read ordinal outcomes from one "
                 "readout per item and condition, so it paired them by item",
         "generations": effect_units_sampled(["baseline", "formal"], items, 2)
         + [json.dumps({"condition": condition, "promptID": item,
                        "instrument": "ordinalScale", "ordinalPosition": 2.0})
            for condition in ("baseline", "formal") for item in items],
         "config": mac_096, "stampedUnit": None,
         "effectRows": [effect_units_row("formal", "4", endpoint="ordinalPosition")]},
        {"label": "a pre-release of 0.9.7",
         "note": "a pre-release of 0.9.7 could have been built either side of "
                 "the change, so its version settles nothing",
         "generations": effect_units_sampled(["baseline", "formal"], items, 2),
         "config": {"substrate": "swift-mlx",
                    "appVersion": "swift-app 0.9.7-beta+0a1b2c3d"},
         "stampedUnit": None, "effectRows": [effect_units_row("formal", "4")]},
        {"label": "a fractional count",
         "note": "the stored count is compared as stored: 4.5 pairs are more "
                 "than four items answered once, so the units do not "
                 "coincide and the row paired responses",
         "generations": effect_units_sampled(["baseline", "formal"], items, 1),
         "stampedUnit": None, "effectRows": [effect_units_row("formal", "4.5")]},
        {"label": "missing values in a run with one sample per item",
         "generations": effect_units_sampled(["baseline", "formal"], many[:6], 1),
         "stampedUnit": None, "effectRows": [effect_units_row("formal", "4")]},
        {"label": "the Python engine's analysis of a sampled run",
         "note": "rows written by the Python engine's analyze from these "
                 "records",
         "generations": [json.dumps(record) for record in sampled],
         "stampedUnit": None, "effectRows": analyzed},
        {"label": "too few items at item level",
         "generations": effect_units_sampled(["baseline", "formal"],
                                             items[:2], 1),
         "stampedUnit": None, "effectRows": [effect_units_row("formal", "2")]},
        {"label": "a count the file did not give",
         "generations": effect_units_sampled(["baseline", "formal"],
                                             items[:3], 1),
         "stampedUnit": None, "effectRows": [effect_units_row("formal", "")]},
        {"label": "a condition the records cannot place",
         "generations": effect_units_sampled(["baseline", "formal"],
                                             items[:3], 1),
         "stampedUnit": None,
         "effectRows": [effect_units_row("formal", "3"),
                        effect_units_row("casual", "3")]},
        {"label": "items that never meet the baseline",
         "generations": effect_units_sampled(["baseline"], items[:2], 1)
         + effect_units_sampled(["formal"], ["item-8", "item-9"], 1),
         "stampedUnit": None, "effectRows": [effect_units_row("formal", "2")]},
        {"label": "records a reader leaves out",
         "generations": filtered, "stampedUnit": None,
         "effectRows": [effect_units_row("formal", "3")]},
        {"label": "a study of instrument readouts alone",
         "note": "a deterministic choice study records readouts and no "
                 "generated responses; its items are the readouts' items",
         "generations": [json.dumps({"condition": condition, "promptIndex": index,
                                     "promptID": item, "instrument": "answerTokenLogprob",
                                     "selected": "B", "margin": 3.0})
                         for condition in ("baseline", "formal")
                         for index, item in enumerate(items)],
         "stampedUnit": None,
         "effectRows": [effect_units_row("formal", "4", endpoint="choiceLogOdds")]},
        {"label": "readouts and responses for the same items",
         "generations": effect_units_sampled(["baseline", "formal"], items[:2], 1)
         + [json.dumps({"condition": condition, "promptID": item, "instrument": "answerTokenLogprob",
                        "selected": "A"}) for condition in ("baseline", "formal") for item in items[:2]],
         "stampedUnit": None, "effectRows": [effect_units_row("formal", "2")]},
        {"label": "fields present but null",
         "note": "a key present with a null value counts as present, as the "
                 "Python reader tests it: an error of null still drops the "
                 "record; an output or an instrument of null still counts",
         "generations": effect_units_sampled(["baseline"], items[:3], 1) + [
             json.dumps({"condition": "formal", "promptID": "item-1", "output": None}),
             json.dumps({"condition": "formal", "promptID": "item-2", "instrument": None}),
             json.dumps({"condition": "formal", "promptID": "item-3", "output": "An answer.",
                         "error": None})],
         "stampedUnit": None, "effectRows": [effect_units_row("formal", "3")]},
        {"label": "a unit the analysis stamped",
         "generations": effect_units_sampled(["baseline", "formal"],
                                             items[:1], 4),
         "stampedUnit": "transcript",
         "effectRows": [effect_units_row("formal", "4")]},
        {"label": "a unit the row records",
         "generations": effect_units_sampled(["baseline", "formal"],
                                             items[:1], 3),
         "stampedUnit": None,
         "effectRows": [effect_units_row("formal", "3", "sample", "promptID",
                                         "item-1"),
                        effect_units_row("formal", "1", "item", "arm", "x")]},
    ]


def effect_units() -> None:
    """Which unit each stored effect row counts, settled from the run's
    records exactly as the Python reader settles it for the export and the
    results page."""
    from steerlab_server.client import results_export
    from steerlab_server.client.reports import study_results

    cases = []
    for case in effect_units_cases():
        case = {"config": None, **case}
        case["expected"] = effect_units_resolve(case)
        cases.append(case)
    _write(os.path.join(FIXTURES, "effect-units.json"), {
        "note": "the first that applies: a unit the row or analysis recorded; "
                "item when the records answer each item only once "
                "under the row's condition and the baseline (the units "
                "coincide); for a pooled row, the pairing of the engine the "
                "analysis's config.json names (Python, or Mac from 0.9.7: "
                "item; Mac before 0.9.7: response on a run with several "
                "responses per item, item for its ordinal readouts); response "
                "when the row counts more pairs than the items paired in the "
                "run; otherwise unknown. Fewer pairs than items settles "
                "nothing. The hand-written answers that prove the rule right "
                "are in Server/tests/test_effect_unit_interpretation.py; this "
                "file proves the three readers agree",
        "minimumPairs": study_results.MINIMUM_PAIRS,
        "macItemPairingVersion": ".".join(
            str(part) for part in results_export.MAC_ITEM_PAIRING_VERSION),
        "wording": {
            "responseCaveat": (
                "These are responses, not items: the analysis paired each "
                "response with the baseline response to the same item and "
                "seed, so its interval and test treat responses to the same "
                "item as independent and are not findings about items"),
            "unknownNote": results_export.UNKNOWN_UNIT_NOTE,
            "unitRecordsUnavailable": results_export.UNIT_RECORDS_UNAVAILABLE,
            "unitRecordsPartial": results_export.UNIT_RECORDS_PARTIAL,
            "responseUnitExplanation": results_export.RESPONSE_UNIT_EXPLANATION,
            "unitLines": {
                **results_export.UNSTAMPED_UNIT_LINES,
                # A recorded unit is defined, not only named: every analysis
                # since units were recorded falls here.
                "recorded_item": results_export.RECORDED_UNIT_LINES["item"],
                "recorded_transcript":
                    results_export.RECORDED_UNIT_LINES["transcript"],
            },
        },
        "cases": cases,
    })


def _prereg_manifest(name: str, **fields) -> dict:
    """A frozen manifest both engines decode, with nothing in it but what
    the preregistration's Conditions section reads."""
    manifest = {
        "name": name, "experimentDescription": "",
        "createdAt": "2026-10-19T00:00:00Z", "status": "frozen",
        "studyKind": "modelOutput", "modelID": "test/model",
        "modelRevision": "abc123", "frozenAt": "2026-10-19T00:00:00Z",
        "freezeHash": "f" * 64, "gitCommit": "c" * 40, "concepts": [],
        "conditions": [], "variantConditions": [], "seeds": [20260610],
        "temperature": 0, "multiAgentIncludeBaseline": True,
    }
    manifest.update(fields)
    return manifest


def _prereg_slot(concept: str, layer: int, alpha: float,
                 mode: str | None = None) -> dict:
    """A condition slot; ``mode`` is written only when it ablates, as both
    engines write it."""
    slot = {"concept": concept, "layer": layer, "alpha": alpha}
    if mode is not None:
        slot["mode"] = mode
    return slot


def _prereg_condition(name: str, slots: list, **fields) -> dict:
    return {"name": name, "bandWidth": 1, "alphaInNormUnits": True,
            "slots": [_prereg_slot(*slot) for slot in slots], **fields}


def _prereg_agent(name: str, injections: list, omit: tuple = (),
                  **fields) -> dict:
    """An attached agent as `experiment attach-agent` pins it: the artifact
    inline, its workspace path, and the digest of its bytes. ``omit`` drops
    keys an older artifact never wrote."""
    import hashlib

    artifact = {"schemaVersion": 1, "name": name, "baseModelID": "test/model",
                "baseRevision": "abc123", "adapters": [],
                "injections": injections, "bandWidth": 1,
                "alphaInNormUnits": True, "promptMode": "chatAssistant",
                "qwenThinkingEnabled": False, "temperature": 0,
                "createdAt": "2026-10-19T00:00:00Z", **fields}
    for key in omit:
        artifact.pop(key)
    return {"name": name,
            "artifactPath": f"experiments/prereg/pinned/variant-{name}.json",
            "artifactHash": hashlib.sha256(json.dumps(
                artifact, sort_keys=True).encode("utf-8")).hexdigest(),
            "artifact": artifact}


def _prereg_injection(concept: str, layer: int, alpha: float, **fields) -> dict:
    return {"concept": concept, "layer": layer, "alpha": alpha,
            "vectorArtifactID": f"runs/fixture-sweep/{concept}", **fields}


def _preregistration_arm_cases() -> list[tuple[str, dict]]:
    """One manifest per study shape whose arms the Conditions section names.
    Values avoid integral floats, which the two engines spell differently
    (``1.0`` against ``1``) on every line of the settings summary."""
    import hashlib

    fear_mid = _prereg_condition("fear-mid", [("fear", 14, 0.8)])
    policy_text = '{"schemaVersion":1}'
    persona = "You answer as a careful archivist."
    latents = [
        {"name": "clamp-42", "release": "gemma-scope-2b-pt-res",
         "saeID": "layer_12/width_16k/average_l0_82", "feature": 42,
         "layer": 12, "mode": "clamp", "beta": 0.5},
        {"name": "add-7", "release": "gemma-scope-2b-pt-res",
         "saeID": "layer_6/width_16k/average_l0_70", "feature": 7,
         "mode": "add", "beta": 2.5},
    ]
    return [
        # A study that measures the baseline agent alone (public issue #4):
        # one arm, and the summary says so.
        ("baseline-only-study", _prereg_manifest(
            "baseline-only-study", studyType="agentComparison")),
        # The field report: arms attached as agents, the baseline implicit.
        ("compare-agents", _prereg_manifest(
            "compare-agents", studyType="agentComparison",
            variantConditions=[
                _prereg_agent("french-l28-a15",
                              [_prereg_injection("french", 28, 0.15)]),
                _prereg_agent("hungry-l17-a10",
                              [_prereg_injection("hungry", 17, 0.1)]),
            ])),
        # Injection conditions a compare-agents study carries never run.
        ("compare-agents-carrying-conditions", _prereg_manifest(
            "compare-agents-carrying-conditions", studyType="agentComparison",
            conditions=[_prereg_condition("baseline", []), fear_mid],
            variantConditions=[
                _prereg_agent("french-l28-a15",
                              [_prereg_injection("french", 28, 0.15)]),
            ])),
        # Every way an agent intervenes, and an agent not yet promoted.
        ("agent-interventions", _prereg_manifest(
            "agent-interventions", studyType="agentComparison",
            variantConditions=[
                _prereg_agent(
                    "calm-ablate",
                    [_prereg_injection("calm", 10, 1, mode="ablate",
                                       layers=[10, 11],
                                       centering="neutralMean"),
                     _prereg_injection("fear", 14, 0.25, mode="ablate")],
                    adapters=[{"name": "sympathy-lora",
                               "artifactPath": "runs/lora/sympathy-lora",
                               "adapterDirectory": "runs/lora/sympathy-lora",
                               "adapterHash": "a" * 64,
                               "configHash": "b" * 64}]),
                _prereg_agent(
                    "archivist", [], baseRevision=None, systemPrompt=persona,
                    systemPromptHash=hashlib.sha256(
                        persona.encode("utf-8")).hexdigest(),
                    interventionPolicies=[{
                        "json": policy_text,
                        "sha256": hashlib.sha256(
                            policy_text.encode("utf-8")).hexdigest()}]),
                _prereg_agent("unsteered-copy", []),
                {"name": "fear-promoted", "fromPromotion": {"concept": "fear"}},
            ])),
        # An agent's band widens each steering injection by half the width
        # either side, as a condition's does; an ablating injection covers the
        # layers it names and takes no band. Its α units are stated once, when
        # it steers, and an artifact without the key reads as raw α.
        ("agent-band-and-units", _prereg_manifest(
            "agent-band-and-units", studyType="agentComparison",
            variantConditions=[
                _prereg_agent("fear-band-3",
                              [_prereg_injection("fear", 14, 0.8)],
                              bandWidth=3),
                _prereg_agent("fear-band-2",
                              [_prereg_injection("fear", 14, 0.8)],
                              bandWidth=2),
                _prereg_agent("fear-calm-band-5",
                              [_prereg_injection("fear", 14, 0.8),
                               _prereg_injection("calm", 10, 0.25)],
                              bandWidth=5),
                _prereg_agent("fear-band-3-calm-ablated",
                              [_prereg_injection("fear", 14, 0.8),
                               _prereg_injection("calm", 10, 0.5,
                                                 mode="ablate",
                                                 layers=[9, 10, 11])],
                              bandWidth=3),
                _prereg_agent("fear-band-0",
                              [_prereg_injection("fear", 14, 0.8)],
                              bandWidth=0),
                _prereg_agent("fear-raw", [_prereg_injection("fear", 14, 2.5)],
                              alphaInNormUnits=False),
                _prereg_agent("fear-raw-band-3",
                              [_prereg_injection("fear", 14, 2.5)],
                              bandWidth=3, alphaInNormUnits=False),
                _prereg_agent("fear-legacy",
                              [_prereg_injection("fear", 14, 2.5)],
                              omit=("bandWidth", "alphaInNormUnits")),
                _prereg_agent("calm-ablated-band-3",
                              [_prereg_injection("calm", 10, 1,
                                                 mode="ablate")],
                              bandWidth=3),
            ])),
        # A declared ablation layer list is the set of layers the run
        # ablates: listed ascending and once, whatever order and repeats it
        # was written with, and never as a span that fills the gaps.
        ("agent-ablation-layer-subset", _prereg_manifest(
            "agent-ablation-layer-subset", studyType="agentComparison",
            variantConditions=[
                _prereg_agent(
                    "fear-ablate-subset",
                    [_prereg_injection("fear", 14, 0.5, mode="ablate",
                                       layers=[10, 3, 7, 3])]),
            ])),
        # A concept study: its declared arms, the baseline prepended.
        ("concept-study-implicit-baseline", _prereg_manifest(
            "concept-study-implicit-baseline",
            conditions=[fear_mid, _prereg_condition(
                "fear-mid-random", [("fear", 14, 0.8)],
                controlType="randomMatchedNorm")])),
        # A declared baseline is listed where it was declared, once.
        ("concept-study-declared-baseline", _prereg_manifest(
            "concept-study-declared-baseline",
            conditions=[_prereg_condition("baseline", []), fear_mid])),
        # An ablating slot removes its direction at every layer, so λ=1
        # ablation no longer reads like α=1 steering at one layer.
        ("concept-study-ablation", _prereg_manifest(
            "concept-study-ablation",
            conditions=[
                fear_mid,
                _prereg_condition("fear-steer-1", [("fear", 14, 1)]),
                _prereg_condition("fear-ablate", [("fear", 14, 1, "ablate")]),
                _prereg_condition(
                    "fear-ablate-random", [("fear", 14, 1, "ablate")],
                    controlType="randomDirectionAblation"),
            ])),
        # A band wider than one layer widens each steering slot by half the
        # width either side; an ablating slot already covers every layer, and
        # a width under 2 steers the one declared layer.
        ("concept-study-band-width", _prereg_manifest(
            "concept-study-band-width",
            conditions=[
                _prereg_condition("fear-band-3", [("fear", 14, 0.8)],
                                  bandWidth=3),
                _prereg_condition("fear-band-2", [("fear", 14, 0.8)],
                                  bandWidth=2),
                _prereg_condition("fear-calm-band-5",
                                  [("fear", 14, 0.8), ("calm", 10, 0.25)],
                                  bandWidth=5),
                _prereg_condition("fear-band-3-calm-ablated",
                                  [("fear", 14, 0.8),
                                   ("calm", 10, 0.5, "ablate")],
                                  bandWidth=3),
                _prereg_condition("fear-band-0", [("fear", 14, 0.8)],
                                  bandWidth=0),
            ])),
        # A condition states its α units once, when it steers, as an agent
        # line does: the same α is a different dose as a fraction of the
        # residual norm and as a raw coefficient. A random matched-norm
        # control steers, so it states them; a baseline and an ablation-only
        # arm state none (λ is never scaled), and in a mixed arm the units
        # are α's alone.
        ("concept-study-alpha-units", _prereg_manifest(
            "concept-study-alpha-units",
            conditions=[
                _prereg_condition("baseline", []),
                _prereg_condition("fear-norm", [("fear", 14, 0.8)]),
                _prereg_condition("fear-raw", [("fear", 14, 2.5)],
                                  alphaInNormUnits=False),
                _prereg_condition("fear-norm-random", [("fear", 14, 0.8)],
                                  controlType="randomMatchedNorm"),
                _prereg_condition("fear-raw-random", [("fear", 14, 2.5)],
                                  alphaInNormUnits=False,
                                  controlType="randomMatchedNorm"),
                _prereg_condition("fear-raw-band-3", [("fear", 14, 2.5)],
                                  bandWidth=3, alphaInNormUnits=False),
                _prereg_condition("fear-norm-calm-ablated",
                                  [("fear", 14, 0.8),
                                   ("calm", 10, 0.5, "ablate")]),
                _prereg_condition("fear-raw-calm-ablated",
                                  [("fear", 14, 2.5),
                                   ("calm", 10, 0.5, "ablate")],
                                  alphaInNormUnits=False),
                _prereg_condition("calm-ablated-norm",
                                  [("calm", 10, 0.5, "ablate")]),
                _prereg_condition("calm-ablated-raw",
                                  [("calm", 10, 0.5, "ablate")],
                                  alphaInNormUnits=False),
                _prereg_condition("calm-ablated-random",
                                  [("calm", 10, 0.5, "ablate")],
                                  controlType="randomDirectionAblation"),
            ])),
        # SAE latent arms run on the server after the ordinary arms.
        ("sae-latent-arms", _prereg_manifest(
            "sae-latent-arms", conditions=[fear_mid],
            saeLatentConditions=latents)),
        # A panel runs its scenario; carried arms of other kinds never run.
        ("multi-agent-panel", _prereg_manifest(
            "multi-agent-panel", studyKind="multiAgent",
            studyType="multiAgent",
            multiAgentScenarioPath="prompts/scenarios/panel.json",
            multiAgentScenarioHash="e" * 64, conditions=[fear_mid],
            variantConditions=[
                _prereg_agent("french-l28-a15",
                              [_prereg_injection("french", 28, 0.15)]),
            ])),
        ("multi-agent-panel-without-baseline", _prereg_manifest(
            "multi-agent-panel-without-baseline", studyKind="multiAgent",
            studyType="multiAgent", multiAgentIncludeBaseline=False,
            multiAgentScenarioPath="prompts/scenarios/panel.json",
            multiAgentScenarioHash="e" * 64)),
    ]


def preregistration_conditions_section(text: str) -> str:
    """The body of a preregistration's Conditions section: everything after
    its heading, up to the next section's heading."""
    start = text.index("## Conditions\n\n") + len("## Conditions\n\n")
    return text[start:text.index("\n\n## ", start)]


def preregistration_arms() -> None:
    """The preregistration's Conditions section for each study shape, as this
    engine writes it at freeze. The Swift suite renders the same manifests
    and must produce the same section byte for byte
    (PreregistrationArmsTests.swift)."""
    from steerlab_server.experiment import experiment_store as es

    cases = []
    with tempfile.TemporaryDirectory() as root:
        for label, manifest in _preregistration_arm_cases():
            directory = os.path.join(root, "experiments", manifest["name"])
            os.makedirs(directory)
            es._write_preregistration(json.loads(json.dumps(manifest)), root)
            with open(os.path.join(directory, es.PREREG_FILENAME),
                      encoding="utf-8") as handle:
                section = preregistration_conditions_section(handle.read())
            cases.append({"label": label, "manifest": manifest,
                          "conditionsSection": section})
    _write(os.path.join(FIXTURES, "preregistration-arms.json"), cases)


#: The files the baseline-only cases pin, by workspace path: the task items a
#: study of the baseline alone measures, a paired judge rubric (no
#: frontmatter), and one that codes each response.
BASELINE_ONLY_FILES = {
    "prompts/tasks/items.jsonl": ('{"id": "p0", "prompt": "Decide the case."}\n'
                                  '{"id": "p1", "prompt": "Explain the ruling."}\n'),
    "prompts/rubrics/paired.md": "Which response answers the question better?\n",
    "prompts/rubrics/coded.md": ("---\nmode: perResponseCoding\n"
                                 "field: statesAReason boolean\n---\n"
                                 "Does the response state a reason?\n"),
}


def _baseline_only_cases() -> list[tuple[str, dict, bool]]:
    """One draft per study shape the baseline-only rule tells apart, with
    whether it is a baseline-only study. Drafts, so ``verify`` reads the
    study's shape; every one pins the task items, all but one case the
    items alone, and the only other files any of them pins are the rubrics
    in :data:`BASELINE_ONLY_FILES`, which a reader writes into its workspace
    before verifying."""
    import hashlib

    def pin(relative: str) -> str:
        return hashlib.sha256(
            BASELINE_ONLY_FILES[relative].encode("utf-8")).hexdigest()

    def draft(name: str, **fields) -> dict:
        manifest = _prereg_manifest(
            name, status="draft", taskPromptsFile="prompts/tasks/items.jsonl",
            taskPromptsHash=pin("prompts/tasks/items.jsonl"), **fields)
        for key in ("frozenAt", "freezeHash", "gitCommit"):
            manifest.pop(key)
        return manifest

    def judged(rubric: str) -> dict:
        return {"judges": [{"name": "coder", "kind": "claude"}],
                "judgeRubricFile": rubric, "judgeRubricHash": pin(rubric)}

    unpinned = draft("declared-without-task-prompts", studyType="agentComparison")
    for key in ("taskPromptsFile", "taskPromptsHash"):
        unpinned.pop(key)
    fear = {"name": "fear", "stimulusSetHash": "a" * 64, "validationHash": None,
            "options": {"method": "meanDifference",
                        "readingPosition": {"lastToken": {}}}}
    return [
        # The sanctioned spelling: a declared agentComparison, nothing else.
        ("declared-nothing-attached", draft(
            "declared-nothing-attached", studyType="agentComparison"), True),
        # Its task prompts are the only input it measures, so verify refuses
        # the shape without them.
        ("declared-without-task-prompts", unpinned, True),
        # The canonical baseline is not an injection condition.
        ("declared-with-canonical-baseline", draft(
            "declared-with-canonical-baseline", studyType="agentComparison",
            conditions=[_prereg_condition("baseline", [])]), True),
        # Carried concepts are inert in an agent comparison: still the
        # baseline alone.
        ("declared-carrying-concepts", draft(
            "declared-carrying-concepts", studyType="agentComparison",
            concepts=[fear]), True),
        # Undeclared and declared concept studies with nothing attached stay
        # the empty study: there the emptiness is the mistake.
        ("undeclared-nothing-attached", draft("undeclared-nothing-attached"),
         False),
        ("declared-concept-study-nothing-attached", draft(
            "declared-concept-study-nothing-attached",
            studyType="conceptStudy"), False),
        # A declared agentComparison carrying injection conditions and no
        # agent is the 2026-08-11 silent-baseline shape, refused elsewhere.
        ("declared-carrying-injection-conditions", draft(
            "declared-carrying-injection-conditions",
            studyType="agentComparison", concepts=[fear],
            conditions=[_prereg_condition("fear-mid", [("fear", 14, 0.8)])]),
         False),
        # Any arm makes it a comparison, and is attached: an SAE latent arm
        # too, which the server executes.
        ("declared-with-an-agent", draft(
            "declared-with-an-agent", studyType="agentComparison",
            variantConditions=[_prereg_agent(
                "french-l28-a15", [_prereg_injection("french", 28, 0.15)])]),
         False),
        ("declared-with-an-sae-latent-arm", draft(
            "declared-with-an-sae-latent-arm", studyType="agentComparison",
            saeLatentConditions=[{
                "name": "clamp-42", "interventionType": "saeLatent",
                "serverOnly": True, "release": "gemma-scope-2b-pt-res",
                "saeID": "layer_12/width_16k/average_l0_82", "feature": 42,
                "layer": 12, "mode": "clamp", "beta": 0.5}]), False),
        # A panel is never a model-output study; with no scenario it is the
        # multi-agent empty study.
        ("multi-agent-panel", draft(
            "multi-agent-panel", studyKind="multiAgent",
            studyType="multiAgent"), False),
        # Judged: a paired rubric has nothing to pair with one arm, and verify
        # refuses it; a rubric that codes each response is the route. The
        # same paired rubric on a study with an agent is the ordinary design.
        ("declared-with-a-paired-rubric", draft(
            "declared-with-a-paired-rubric", studyType="agentComparison",
            **judged("prompts/rubrics/paired.md")), True),
        ("declared-with-a-coding-rubric", draft(
            "declared-with-a-coding-rubric", studyType="agentComparison",
            **judged("prompts/rubrics/coded.md")), True),
        ("an-agent-with-a-paired-rubric", draft(
            "an-agent-with-a-paired-rubric", studyType="agentComparison",
            variantConditions=[_prereg_agent(
                "french-l28-a15", [_prereg_injection("french", 28, 0.15)])],
            **judged("prompts/rubrics/paired.md")), False),
    ]


def preregistration_section(text: str, heading: str) -> str:
    """The body of one section of a preregistration: everything after its
    heading, up to the next section's heading or the generated marker."""
    start = text.index(f"## {heading}\n\n") + len(f"## {heading}\n\n")
    return text[start:text.index("\n\n", start)]


#: How every sentence ``verify`` says about a study of the baseline alone
#: opens; the fixture records each case's sentences that open so.
BASELINE_ONLY_SENTENCE_OPENING = "this study measures the baseline agent alone"


def baseline_only_study() -> None:
    """A study that measures the baseline agent alone (public issue #4), as
    this engine reads it: for each shape, whether it is one, the empty-study
    sentence verify reports (model-output or multi-agent, or none), verify's
    sentences about a study of the baseline alone (task prompts not pinned, a
    paired rubric), and which arms a run executes; the advisory and summary
    sentences, and the sentence every results reader shows in place of
    effects; and the settings summary's Statistics section for a
    baseline-only study and for a comparison. The Swift suite reads the same
    manifests and must give the same answers (BaselineOnlyStudyTests.swift),
    and so must the results explorer (test/baselineOnly.test.ts)."""
    from steerlab_server.client import results_export
    from steerlab_server.experiment import experiment_store as es
    from steerlab_server.experiment import manifest as m
    from steerlab_server.experiment import verification_refusal as refusal

    cases = []
    with tempfile.TemporaryDirectory() as root:
        for relative, text in BASELINE_ONLY_FILES.items():
            os.makedirs(os.path.dirname(os.path.join(root, relative)),
                        exist_ok=True)
            with open(os.path.join(root, relative), "w",
                      encoding="utf-8") as handle:
                handle.write(text)
        for label, manifest, expected in _baseline_only_cases():
            parsed = m.Manifest.from_dict(json.loads(json.dumps(manifest)))
            assert m.baseline_only_study(manifest) is expected, label
            violations = parsed.verify(root)
            # The panel's arms and SAE latent arms are each engine's own
            # vocabulary (the Mac engine carries latent arms and does not run
            # them), so only the model-output matrix is compared.
            executed = (None if manifest["studyKind"] != "modelOutput"
                        or manifest.get("saeLatentConditions")
                        else m.effective_condition_names(parsed))
            cases.append({
                "label": label, "manifest": manifest, "baselineOnly": expected,
                "emptyStudySentence": refusal.empty_violation(violations),
                "baselineOnlySentences": [
                    v for v in violations
                    if v.startswith(BASELINE_ONLY_SENTENCE_OPENING)],
                "executedConditions": executed})
        statistics = {}
        for key, label in (("baselineOnly", "declared-nothing-attached"),
                           ("comparison", "declared-with-an-agent")):
            manifest = next(case["manifest"] for case in cases
                            if case["label"] == label)
            frozen = _prereg_manifest(manifest["name"],
                                      **{k: v for k, v in manifest.items()
                                         if k not in ("status", "name")})
            directory = os.path.join(root, "experiments", frozen["name"])
            os.makedirs(directory, exist_ok=True)
            es._write_preregistration(json.loads(json.dumps(frozen)), root)
            with open(os.path.join(directory, es.PREREG_FILENAME),
                      encoding="utf-8") as handle:
                statistics[key] = {
                    "manifest": frozen,
                    "statisticsSection": preregistration_section(
                        handle.read(), "Statistics")}
    _write(os.path.join(FIXTURES, "baseline-only-study.json"), {
        "about": ("A study that measures the baseline agent alone: a declared "
                  "agentComparison with no agent, injection, or SAE latent "
                  "arm; concepts it carries are inert. Produced by the Python "
                  "engine (scripts/regenerate-cross-engine-fixtures.py, "
                  "baseline_only_study) and read by the Swift suite and the "
                  "results explorer. emptyStudySentence is the empty-study "
                  "sentence verify reports, or null. baselineOnlySentences "
                  "are verify's sentences that open with "
                  f"'{BASELINE_ONLY_SENTENCE_OPENING}'. executedConditions is "
                  "null where the engines' arm vocabularies differ by design. "
                  "A reader writes each of files into its workspace, at its "
                  "path, before verifying the cases."),
        "advisory": m.BASELINE_ONLY_STUDY_ADVISORY,
        "summary": m.BASELINE_ONLY_SUMMARY,
        "effectsSentence": results_export.BASELINE_ONLY_EFFECTS,
        "files": BASELINE_ONLY_FILES,
        "cases": cases,
        "preregistrationStatistics": statistics,
    })


#: Texts the reasoning splitter has to tell apart (issue #15). Each is
#: ``(label, text)``; the expectations are whatever the Python splitter makes
#: of them, and the Swift twin must make the same.
REASONING_SPLIT_TEXTS = [
    ("leading-block", "<think>weigh it</think>\n\nThe answer."),
    ("leading-block-whitespace-first", " \n\t<think>weigh it</think>The answer."),
    ("leading-block-with-attributes", '<THINK id="1">weigh it</ThInK>answer'),
    ("prompt-opened-block", "weigh it\nFinal answer: affirm?\n</think>\n\nFinal answer: reverse."),
    ("prompt-opened-uppercase-close", "weigh it</THINK>answer"),
    ("unclosed-leading-block", "<think>still weighing Final answer: affirm"),
    ("no-tags", "Final answer: reverse."),
    ("empty", ""),
    ("aside-after-answer", "answer <think>aside</think> more"),
    ("leading-block-then-aside", "<think>a</think>answer <think>aside</think>"),
    ("close-after-a-later-open", "x <think>y</think> z"),
    ("thinking-is-not-a-tag", "<thinking>x</think>y"),
    ("open-tag-without-a-close-bracket", "<think never closes"),
    ("bare-open-name-at-end", "answer <think"),
    ("two-closes", "a</think>b</think>c"),
    ("empty-block", "<think>\n\n</think>\n\nanswer"),
    ("non-ascii", "Überlegung — İ</think>\n\nAntwort: ja"),
    ("close-with-attributes-is-not-a-close", "a</think x>b"),
    # U+001C is whitespace to Python's str.isspace but not to the Unicode
    # White_Space property both engines use.
    ("information-separator-is-not-whitespace", "\x1c<think>a</think>b"),
    ("no-break-space-is-whitespace", "\u00a0<think>a</think>b"),
]

#: ``(label, text, thinking, finishReason)`` cases for the panel's own reading
#: of a turn (``multi_agent.turn_text``), each read under all three values of
#: the template's ``thinkOpenInPrompt`` (True, False, and None for a record
#: that has not probed it).
TURN_TEXT_CASES = [
    ("not-thinking-is-never-split", "<think>a</think>b", False, "stop"),
    ("thinking-closed", "a\n</think>\n\n  b", True, "stop"),
    ("thinking-closed-answer-cut", "a</think>b", True, "length"),
    ("thinking-leading-block", "<think>a</think>\n\nb", True, "stop"),
    ("thinking-unclosed-tag", "<think>a", True, "stop"),
    ("thinking-no-block-cut-by-budget", "a", True, "lengthInReasoning"),
    ("thinking-no-block-cut-by-limit", "a", True, "length"),
    ("thinking-no-block-finished", "a", True, "stop"),
    # The three leaks of review round 2.
    ("stopped-mid-reasoning", "weighing it, Final answer: affirm", True, "stop"),
    ("open-tag-mentioned-in-reasoning",
     "Should I write a <think> tag? No.\n</think>\n\nFinal answer: reverse.",
     True, "stop"),
    ("tag-after-some-text", "Sure. <think>secret plan</think>Final answer: reverse.",
     True, "stop"),
    ("second-close-in-answer", "a</think>b</think>c", True, "stop"),
    ("open-tag-in-answer", "a</think>b <think>c", True, "stop"),
]


#: ``(label, rendered-prompt tail)`` cases for
#: ``reasoning_split.opens_reasoning``.
OPENS_REASONING_TAILS = [
    ("opens-in-prompt", "<|im_start|>assistant\n<think>\n"),
    ("thinking-off-closes-it", "<|im_start|>assistant\n<think>\n\n</think>\n\n"),
    ("model-opens-it", "<|im_start|>assistant\n"),
    ("attributed-open-tag", "assistant\n<THINK mode='x'>\n"),
    ("thinking-is-not-a-tag", "assistant\n<thinking>\n"),
    ("open-tag-in-user-text", "user: <think> here<|im_start|>assistant\n"),
    ("closed-then-reopened", "<think>a</think> b <think>\n"),
    ("empty", ""),
]


def reasoning_split_fixture() -> None:
    from steerlab_server.experiment import multi_agent, reasoning_split

    split_cases = []
    for label, text in REASONING_SPLIT_TEXTS:
        found = reasoning_split.split(text)
        split_cases.append({"label": label, "text": text,
                            "reasoning": found.reasoning,
                            "answer": found.answer, "state": found.state})
    turn_cases = []
    for label, text, thinking, finish in TURN_TEXT_CASES:
        for opens in (True, False, None):
            said = multi_agent.turn_text(text, thinking=thinking, finish=finish,
                                         opens_in_prompt=opens)
            turn_cases.append({"label": label, "text": text,
                               "thinking": thinking, "finishReason": finish,
                               "opensInPrompt": opens, "answer": said.answer,
                               "reasoning": said.reasoning,
                               "status": said.status,
                               "withheldText": said.withheld_text})
    own = []
    for label, reasoning, answer in [
            ("plain", "weigh it\n", "Final answer: reverse."),
            ("reasoning-padded", "\n\n  weigh it  \n", "answer"),
            ("reasoning-padded-unicode-space", "\u2003weigh it\u3000", "answer")]:
        own.append({"label": label, "reasoning": reasoning, "answer": answer,
                    "text": multi_agent.own_reasoning_text(reasoning, answer)})
    _write(os.path.join(FIXTURES, "reasoning-split.json"), {
        "about": ("The reasoning splitter both engines share (issue #15): "
                  "split is reasoning_split.split (Swift ReasoningSplit.split), "
                  "turnText is multi_agent.turn_text (Swift "
                  "MultiAgentRunner.turnText), and ownReasoning is "
                  "multi_agent.own_reasoning_text (Swift "
                  "MultiAgentRunner.ownReasoningText). Produced by the Python "
                  "engine (scripts/regenerate-cross-engine-fixtures.py, "
                  "reasoning_split_fixture) and read by the Swift suite."),
        "split": split_cases, "turnText": turn_cases, "ownReasoning": own,
        # The tail of a rendered prompt, and whether it ends inside an open
        # reasoning block (reasoning_split.opens_reasoning).
        "opensReasoning": [
            {"label": label, "promptTail": tail,
             "opens": reasoning_split.opens_reasoning(tail)}
            for label, tail in OPENS_REASONING_TAILS],
    })


def main() -> int:
    os.makedirs(FIXTURES, exist_ok=True)
    reasoning_split_fixture()
    effect_units()
    marker_scoring()
    panel_transcript_analysis_fixture()
    sampled_effect_pairing()
    study_sampling_seeds()
    effect_outcomes()
    promotion_keys()
    paired_difference_pca()
    concept_stats_splits()
    extraction_rendering_and_positions()
    model_capabilities()
    preregistration_arms()
    baseline_only_study()
    system_prompt_composition()
    server_minted_agent()
    server_minted_adapter_agent()
    scenario_diagnostics()
    validation_layers()
    ablation_layers()
    jlens_attach()
    choice_margins()
    agent_reasoning_effort()
    agent_origin_summaries()
    auto_prompt_ids()
    row_hashes()
    evidence_bundle()
    chat_concept_import()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
