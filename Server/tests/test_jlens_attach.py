"""A J-lens token direction attached to a study as a pinned artifact.

Lens directions are the third family with no stimuli of their own, beside
OptVec vectors and imported Gemma Scope features: attached as their bytes,
with no source concept and no held-out validation set, their ``jlens:``
identity travelling as the stimulus hash, and a freeze advisory in place of a
validation gate. Hermetic: a stub lens and a synthetic snapshot (as in
test_jlens_derive.py), a stored residual-norm table so derivation stamps the
norms, and a scripted generator for the sweep and the run.
"""
import hashlib
import json
import os
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

import steerlab_server.experiment.generate as _owner_generate
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment.manifest import Manifest
from steerlab_server.jlens import derive, provenance
from steerlab_server.steering import norm_table, residual_norm_convention, vector_store
from steerlab_server.steering.vector_math import ExtractionMethod

REV = "0123456789abcdef0123456789abcdef01234567"
GEMMA = "google/gemma-3-4b-it"
STUDY = "lens-study"
CONCEPT = "unlike"
NORMS = [5.0, 6.0, 7.0, 8.0]
FIXTURE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "Tests", "Fixtures", "cross-engine",
    "jlens-attach.json")


@pytest.fixture()
def lens_env(tmp_path, monkeypatch):
    from tests.test_jlens_derive import _fake_model_snapshot, _stub_lens
    hub, _embed, _norm = _fake_model_snapshot(tmp_path, revision=REV)
    monkeypatch.setenv("HF_HUB_CACHE", hub)
    monkeypatch.delenv("STEERLAB_LENS_LIBRARY_ROOT", raising=False)
    monkeypatch.delenv("STEERLAB_RUN_ROOT", raising=False)
    root = str(tmp_path / "ws")
    monkeypatch.setenv("STEERLAB_ROOT", root)
    corpus = os.path.join(root, "prompts", "neutral", "corpus.jsonl")
    os.makedirs(os.path.dirname(corpus))
    with open(corpus, "w", encoding="utf-8") as handle:
        handle.write("".join(json.dumps({"text": t}) + "\n" for t in "abcd"))
    lens = _stub_lens(tmp_path, root)
    corpus_hash = hashlib.sha256(open(corpus, "rb").read()).hexdigest()
    ident = norm_table.identity(model_id=GEMMA, revision=REV, corpus_sha256=corpus_hash,
                                reading_position="last token",
                                substrate=vector_store.SUBSTRATE)
    norm_table.store(ident, NORMS, measured_on={"dtype": "bfloat16"},
                     provenance={"runDirectory": "runs/the-measurement"},
                     corpus_text_count=4,
                     directory=os.path.join(root, "runs", "norm-tables"))
    return {"root": root, "lens": lens, "corpus": corpus, "tmp": tmp_path}


def _derive(env, *, corpus=True, token=7, name=CONCEPT):
    out = derive.derive_direction(env["lens"].lensID, token, model_id=GEMMA,
                                  revision=REV, root=env["root"], name=name,
                                  neutral_corpus_path=env["corpus"] if corpus else None)
    return os.path.relpath(os.path.join(out["runDirectory"], out["name"]),
                           env["root"]).replace(os.sep, "/"), out


def _sidecar(root, reference):
    with open(os.path.join(root, reference + ".json"), encoding="utf-8") as handle:
        return json.load(handle)


def _rewrite(root, reference, change):
    sidecar = _sidecar(root, reference)
    change(sidecar)
    with open(os.path.join(root, reference + ".json"), "w", encoding="utf-8") as handle:
        json.dump(sidecar, handle, indent=2, sort_keys=True)


def _study(root):
    es.create(STUDY, model_id=GEMMA, revision=REV, root=root)


# --- the method --------------------------------------------------------------

def test_the_method_is_known_and_has_no_source_concept():
    method = ExtractionMethod(derive.RECIPE_METHOD)
    assert method is ExtractionMethod.JLENS_TOKEN_DIRECTION
    assert method.is_jlens_token_direction
    assert not method.has_source_concept
    assert not method.is_paired and not method.uses_story_corpus
    kind, evidence, referent = method.source_concept_absence
    assert kind == "a J-lens token direction"
    assert "lens" in evidence and "jlens:" in referent


def test_the_method_is_not_a_recipe(lens_env):
    _study(lens_env["root"])
    with pytest.raises(es.ExperimentStoreError,
                       match="'jlensTokenDirection' is not a recipe a study can re-derive"):
        es.attach(STUDY, [CONCEPT], method="jlensTokenDirection", root=lens_env["root"])


# --- attach ------------------------------------------------------------------

def test_a_derive_stamped_direction_attaches_with_its_lens_provenance(lens_env):
    root = lens_env["root"]
    reference, out = _derive(lens_env)
    _study(root)
    d = es.attach_artifact(STUDY, CONCEPT, reference, root=root)
    entry = next(c for c in d["concepts"] if c["name"] == CONCEPT)
    sidecar = _sidecar(root, reference)
    assert entry["stimulusSetHash"] == "jlens:" + out["derivationIdentityHash"]
    assert entry["validationHash"] is None
    pin = entry["vectorArtifact"]
    assert pin["sourceMethod"] == "jlensTokenDirection"
    assert pin["sourceConcept"] == CONCEPT
    assert pin["residualNormSource"] == "neutral-corpus"
    assert pin["normCorpusHash"] == sidecar["neutralCorpusHash"]
    assert pin["normTable"] == sidecar["normTable"]
    assert pin["normTable"]["table"]["store"] == "runRoot"
    assert pin["jlensSource"] == {
        "derivationIdentityHash": out["derivationIdentityHash"],
        "lensID": lens_env["lens"].lensID,
        "lensSourceSHA256": sidecar["sourceLensSHA256"],
        "tokenID": 7, "tokenPiece": None, "modelRevision": REV,
        "directionConvention": sidecar["directionConvention"],
        "readoutConvention": sidecar["readoutConvention"]}
    assert pin["sha256TensorHash"] == hashlib.sha256(
        open(os.path.join(root, reference + ".safetensors"), "rb").read()).hexdigest()
    assert Manifest.load(STUDY, root).verify(root) == []


def test_a_direction_without_norms_is_refused_with_the_shared_repair(lens_env):
    root = lens_env["root"]
    reference, _out = _derive(lens_env, corpus=False)
    _study(root)
    with pytest.raises(es.ExperimentStoreError) as refused:
        es.attach_artifact(STUDY, CONCEPT, reference, root=root)
    assert "records no residualNormSource" in str(refused.value)
    assert str(refused.value).endswith(residual_norm_convention.MEASURE_NORMS_REPAIR)
    assert refused.value.repair_action == residual_norm_convention.MEASURE_NORMS_REPAIR


@pytest.mark.parametrize("damage, expected", [
    (lambda s: s.pop("sourceLensID"), "carries no J-lens provenance (lensID missing)"),
    (lambda s: s.update(tokenID=9), "provenance does not match its identity"),
    (lambda s: s.update(stimulusSetHash="jlens:" + "0" * 64),
     "provenance does not match its identity"),
])
def test_a_damaged_provenance_block_is_refused(lens_env, damage, expected):
    root = lens_env["root"]
    reference, _out = _derive(lens_env)
    _rewrite(root, reference, damage)
    _study(root)
    with pytest.raises(es.ExperimentStoreError) as refused:
        es.attach_artifact(STUDY, CONCEPT, reference, root=root)
    assert expected in str(refused.value)
    assert refused.value.repair_action == provenance.REPAIR


def test_a_source_concept_is_refused(lens_env):
    root = lens_env["root"]
    reference, _out = _derive(lens_env)
    _study(root)
    with pytest.raises(es.ExperimentStoreError,
                       match="is a J-lens token direction, which has no source concept"):
        es.attach_artifact(STUDY, CONCEPT, reference, source_concept="other", root=root)


# --- freeze advisory ---------------------------------------------------------

def test_the_freeze_advisory_says_what_validate_cannot_check_and_the_qualification(
        lens_env):
    from steerlab_server.jlens import qualification
    from steerlab_server.jlens.schemas import Qualification
    root = lens_env["root"]
    reference, _out = _derive(lens_env)
    _study(root)
    d = es.attach_artifact(STUDY, CONCEPT, reference, root=root)
    lens_id = lens_env["lens"].lensID
    head = (f"concept '{CONCEPT}' pins a J-lens token direction (lens '{lens_id}', "
            "token 7): it has no stimuli and no held-out validation.jsonl, so "
            "validate has nothing to check for it. Its evidence is the lens it was "
            "derived from and any qualification recorded for that lens on this "
            "model; qualification is not a freeze gate")
    advisories = [a for a in es.freeze_advisories(d, root) if "J-lens token direction" in a]
    assert advisories == [head + (
        ". No passing qualification of the lens on this model and revision is "
        f"recorded (steerlab-server jlens qualify {lens_id} {GEMMA} records one)")]
    assert es.jlens_pinned_advisory(CONCEPT, d["concepts"][0]["vectorArtifact"]) == head

    record = lens_env["lens"]
    qualification.append_qualification(record, Qualification(
        qualificationID="q-test", modelID=GEMMA, revision=REV, dtype="bfloat16",
        passed=True, lensSHA256=record.source.tensorSHA256,
        qualifiedAt="2026-12-21T00:00:00Z"), root=root)
    advisories = [a for a in es.freeze_advisories(d, root) if "J-lens token direction" in a]
    assert advisories == [head + (
        ". A passing qualification of the lens on this model is recorded "
        "(q-test, bfloat16, 2026-12-21T00:00:00Z): cite it")]


# --- the lifecycle -----------------------------------------------------------

def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def test_attach_validate_sweep_promote_and_the_agent_from_one_lens_direction(
        lens_env, monkeypatch, capsys):
    """derive with a corpus (table hit) → attach-artifact → verify → validate
    (skipped, with its reason) → sweep over two layers and two strengths →
    promote by the criterion → the agent resolves its injection. No step reads
    stimuli: the concept's directory holds only the sweep's markers."""
    from steerlab_server.experiment import model_variant, promote, tasks
    root = lens_env["root"]
    reference, out = _derive(lens_env)
    assert out["residualNorms"]["state"] == "hit"
    _study(root)
    es.attach_artifact(STUDY, CONCEPT, reference, root=root)
    assert Manifest.load(STUDY, root).verify(root) == []

    _write(os.path.join(root, "prompts", "dev", "dev.jsonl"),
           '{"text": "Write about the town."}\n')
    _write(os.path.join(root, "prompts", "batteries", "b.jsonl"),
           '{"prompt": "What is 1+1?", "answer": "2"}\n')
    # The sweep's marker instrument; the concept has no stimuli beside it.
    _write(os.path.join(root, "prompts", "concepts", CONCEPT, "markers.json"),
           json.dumps({"words": ["unlike"]}))
    d = es.load_raw(STUDY, root)
    d["sweep"] = {"layerFractions": [0.25, 0.5], "alphas": [0.1, 0.2],
                  "devPromptsFile": "prompts/dev/dev.jsonl",
                  "batteryFile": "prompts/batteries/b.jsonl", "maxTokens": 16}
    es.save_raw(d, root)

    @contextmanager
    def fake_model(model_id, revision):
        yield SimpleNamespace(model_id=model_id, revision=revision)

    def fake_generate(model, prompt, *, model_id=None, max_tokens=0,
                      temperature=0.0, injections=None, prompt_mode=None,
                      system_prompt=None, qwen_thinking_enabled=False):
        return ("unlike the others, the town was unlike itself 2"
                if injections else "the town woke slowly to a bright morning 2")

    monkeypatch.setattr(_owner_generate, "generate", fake_generate)
    logged = []
    validated = tasks.validate(STUDY, root, model_provider=fake_model, log=logged.append)
    assert any(line.startswith(f"{CONCEPT}: skipped — a J-lens token direction has no "
                               "stimuli") for line in logged), logged
    report = json.load(open(os.path.join(validated, "validation-report.json")))
    assert CONCEPT not in report["concepts"]

    run_dir = tasks.sweep(STUDY, root, model_provider=fake_model, log=lambda *_: None)
    assert os.listdir(os.path.join(root, "prompts", "concepts", CONCEPT)) == ["markers.json"]
    copy = _sidecar(root, os.path.join("runs", os.path.basename(run_dir), CONCEPT))
    original = _sidecar(root, reference)
    assert copy["jlensSource"] == provenance.block(original)
    assert copy["normTable"] == original["normTable"]
    assert copy["pinnedFrom"]["sourceMethod"] == "jlensTokenDirection"

    promoted = promote.promote(STUDY, CONCEPT, root=root, log=lambda *_: None)
    variant = promoted["variant"]
    assert variant["promotion"]["promotedBy"] == "criterion"
    injection = variant["injections"][0]
    assert injection["vectorArtifactID"] == os.path.join(
        "runs", os.path.basename(run_dir), CONCEPT)
    # The certificate's injected copy says which lens and token it is, and
    # which bytes it was copied from.
    injected = _sidecar(root, injection["vectorArtifactID"])
    assert injected["jlensSource"]["derivationIdentityHash"] == out["derivationIdentityHash"]
    assert injected["stimulusSetHash"] == original["stimulusSetHash"]
    assert injected["pinnedFrom"]["path"] == reference
    # The agent loads: its injection resolves to vectors in residual-norm units.
    agent = model_variant.ModelVariant.from_dict(variant)
    cells = model_variant.variant_injections(agent, root=root)
    # α in norm units becomes α · R / ‖v‖ with R the stamped table's norm.
    assert len(cells) == 1 and cells[0].layer == injection["layer"]
    length = sum(x * x for x in cells[0].vector) ** 0.5
    assert cells[0].alpha == pytest.approx(
        injection["alpha"] * NORMS[injection["layer"]] / length, rel=1e-5)
    # A run steers with it: the promoted agent seated as a condition injects
    # the lens direction's materialized copy, and the baseline injects nothing.
    from steerlab_server.experiment import tasks as run_tasks
    path = promoted["path"]
    raw = es.load_raw(STUDY, root)
    raw.update(seeds=[0], maxTokens=8, outcomeInstruments=["sampledText"])
    raw["variantConditions"] = [{
        "name": variant["name"], "artifactPath": os.path.relpath(path, root),
        "artifactHash": hashlib.sha256(open(path, "rb").read()).hexdigest(),
        "artifact": variant}]
    es.save_raw(raw, root)
    _write(os.path.join(root, "prompts", "tasks", "items.jsonl"),
           json.dumps({"id": "p0", "prompt": "Describe the town."}) + "\n")
    seen = []

    def recording_generate(model, prompt, *, model_id=None, max_tokens=0,
                           temperature=0.0, injections=None, prompt_mode=None,
                           system_prompt=None, qwen_thinking_enabled=False,
                           token_ids_out=None, **_reasoning):
        seen.append(list(injections or []))
        return "a town"

    monkeypatch.setattr(_owner_generate, "generate", recording_generate)
    ran = run_tasks.run(STUDY, "prompts/tasks/items.jsonl", root,
                        model_provider=fake_model, log=lambda *_: None)
    with open(os.path.join(ran, "generations.jsonl"), encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    steered = [r for r in records if r.get("condition") == variant["name"]]
    assert steered and all("error" not in r for r in steered)
    assert [len(i) for i in seen if i] and all(
        cell.layer == injection["layer"] for i in seen for cell in i)

    # The same direction, layer, and strength as a hand-made agent: both say
    # they are the same bytes of the same lens direction. The promoted copy
    # names the original's tensor hash (pinnedFrom) and its lens identity
    # (jlensSource); the hand-made record names the original's tensor hash.
    from steerlab_server import client_cli
    digest = hashlib.sha256(open(os.path.join(root, reference + ".safetensors"),
                                 "rb").read()).hexdigest()
    args = ["agent", "create", "by-hand", "--model", GEMMA, "--revision", REV,
            "--vector", reference, "--vector-sha256", digest,
            "--layer", str(injection["layer"]), "--strength", str(injection["alpha"]),
            "--reason", "the same lens direction", "--root", root, "--json"]
    capsys.readouterr()
    assert client_cli.main(args) == 0
    preview = json.loads(capsys.readouterr().out)["result"]
    hand = preview["document"]
    assert injected["pinnedFrom"]["sha256TensorHash"] == digest
    assert hand["handmade"]["inputs"]["vectors"][0]["artifactSHA256"] == digest
    assert _sidecar(root, hand["injections"][0]["vectorArtifactID"])["derivationIdentityHash"] \
        == injected["jlensSource"]["derivationIdentityHash"]
    by_hand = model_variant.variant_injections(
        model_variant.ModelVariant.from_dict(hand), root=root)
    assert by_hand[0].layer == cells[0].layer
    assert by_hand[0].vector == pytest.approx(cells[0].vector)
    assert by_hand[0].alpha == pytest.approx(cells[0].alpha)


# --- the shared fixture ------------------------------------------------------

def _regenerator():
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.dirname(FIXTURE)), "..", "..",
                        "scripts", "regenerate-cross-engine-fixtures.py")
    spec = importlib.util.spec_from_file_location("regenerate_fixtures",
                                                  os.path.normpath(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_shared_fixture_is_what_this_engine_does(tmp_path):
    """Each committed record re-attached through this engine gives the
    committed block or refusal, and the inputs are the generator's own (so
    the fixture is current). JLensAttachTests.swift reads the same file."""
    regenerate = _regenerator()
    with open(FIXTURE, encoding="utf-8") as handle:
        fixture = json.load(handle)
    labels = [label for label, _sidecar in regenerate.jlens_attach_cases()]
    assert [case["label"] for case in fixture["cases"]] == labels
    for case, (_label, sidecar) in zip(fixture["cases"], regenerate.jlens_attach_cases()):
        assert case["sidecarText"] == regenerate.jlens_attach_text(sidecar), \
            case["label"]
        outcome = regenerate.jlens_attach_outcome(
            case["sidecarText"], str(tmp_path / case["label"]))
        expected = {k: case[k] for k in ("concept", "refusal") if k in case}
        assert outcome == expected, case["label"]
    assert "concept" in fixture["cases"][0]
    assert all("refusal" in case for case in fixture["cases"][1:])
