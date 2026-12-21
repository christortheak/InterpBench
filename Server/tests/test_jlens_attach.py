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


def _reidentify(sidecar, token_id=None, lens_source_hash="unset", revision="unset",
                **flat):
    """Set flat keys, then make the record's identity and stimulus hash the
    ones the OLD coercion computed for them, so only a type check refuses."""
    sidecar.update(flat)
    identity = derive.derivation_identity_hash(
        lens_id=sidecar["sourceLensID"],
        lens_source_hash=(sidecar["sourceLensSHA256"] if lens_source_hash == "unset"
                          else lens_source_hash),
        model_id=sidecar["modelID"],
        revision=sidecar["revision"] if revision == "unset" else revision,
        token_id=sidecar["tokenID"] if token_id is None else token_id,
        direction_convention=sidecar["directionConvention"],
        readout_convention=sidecar["readoutConvention"])
    sidecar.update(derivationIdentityHash=identity, stimulusSetHash="jlens:" + identity)
    return identity


def _nest(sidecar, token_id=None, revision="unset", **nested):
    """A nested ``jlensSource`` block that differs from the flat keys beside
    it in ``nested``, and hashes (on its own) to the identity it records."""
    block = {**provenance.block(sidecar), **nested}
    identity = _reidentify(dict(sidecar), token_id=token_id, revision=revision)
    block["derivationIdentityHash"] = identity
    sidecar.update(jlensSource=block, stimulusSetHash="jlens:" + identity)


@pytest.mark.parametrize("damage, expected", [
    (lambda s: s.pop("sourceLensID"), "carries no J-lens provenance (lensID missing)"),
    (lambda s: s.update(tokenID=9), "provenance does not match its identity"),
    (lambda s: s.update(stimulusSetHash="jlens:" + "0" * 64),
     "provenance does not match its identity"),
    # The reviewer's probe: 7.9 was coerced to 7 and attached on this engine
    # while Swift refused it. Each record below hashes, by the old coercion, to
    # the identity it records, so only the value's type can refuse it.
    (lambda s: _reidentify(s, tokenID=7.9, token_id=7), "provenance does not match its identity"),
    (lambda s: _reidentify(s, tokenID="7", token_id=7), "provenance does not match its identity"),
    (lambda s: _reidentify(s, tokenID=True, token_id=1), "provenance does not match its identity"),
    # The lens hash is a string or null, never a number.
    (lambda s: _reidentify(s, sourceLensSHA256=7, lens_source_hash=7),
     "provenance does not match its identity"),
    # A nested block from revision A beside the record's own revision B (the
    # study's), self-consistent on its own: the two statements must agree.
    (lambda s: _nest(s, modelRevision="f" * 40, revision="f" * 40),
     "provenance does not match its identity"),
    (lambda s: _nest(s, tokenID=8, token_id=8), "provenance does not match its identity"),
    (lambda s: _nest(s, modelID="other/model"), "provenance does not match its identity"),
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

def _lens_advisories(d, root):
    return [a for a in es.freeze_advisories(d, root) if "J-lens token direction" in a]


def _head(lens_id):
    return (f"concept '{CONCEPT}' pins a J-lens token direction (lens '{lens_id}', "
            "token 7): it has no stimuli and no held-out validation.jsonl, so "
            "validate has nothing to check for it. Its evidence is the lens it was "
            "derived from and any qualification recorded for that lens on this "
            "model; qualification is not a freeze gate")


SCOPE = (". A lens qualification says the lens reads this model faithfully; it "
         "does not validate reading the token direction as a behavior")


def _bound(record, qualification_id="q-bound", **overrides):
    from steerlab_server.jlens.schemas import Qualification
    fields = dict(qualificationID=qualification_id, modelID=GEMMA, revision=REV,
                  dtype="bfloat16", passed=True, lensSHA256=record.source.tensorSHA256,
                  convertedSHA256=record.converted.sha256, layers=[1, 2],
                  qualifiedAt="2026-12-21T00:00:00Z")
    fields.update(overrides)
    return Qualification(**fields)


def test_the_freeze_advisory_says_what_validate_cannot_check_and_the_qualification(
        lens_env):
    """Three outcomes, each closed by what a lens qualification does and does
    not establish: none recorded; one recorded but not bound to the pinned
    lens bytes (cannot be cited); one bound to them (can be cited)."""
    from steerlab_server.jlens import qualification
    root = lens_env["root"]
    reference, _out = _derive(lens_env)
    _study(root)
    d = es.attach_artifact(STUDY, CONCEPT, reference, root=root)
    lens_id = lens_env["lens"].lensID
    head = _head(lens_id)
    assert es.jlens_pinned_advisory(CONCEPT, d["concepts"][0]["vectorArtifact"]) == head
    assert _lens_advisories(d, root) == [head + (
        ". No passing qualification of the lens on this model and revision is "
        f"recorded (steerlab-server jlens qualify {lens_id} {GEMMA} --revision {REV} "
        "records one)") + SCOPE]

    record = lens_env["lens"]
    # The reviewer's probe: a historical pass with matching model and revision
    # but no lens hash, converted hash, or layers. The ordinary resolver
    # matches nothing, and the advisory no longer says "cite it".
    qualification.append_qualification(record, _bound(
        record, "q-historical", lensSHA256=None, convertedSHA256=None, layers=[]),
        root=root)
    assert record.qualification_for(GEMMA, REV, "bfloat16") is None
    unbound = head + (
        ". A passing qualification of the lens on this model and revision is "
        "recorded (q-historical, bfloat16, 2026-12-21T00:00:00Z), but it is not "
        "tied to this lens file (it records no lens hash), so it cannot be cited "
        f"for it; steerlab-server jlens qualify {lens_id} {GEMMA} --revision {REV} "
        "records one that is") + SCOPE
    assert _lens_advisories(d, root) == [unbound]
    assert "cite it" not in unbound

    # Measured on other lens bytes: still not tied to this file.
    qualification.append_qualification(record, _bound(
        record, "q-other-bytes", lensSHA256="9" * 64), root=root)
    assert _lens_advisories(d, root) == [unbound.replace(
        "q-historical", "q-other-bytes").replace(
        "it records no lens hash", "it was measured on other lens bytes")]

    # Bound to the pinned bytes: the resolver's own binding, so it can be cited.
    qualification.append_qualification(record, _bound(record), root=root)
    assert record.qualification_for(GEMMA, REV, "bfloat16").qualificationID == "q-bound"
    assert _lens_advisories(d, root) == [head + (
        ". A passing qualification of the lens on this model and revision is "
        "recorded for this lens file (q-bound, bfloat16, 2026-12-21T00:00:00Z; "
        f"tested runtime {GEMMA}@{REV}/bfloat16/none, layers 1, 2): it can be "
        "cited for this direction's lens") + SCOPE]


def test_the_qualification_is_read_from_the_requested_root(lens_env, monkeypatch, tmp_path):
    """The reviewer's second probe: the advisory receives ``root`` and must
    resolve the lens there, whatever the ambient workspace is."""
    from steerlab_server.jlens import qualification
    root = lens_env["root"]
    reference, _out = _derive(lens_env)
    _study(root)
    d = es.attach_artifact(STUDY, CONCEPT, reference, root=root)
    record = lens_env["lens"]
    qualification.append_qualification(record, _bound(record), root=root)
    expected = _lens_advisories(d, root)
    assert "is not in this engine's lens library" not in expected[0]
    elsewhere = tmp_path / "another-workspace"
    elsewhere.mkdir()
    monkeypatch.setenv("STEERLAB_ROOT", str(elsewhere))
    assert _lens_advisories(d, root) == expected


def test_an_unreadable_lens_library_never_sinks_a_freeze(lens_env):
    root = lens_env["root"]
    reference, _out = _derive(lens_env)
    _study(root)
    d = es.attach_artifact(STUDY, CONCEPT, reference, root=root)
    d["concepts"][0]["vectorArtifact"]["jlensSource"]["lensID"] = "no-such-lens"
    advisories = [a for a in es.freeze_advisories(d, root)
                  if "J-lens token direction" in a]
    assert advisories == [_head("no-such-lens") + (
        ". The lens 'no-such-lens' is not in this engine's lens library, so whether "
        "it was qualified on this model cannot be checked here") + SCOPE]


def test_a_direction_derived_with_no_revision_records_null_on_both_sides(lens_env, monkeypatch):
    """Follow-up review, item 3(a). With no revision given and none cached,
    derive writes ``revision: null`` and no nested block, so the provenance
    block's ``modelRevision`` is null too and the check accepts it; with no
    pinned revision no stored table is used, so attach refuses it for its
    missing norms (the shared norms repair), not for its provenance."""
    monkeypatch.setattr(derive, "cached_revision_of", lambda model_id: None)
    root = lens_env["root"]
    out = derive.derive_direction(lens_env["lens"].lensID, 7, model_id=GEMMA,
                                  revision=None, root=root, name=CONCEPT,
                                  neutral_corpus_path=lens_env["corpus"])
    reference = os.path.relpath(os.path.join(out["runDirectory"], out["name"]),
                                root).replace(os.sep, "/")
    sidecar = _sidecar(root, reference)
    assert sidecar.get("revision") is None and provenance.BLOCK_KEY not in sidecar
    assert provenance.block(sidecar)["modelRevision"] is None
    assert provenance.problem(sidecar, reference) is None
    _study(root)
    with pytest.raises(es.ExperimentStoreError, match="records no residualNormSource"):
        es.attach_artifact(STUDY, CONCEPT, reference, root=root)


def test_a_lens_direction_stamped_on_another_revision_names_the_derive_repair(lens_env):
    """A lens direction stamped from a table at derive time has a normTable
    and no normBackfill block, so the backfill repair would lead nowhere: the
    advisory says to derive it again at the pinned revision (pre-push review
    of 2026-12-21, item 1 of the follow-up). The table's revision is edited
    here; the identity does not read it."""
    from steerlab_server.experiment import norm_revision
    root = lens_env["root"]
    reference, _out = _derive(lens_env)
    other = "f" * 40
    _rewrite(root, reference, lambda s: s["normTable"]["identity"].update(revision=other))
    assert "normBackfill" not in _sidecar(root, reference)
    _study(root)
    d = es.attach_artifact(STUDY, CONCEPT, reference, root=root)
    expected = (
        f"concept '{CONCEPT}' (vector artifact '{reference}') has residual norms "
        f"measured on revision {other} of {GEMMA}, not on the study's pinned revision "
        f"{REV}: its residual-norm denominator, and so every strength in norm units, "
        f"was measured on the other checkpoint. To measure it on revision {REV}, "
        "derive it again at that revision with the neutral corpus (steerlab-server "
        f"jlens derive <lens-id> {GEMMA} --token-id N --revision {REV} --corpus "
        "<path>), or derive it without --corpus and run the vector-norms job on that "
        f"direction with revision {REV} and remeasure set, then use the new artifact. "
        "Nothing is refused, and a run is not changed")
    assert es.pinned_artifact_advisories(d, CONCEPT, root) == [expected]
    assert expected in es.freeze_advisories(d, root)
    assert norm_revision.repair_kind(_sidecar(root, reference)) == norm_revision.JLENS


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
    # Every record the lens provenance check reads, through the whole
    # lifecycle: only the original attach reaches it (follow-up review, item 3).
    checked = []
    real_problem = provenance.problem
    monkeypatch.setattr(provenance, "problem", lambda sidecar, artifact: (
        checked.append(artifact), real_problem(sidecar, artifact))[1])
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
    # The sweep's and the agent's materialized copies carry the nested block
    # beside the running revision, and agree with it; but no product path
    # passes a copy through the provenance check: verify, sweep
    # materialization, promotion, and the agent's injection never call it,
    # and an attach of a copy is refused earlier, as a materialized pin.
    assert Manifest.load(STUDY, root).verify(root) == []
    assert checked == [reference]
    for document in (copy, injected):
        assert document["extractionMethod"] == "pinnedArtifact"
        assert document["revision"] == document["jlensSource"]["modelRevision"] == REV
    copy_reference = injection["vectorArtifactID"]
    with pytest.raises(es.ExperimentStoreError, match="is itself a materialized pinned artifact"):
        es.attach_artifact(STUDY, "copy", copy_reference, root=root)
    assert checked == [reference]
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


# --- a study whose only steering inputs are lens directions ------------------

def _file_sha(root, rel):
    return hashlib.sha256(open(os.path.join(root, rel), "rb").read()).hexdigest()


@contextmanager
def _patched(environment, generator):
    """Environment variables and the generator, set for the block and put
    back afterwards (a plain helper, so the Swift suite can call it too)."""
    saved = {key: os.environ.get(key) for key in environment}
    saved_generate = _owner_generate.generate
    os.environ.update({k: v for k, v in environment.items() if v is not None})
    for key, value in environment.items():
        if value is None:
            os.environ.pop(key, None)
    _owner_generate.generate = generator
    try:
        yield
    finally:
        _owner_generate.generate = saved_generate
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def build_lens_only_study(base) -> dict:
    """Two lens directions and nothing else, carried from derivation to a
    frozen, run, and analyzed study under ``base``: attach both through the
    client, verify, validate (both skipped), sweep, promote one by the
    criterion, make a hand-made agent from the other with ``agent create``,
    attach both agents, validate again (the agents' capability battery),
    freeze with no --force, verify again, run, and analyze. Authoring goes
    through the client's verbs; validate, sweep, promote, run, and analyze
    through the engine functions those verbs call, with a scripted generator
    (no model is loaded). Returns what each gate said; the workspace stays at
    ``facts["root"]``. JLensAttachTests.swift calls this too."""
    import io
    from contextlib import redirect_stdout
    from pathlib import Path

    from steerlab_server import client_cli
    from steerlab_server.experiment import analysis_workflow, promote, tasks
    from tests.test_jlens_derive import _fake_model_snapshot, _stub_lens

    base = Path(base)
    hub, _embed, _norm = _fake_model_snapshot(base, revision=REV)
    root = str(base / "ws")
    corpus = os.path.join(root, "prompts", "neutral", "corpus.jsonl")
    _write(corpus, "".join(json.dumps({"text": t}) + "\n" for t in "abcd"))

    def cli(*args):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = client_cli.main([*args, "--root", root, "--json"])
        envelope = json.loads(buffer.getvalue())
        assert code == 0, envelope
        return envelope

    def manifest_sha():
        return _file_sha(root, os.path.join("experiments", STUDY, "experiment.json"))

    @contextmanager
    def fake_model(model_id, revision):
        yield SimpleNamespace(model_id=model_id, revision=revision)

    def fake_generate(model, prompt, *, model_id=None, max_tokens=0,
                      temperature=0.0, injections=None, prompt_mode=None,
                      system_prompt=None, qwen_thinking_enabled=False,
                      token_ids_out=None, **_reasoning):
        return ("unlike the others, contested and unlike 2"
                if injections else "the town woke slowly to a bright morning 2")

    facts: dict = {"root": root}
    environment = {"HF_HUB_CACHE": hub, "STEERLAB_ROOT": root,
                   "STEERLAB_LENS_LIBRARY_ROOT": None, "STEERLAB_RUN_ROOT": None}
    with _patched(environment, fake_generate):
        lens = _stub_lens(base, root)
        corpus_hash = hashlib.sha256(open(corpus, "rb").read()).hexdigest()
        ident = norm_table.identity(model_id=GEMMA, revision=REV, corpus_sha256=corpus_hash,
                                    reading_position="last token",
                                    substrate=vector_store.SUBSTRATE)
        norm_table.store(ident, NORMS, measured_on={"dtype": "bfloat16"},
                         provenance={"runDirectory": "runs/the-measurement"},
                         corpus_text_count=4,
                         directory=os.path.join(root, "runs", "norm-tables"))
        references, states = [], []
        for token, name in ((7, "unlike"), (8, "contested")):
            out = derive.derive_direction(lens.lensID, token, model_id=GEMMA, revision=REV,
                                          root=root, name=name, neutral_corpus_path=corpus)
            references.append(os.path.relpath(os.path.join(out["runDirectory"], out["name"]),
                                              root).replace(os.sep, "/"))
            states.append(out["residualNorms"]["state"])
        first, second = references
        concepts = [os.path.basename(first), os.path.basename(second)]
        facts.update(lensID=lens.lensID, normStates=states, concepts=concepts)

        cli("experiment", "create", STUDY, "--model", GEMMA, "--revision", REV)
        for reference, concept in zip(references, concepts):
            cli("experiment", "attach-artifact", STUDY, concept, "--artifact", reference,
                "--artifact-sha256", _file_sha(root, reference + ".safetensors"),
                "--sidecar-sha256", _file_sha(root, reference + ".json"),
                "--manifest-sha256", manifest_sha())
        facts["draftVerify"] = cli("experiment", "verify", STUDY)["state"]

        _write(os.path.join(root, "prompts", "dev", "dev.jsonl"),
               '{"text": "Write about the town."}\n')
        for battery in ("b.jsonl", "basic.jsonl"):  # the sweep's, and the default
            _write(os.path.join(root, "prompts", "batteries", battery),
                   '{"prompt": "What is 1+1?", "answer": "2"}\n')
        for concept in concepts:  # the sweep's marker instrument, nothing else
            _write(os.path.join(root, "prompts", "concepts", concept, "markers.json"),
                   json.dumps({"words": ["unlike", "contested"]}))
        cli("experiment", "set-sweep-grid", STUDY, "--layer-fractions", "0.25,0.5",
            "--alphas", "0.1,0.2", "--dev-prompts", "prompts/dev/dev.jsonl",
            "--battery", "prompts/batteries/b.jsonl", "--max-tokens", "16")

        logged = []
        validated = tasks.validate(STUDY, root, model_provider=fake_model, log=logged.append)
        facts["firstValidateLog"] = logged
        facts["firstValidateReport"] = json.load(
            open(os.path.join(validated, "validation-report.json")))

        tasks.sweep(STUDY, root, model_provider=fake_model, log=lambda *_: None)
        promoted = promote.promote(STUDY, concepts[0], root=root, log=lambda *_: None)
        facts["promotedBy"] = promoted["variant"]["promotion"]["promotedBy"]
        facts["sweptAgent"] = promoted["variant"]["name"]
        swept_rel = os.path.relpath(promoted["path"], root).replace(os.sep, "/")

        hand_args = ["agent", "create", "contested-by-hand", "--model", GEMMA,
                     "--revision", REV, "--vector", second,
                     "--vector-sha256", _file_sha(root, second + ".safetensors"),
                     "--layer", "1", "--strength", "0.1",
                     "--reason", "a layer and strength chosen by hand"]
        preview = cli(*hand_args)["result"]
        hand_rel = cli(*hand_args, "--review-sha256", preview["reviewSHA256"])["result"]["path"]
        for rel in (swept_rel, hand_rel):
            cli("experiment", "attach-agent", STUDY, "--artifact", rel,
                "--artifact-sha256", _file_sha(root, rel), "--manifest-sha256", manifest_sha())
        items = str(base / "items.jsonl")
        _write(items, json.dumps({"id": "p0", "prompt": "Describe the town."}) + "\n")
        cli("experiment", "import-prompts", STUDY, "--file", items,
            "--manifest-sha256", manifest_sha())

        # The sweep recommended a cell for the hand-made agent's concept too.
        # A study with agent conditions runs agents only, so freeze asks for
        # that recommendation to be bound to a promoted agent or removed (the
        # rule for every concept, not only lens directions); it is removed,
        # as the refusal's repair says.
        cli("experiment", "remove-condition", STUDY, f"{concepts[1]}-recommended")
        # A study with agent conditions validates them too (the capability
        # battery per agent, matched to the final pins), so validate runs
        # again now that the arms are attached.
        logged = []
        final = tasks.validate(STUDY, root, model_provider=fake_model, log=logged.append)
        facts["finalValidateLog"] = logged
        facts["finalValidateReport"] = json.load(
            open(os.path.join(final, "validation-report.json")))
        facts["finalValidateEvidence"] = json.load(
            open(os.path.join(final, "validation-evidence.json")))

        facts["freeze"] = cli("experiment", "freeze", STUDY)["result"]
        facts["frozenManifest"] = es.load_raw(STUDY, root)
        facts["frozenVerify"] = cli("experiment", "verify", STUDY)["state"]
        facts["frozenViolations"] = Manifest.load(STUDY, root).verify(root)

        ran = tasks.run(STUDY, None, root, model_provider=fake_model, log=lambda *_: None)
        with open(os.path.join(ran, "generations.jsonl"), encoding="utf-8") as handle:
            facts["runRecords"] = [json.loads(line) for line in handle if line.strip()]
        analyzed = analysis_workflow.analyze(STUDY, root, log=lambda *_: None)
        with open(os.path.join(analyzed, "effect-sizes.csv"), encoding="utf-8") as handle:
            facts["effectConditions"] = sorted(
                {row.split(",")[0] for row in handle.read().splitlines()[1:]})
        facts["analyzeAdvisories"] = os.path.exists(os.path.join(analyzed, "advisories.txt"))
    return facts


def test_a_lens_only_study_freezes_without_force_runs_and_analyzes(tmp_path):
    facts = build_lens_only_study(tmp_path)
    concepts = facts["concepts"]
    agents = {facts["sweptAgent"], "contested-by-hand"}
    assert facts["normStates"] == ["hit", "hit"]
    # Verified before its sweep, so with no arm yet: accepted, and explained.
    assert facts["draftVerify"] == "okWithAdvisories"
    # Validate skips each lens concept with its reason, both times.
    for log in (facts["firstValidateLog"], facts["finalValidateLog"]):
        for concept in concepts:
            assert any(line.startswith(f"{concept}: skipped — a J-lens token direction "
                                       "has no stimuli") for line in log), log
    assert facts["firstValidateReport"]["concepts"] == {}
    # The lens concepts owe no held-out probe, so the run is not vacuous; the
    # agents' capability battery is what the final run measured.
    assert facts["finalValidateReport"]["concepts"] == {}
    assert facts["finalValidateReport"]["vacuousConcepts"] == []
    assert facts["finalValidateEvidence"]["vacuousConcepts"] == []
    assert {r["condition"] for r in facts["finalValidateEvidence"]["batteryResults"]} == \
        agents | {"baseline"}
    assert facts["promotedBy"] == "criterion"
    # Freeze with no --force; one advisory per lens concept, nothing else.
    frozen = facts["freeze"]
    assert frozen["forced"] is False and frozen["status"] == "frozen"
    advisories = frozen["freezeAdvisories"]
    assert sorted(a.split("'")[1] for a in advisories) == sorted(concepts)
    assert all(" pins a J-lens token direction " in a for a in advisories)
    d = facts["frozenManifest"]
    assert d["status"] == "frozen" and "forcedGatesSkipped" not in d
    for entry in d["concepts"]:
        assert entry["vectorArtifact"]["jlensSource"]["lensID"] == facts["lensID"]
        assert entry["vectorArtifact"]["normTable"]["table"]["store"] == "runRoot"
    assert facts["frozenVerify"] == "ready" and facts["frozenViolations"] == []
    # The run measures the baseline and both agents; analyze compares each
    # agent with the baseline and adds no advisory about validation.
    assert {r.get("condition") for r in facts["runRecords"]} == agents | {"baseline"}
    assert all("error" not in r for r in facts["runRecords"])
    assert set(facts["effectConditions"]) == agents
    assert facts["analyzeAdvisories"] is False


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
    attached = {"derive-stamped", "token-id-whole-float"}
    assert {case["label"] for case in fixture["cases"] if "concept" in case} == attached
    assert all("refusal" in case for case in fixture["cases"]
               if case["label"] not in attached)
    # A token id written 7.0 is pinned as the whole number 7, the same block.
    whole = next(c for c in fixture["cases"] if c["label"] == "token-id-whole-float")
    assert whole["concept"]["vectorArtifact"]["jlensSource"] == \
        fixture["cases"][0]["concept"]["vectorArtifact"]["jlensSource"]
    # The lens advisory's closing sentence, and the residual-norm revision
    # sentence, as this engine writes them; Swift reads the same values.
    assert fixture["qualificationScope"] == es.JLENS_QUALIFICATION_SCOPE
    assert fixture["normRevisionAdvisories"] == regenerate.norm_revision_advisories()
    # The freeze advisory quotes each token piece as this engine does; Swift
    # reads the same list.
    assert fixture["advisories"] == regenerate.jlens_advisories(fixture["cases"][0]["concept"])
    assert {"\n", "\t", '"', "\\", "\x7f", "caf\u00e9"} <= {a["tokenPiece"] for a in fixture["advisories"]}
