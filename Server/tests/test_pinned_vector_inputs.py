"""A study that pins a vector artifact lists, packs, and unpacks what it
really reads.

``Tests/Fixtures/cross-engine/pinned-vector-inputs.json`` holds one case per
kind of concept, with the entries both engines must list for it, and the
sentence an attach says when the study type will not use the concept.
``PinnedVectorPackagingTests.swift`` reads the same file. Set
``STEERLAB_WRITE_CROSS_ENGINE_GOLDENS=1`` to rewrite it after a deliberate
change to the rule."""
import json
import os
import shutil
import tarfile

import pytest

from steerlab_server.experiment import bundles
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment.manifest import Manifest

FIXTURES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "Tests", "Fixtures", "cross-engine")
FIXTURE = os.path.join(FIXTURES, "pinned-vector-inputs.json")
VECTOR = "runs/20261222T000000000-derive-fixture/direction"
DIGEST = "a" * 64


def _pinned(name, source_method, source_concept, *, validation=None, **extra):
    return {"name": name, "stimulusSetHash": "fixture", "validationHash": validation,
            "options": {"method": "pinnedArtifact", "readingPosition": {"lastToken": {}}},
            "vectorArtifact": {
                "path": VECTOR, "sha256TensorHash": DIGEST, "sha256SidecarHash": DIGEST,
                "sourceMethod": source_method, "sourceConcept": source_concept,
                "residualNormSource": "neutral-corpus"},
            **extra}


def _ordinary(name, method, *, validation=None):
    return {"name": name, "stimulusSetHash": "fixture", "validationHash": validation,
            "options": {"method": method, "readingPosition": {"lastToken": {}}}}


def _cases():
    """``(label, concept)``: every kind of concept a study can pin."""
    return [
        ("lens-direction", _pinned("french", "jlensTokenDirection", "french")),
        ("optvec", _pinned("french", "optvec", "french")),
        ("sae-feature", _pinned("french", "gemmaScopeSAE", "french")),
        ("repe-reader-direction", _pinned("french", "repeReaderLAT", "french")),
        ("paired-source-other-name",
         _pinned("french-v2", "meanDifference", "french", validation=DIGEST)),
        ("grand-mean-source-other-name",
         _pinned("fear-v2", "emotionGrandMean", "fear", validation=DIGEST)),
        ("grand-mean-source-same-name", _pinned("fear", "emotionGrandMean", "fear")),
        ("designated-reference-source",
         _pinned("fear-v2", "designatedReference", "fear",
                 designatedReference={"name": "plain", "hash": DIGEST})),
        ("ordinary-paired", _ordinary("french", "meanDifference", validation=DIGEST)),
        ("ordinary-grand-mean", _ordinary("fear", "emotionGrandMean", validation=DIGEST)),
    ]


def _document(root, **fields):
    """A whole draft manifest, as this engine writes one, with ``fields``."""
    if not os.path.exists(os.path.join(root, "experiments", "study")):
        es.create("study", model_id="org/m", revision="0" * 40, root=root)
    d = json.loads(json.dumps(es.load_raw("study", root)))
    d["createdAt"] = "2026-12-22T00:00:00Z"
    d.update(fields)
    return d


def _concept_entries(d, root):
    return [{"path": os.path.relpath(e.path, root).replace(os.sep, "/"),
             "label": e.label, "required": e.required}
            for e in es.pinned_input_entries(d, root) if e.label.startswith("concept '")]


def _advisory_cases():
    concepts = [_ordinary("french", "meanDifference"), _ordinary("fear", "meanDifference")]
    return [
        ("agent-comparison", {"studyType": "agentComparison", "concepts": concepts}, ["french"]),
        ("agent-comparison-two", {"studyType": "agentComparison", "concepts": concepts},
         ["french", "fear"]),
        ("multi-agent", {"studyKind": "multiAgent", "studyType": "multiAgent",
                         "concepts": concepts}, ["french"]),
        ("concept-study", {"concepts": concepts}, ["french"]),
    ]


def _built(root):
    cases, advisories = [], []
    for label, concept in _cases():
        d = _document(root, concepts=[concept])
        cases.append({"label": label, "manifest": d, "entries": _concept_entries(d, root)})
    for label, fields, concepts in _advisory_cases():
        d = _document(root, **fields)
        advisories.append({"label": label, "manifest": d, "concepts": concepts,
                           "advisory": es.concept_not_used_advisory(d, concepts)})
    return {"about": ("What a study reads for each kind of concept it can pin, listed by "
                      "pinned_input_entries (Swift pinnedInputEntries), and what an attach "
                      "says when the study type will not use the concept. Written by "
                      "Server/tests/test_pinned_vector_inputs.py with "
                      "STEERLAB_WRITE_CROSS_ENGINE_GOLDENS=1; read there and by "
                      "PinnedVectorPackagingTests.swift."),
            "cases": cases, "advisories": advisories}


def test_the_shared_fixture_is_what_this_engine_lists(tmp_path):
    built = _built(str(tmp_path))
    if os.environ.get("STEERLAB_WRITE_CROSS_ENGINE_GOLDENS") == "1":
        with open(FIXTURE, "w", encoding="utf-8") as handle:
            json.dump(built, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
    with open(FIXTURE, encoding="utf-8") as handle:
        committed = json.load(handle)
    assert [c["label"] for c in committed["cases"]] == [c["label"] for c in built["cases"]]
    for ours, theirs in zip(built["cases"], committed["cases"]):
        assert ours["entries"] == theirs["entries"], ours["label"]
        # The committed document, not only the one built here.
        assert _concept_entries(theirs["manifest"], str(tmp_path)) == theirs["entries"]
    for ours, theirs in zip(built["advisories"], committed["advisories"]):
        assert ours["advisory"] == theirs["advisory"], ours["label"]


@pytest.mark.parametrize("label", ["lens-direction", "optvec", "sae-feature",
                                   "repe-reader-direction"])
def test_a_direction_without_stimuli_requires_its_two_files_and_nothing_else(label, tmp_path):
    d = _document(str(tmp_path), concepts=[dict(_cases())[label]])
    entries = _concept_entries(d, str(tmp_path))
    assert [e["path"] for e in entries if e["required"]] == [
        VECTOR + ".safetensors", VECTOR + ".json"]
    assert [e["path"] for e in entries if not e["required"]] == ["prompts/concepts/french"]


# --- a real lens study: packed, unpacked, submitted -------------------------------------

STUDY = "lens-sweep"


def _write(root, relative, text):
    path = os.path.join(root, relative)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def _lens_study(root):
    """The reported draft: one lens direction attached, a sweep grid, and a
    logprobShift rule. Returns the direction's extension-less path."""
    import base64
    with open(os.path.join(FIXTURES, "jlens-attach.json"), encoding="utf-8") as handle:
        fixture = json.load(handle)
    artifact = fixture["artifact"]
    _write(root, artifact + ".json", fixture["cases"][0]["sidecarText"])
    with open(os.path.join(root, artifact + ".safetensors"), "wb") as handle:
        handle.write(base64.b64decode(fixture["tensorBase64"]))
    es.create(STUDY, model_id=fixture["modelID"], revision=fixture["revision"], root=root)
    es.attach_artifact(STUDY, "unlike", artifact, root=root)
    _write(root, "prompts/dev/dev.jsonl", '{"id":"d1","prompt":"hello"}\n')
    _write(root, "prompts/dev/choice.jsonl",
           '{"id":"c1","prompt":"pick","options":["A","B"],"target":"A"}\n')
    _write(root, "prompts/batteries/sweep.jsonl", '{"prompt":"1+1=","answer":"2"}\n')
    path = es._path(STUDY, root)
    with open(path, encoding="utf-8") as handle:
        d = json.load(handle)
    d["sweep"] = {"layerFractions": [0.25, 0.5], "alphas": [0.02, 0.04],
                  "devPromptsFile": "prompts/dev/dev.jsonl",
                  "batteryFile": "prompts/batteries/sweep.jsonl",
                  "selection": {"objective": {
                      "metric": "logprobShift",
                      "choicePromptsFile": "prompts/dev/choice.jsonl"}}}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(d, handle)
    return artifact


@pytest.fixture()
def packed(tmp_path, monkeypatch):
    root = str(tmp_path / "source")
    os.makedirs(root)
    monkeypatch.setenv("STEERLAB_ROOT", root)
    monkeypatch.delenv("STEERLAB_RUN_ROOT", raising=False)
    artifact = _lens_study(root)
    assert Manifest.load(STUDY, root).verify(root) == []
    meta = bundles.package_experiment(STUDY, root=root)
    return {"root": root, "artifact": artifact, "meta": meta, "bundle": meta["bundlePath"],
            "target": str(tmp_path / "target"), "tmp": tmp_path}


def _copy_pair(packed, *, change=None):
    """Put the pinned pair in the target root first, as an engine that derived
    it would hold it; ``change`` names the suffix to alter."""
    for suffix in (".safetensors", ".json"):
        source = os.path.join(packed["root"], packed["artifact"] + suffix)
        dest = os.path.join(packed["target"], packed["artifact"] + suffix)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copyfile(source, dest)
        os.utime(dest, (1_000_000_000, 1_000_000_000))
        if suffix == change:
            with open(dest, "ab") as handle:
                handle.write(b" ")


def _tree(root):
    out = {}
    for directory, _dirs, names in os.walk(root):
        for name in names:
            path = os.path.join(directory, name)
            stat = os.stat(path)
            with open(path, "rb") as handle:
                out[os.path.relpath(path, root)] = (stat.st_ino, stat.st_mtime_ns, handle.read())
    return out


def test_the_bundle_carries_the_vector_and_no_stimuli(packed):
    assert {e["path"] for e in packed["meta"]["entries"]} == {
        f"experiments/{STUDY}/experiment.json",
        packed["artifact"] + ".safetensors", packed["artifact"] + ".json",
        "prompts/dev/dev.jsonl", "prompts/dev/choice.jsonl",
        "prompts/batteries/sweep.jsonl"}


def test_a_root_without_the_vector_gets_it(packed):
    out = bundles.import_bundle(packed["bundle"], target_root=packed["target"],
                                allow_overwrite=True)
    assert packed["artifact"] + ".safetensors" in out["extracted"]
    assert "alreadyPresent" not in out
    assert Manifest.load(STUDY, packed["target"]).verify(packed["target"]) == []


@pytest.mark.parametrize("allow_overwrite", [False, True])
def test_a_root_that_holds_the_same_vector_is_not_rewritten(packed, allow_overwrite):
    _copy_pair(packed)
    runs = os.path.join(packed["target"], "runs")
    before = _tree(runs)
    out = bundles.import_bundle(packed["bundle"], target_root=packed["target"],
                                allow_overwrite=allow_overwrite)
    assert _tree(runs) == before
    assert sorted(out["alreadyPresent"]) == sorted(
        [packed["artifact"] + ".json", packed["artifact"] + ".safetensors"])
    assert not any(name.startswith("runs/") for name in out["extracted"])
    assert Manifest.load(STUDY, packed["target"]).verify(packed["target"]) == []


@pytest.mark.parametrize("suffix", [".safetensors", ".json"])
def test_a_root_with_another_vector_at_that_path_is_refused_and_untouched(packed, suffix):
    _copy_pair(packed, change=suffix)
    before = _tree(packed["target"])
    with pytest.raises(bundles.BundleError) as refused:
        bundles.import_bundle(packed["bundle"], target_root=packed["target"],
                              allow_overwrite=True)
    assert packed["artifact"] + suffix in str(refused.value)
    assert _tree(packed["target"]) == before


def test_the_unchanged_file_is_still_checked_against_the_bundle(packed):
    """Holding the right bytes does not excuse a bundle whose own copy is not
    what its entry list says."""
    _copy_pair(packed)
    tampered = str(packed["tmp"] / "tampered.tar.gz")
    with tarfile.open(packed["bundle"], "r:gz") as source, \
            tarfile.open(tampered, "w:gz") as out:
        for member in source.getmembers():
            data = source.extractfile(member).read()
            if member.name == packed["artifact"] + ".safetensors":
                data = data[:-1] + bytes([data[-1] ^ 1])
            import io
            out.addfile(member, io.BytesIO(data))
    with pytest.raises(bundles.BundleError, match="hash mismatch"):
        bundles.import_bundle(tampered, target_root=packed["target"], allow_overwrite=True)


def test_the_conflict_repair_works(packed):
    """The repair as it reads: a new run folder, the copy attached, packaged."""
    _copy_pair(packed, change=".safetensors")
    copy = "runs/unlike-copy/unlike"
    for suffix in (".safetensors", ".json"):
        dest = os.path.join(packed["root"], copy + suffix)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copyfile(os.path.join(packed["root"], packed["artifact"] + suffix), dest)
    es.attach_artifact(STUDY, "unlike", copy, root=packed["root"])
    meta = bundles.package_experiment(STUDY, root=packed["root"])
    bundles.import_bundle(meta["bundlePath"], target_root=packed["target"],
                          allow_overwrite=True)
    assert Manifest.load(STUDY, packed["target"]).verify(packed["target"]) == []


def _submit(packed, *, bundle=None):
    from steerlab_server.api import submissions
    from steerlab_server.api.jobs import DurableJobStore, JobManager
    return submissions.submit_run_bundle(
        bundle or packed["bundle"], verb="sweep",
        jobs=JobManager(DurableJobStore(str(packed["tmp"] / "jobs.sqlite"))),
        executor="local", target_root=packed["target"], dry_run=True)


def test_a_dry_run_of_the_sweep_is_accepted(packed):
    os.makedirs(packed["target"])
    submission = _submit(packed)
    assert submission.verb == "sweep" and submission.dry_run
    assert submission.run_bundle["experiment"] == STUDY


def test_a_submission_names_the_conflict_before_anything_is_queued(packed, monkeypatch):
    from steerlab_server.api.submissions import SubmissionRefusal
    monkeypatch.setenv("STEERLAB_ROOT", packed["target"])
    _copy_pair(packed, change=".json")
    before = _tree(packed["target"])
    with pytest.raises(SubmissionRefusal) as refused:
        _submit(packed)
    assert refused.value.code == "artifactPin"
    assert packed["artifact"] + ".json" in str(refused.value)
    assert "attach-artifact" in refused.value.repair_action
    assert _tree(packed["target"]) == before


# --- what an attach says ----------------------------------------------------------------

def _declare_agent_comparison(root):
    path = es._path(STUDY, root)
    with open(path, encoding="utf-8") as handle:
        d = json.load(handle)
    d["studyType"] = "agentComparison"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(d, handle)


def _attach_arguments(root, artifact):
    return ["experiment", "attach-artifact", STUDY, "unlike", "--artifact", artifact,
            "--manifest-sha256", bundles.sha256_file(es._path(STUDY, root)),
            "--artifact-sha256", bundles.sha256_file(
                os.path.join(root, artifact + ".safetensors")),
            "--sidecar-sha256", bundles.sha256_file(os.path.join(root, artifact + ".json"))]


@pytest.mark.parametrize("comparison", [True, False])
def test_the_client_says_when_the_study_will_not_use_the_vector(packed, capsys, comparison):
    from steerlab_server import client_cli
    root = packed["root"]
    if comparison:
        _declare_agent_comparison(root)
    capsys.readouterr()
    code = client_cli.main([*_attach_arguments(root, packed["artifact"]),
                            "--root", root, "--json"])
    answer = json.loads(capsys.readouterr().out)
    assert code == 0, answer
    said = [n["detail"] for n in answer.get("advisories", [])
            if n["code"] == "conceptNotUsedByStudyType"]
    assert said == ([es.concept_not_used_advisory(es.load_raw(STUDY, root), ["unlike"])]
                    if comparison else [])
    assert answer["state"] == ("okWithAdvisories" if comparison else "ready")


@pytest.mark.parametrize("comparison", [True, False])
def test_the_client_says_it_for_an_ordinary_concept_too(packed, capsys, comparison):
    from steerlab_server import client_cli
    root = packed["root"]
    _write(root, "prompts/concepts/french/positive.jsonl", '{"text":"bonjour"}\n')
    _write(root, "prompts/concepts/french/negative.jsonl", '{"text":"hello"}\n')
    if comparison:
        _declare_agent_comparison(root)
    capsys.readouterr()
    code = client_cli.main(["experiment", "attach", STUDY, "french", "--root", root, "--json"])
    answer = json.loads(capsys.readouterr().out)
    assert code == 0, answer
    assert [n["code"] for n in answer.get("advisories", [])] == (
        ["conceptNotUsedByStudyType"] if comparison else [])


def test_the_engine_command_line_says_it(packed, capsys):
    from steerlab_server import cli
    root = packed["root"]
    _declare_agent_comparison(root)
    capsys.readouterr()
    # The exit code is not this test's: the draft also lacks task prompts.
    cli.main(["experiment", "attach-artifact", STUDY, "unlike", "--artifact",
              packed["artifact"], "--root", root])
    assert "ADVISORY: concept 'unlike' is recorded in this draft, but an agent " \
        "comparison does not use, verify, or package it." in capsys.readouterr().out


def test_starting_a_new_study_as_the_advisory_says_makes_the_concept_active(packed, capsys):
    """The advisory names `experiment create`: a study made that way uses it."""
    from steerlab_server import client_cli
    root = packed["root"]
    _declare_agent_comparison(root)
    d = es.load_raw(STUDY, root)
    assert client_cli.main(["experiment", "create", "fresh", "--model", d["modelID"],
                            "--revision", d["modelRevision"], "--root", root, "--json"]) == 0
    fresh = es.attach_artifact("fresh", "unlike", packed["artifact"], root=root)
    assert es.concept_not_used_advisory(fresh, ["unlike"]) is None
