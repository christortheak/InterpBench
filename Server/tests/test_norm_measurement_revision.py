"""A vector whose residual norms were measured on another revision than the
study or agent pins (pre-push review of 2026-12-21, H2).

A legacy record can carry no extraction revision yet a known MEASUREMENT
revision: the stored table it was stamped from (``normTable.identity``), or
the measurement made for it (``normBackfill.measurementRevision``). When that
revision is a full commit other than the pinned one, attach, freeze, and agent
create say so in one shared sentence (Swift twin ``NormMeasurementRevision``,
pinned by ``Tests/Fixtures/cross-engine/jlens-attach.json``). Nothing is
refused, the manifest pin is unchanged, and no extraction revision is written.
"""
import hashlib
import json
import os

import pytest

from steerlab_server import cli as engine_cli
from steerlab_server import client_cli
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import norm_revision
from steerlab_server.experiment.manifest import Manifest
from steerlab_server.steering.vector_store import ConceptVectors, SteeringVectorSidecar, save

MODEL = "test/model"
A = "a" * 40
B = "b" * 40
STUDY = "legacy-study"
CONCEPT = "legacy"
REFERENCE = "runs/20261221T000000000-legacy/legacy"


def _vector(root, *, table_revision=None, measured_revision=None, revision=None,
            backfill=True):
    """A legacy OptVec record (no extraction revision unless given) whose
    norms were stamped from a table measured at ``table_revision`` or measured
    for it at ``measured_revision``."""
    run = os.path.join(root, os.path.dirname(REFERENCE))
    vectors = ConceptVectors(per_layer=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]])
    sidecar = SteeringVectorSidecar.make(
        model_id=MODEL, concept=CONCEPT, stimulus_set_hash="optvec:" + "e" * 64,
        vectors=vectors, revision=revision, extraction_method="optvec",
        residual_norm_per_layer=[5.0, 6.0, 7.0, 8.0],
        residual_norm_source="neutral-corpus")
    save(vectors, sidecar, run, CONCEPT)
    path = os.path.join(root, REFERENCE + ".json")
    with open(path, encoding="utf-8") as handle:
        record = json.load(handle)
    record["extractionDate"] = "2026-12-21T00:00:00Z"  # the same bytes every time
    record["optvec"] = {"layer": 2, "runID": "optvec-run", "seed": 0}
    if table_revision is not None:
        record["normTable"] = {
            "table": {"store": "runRoot", "fileName": "f" * 64 + ".json"},
            "tableFileSHA256": "d" * 64, "identitySHA256": "f" * 64,
            "identity": {"modelID": MODEL, "revision": table_revision},
            "tableLayerCount": 4, "measuredInRun": "vector-norms-legacy"}
    if backfill:
        record["normBackfill"] = {"sourceArtifact": "runs/source/legacy",
                                  "sourceVectorsHash": "c" * 64,
                                  "date": "2026-12-21T00:00:00Z"}
    if measured_revision is not None:
        record["normBackfill"]["measurementRevision"] = measured_revision
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
    return REFERENCE


def _study(root, revision=B):
    es.create(STUDY, model_id=MODEL, revision=revision, root=root)


def _expected(subject, measured, pinned, whose):
    return (f"{subject} has residual norms measured on revision {measured} of "
            f"{MODEL}, not on {whose} revision {pinned}: its residual-norm "
            "denominator, and so every strength in norm units, was measured on "
            f"the other checkpoint. To measure it on revision {pinned}, run "
            "steerlab-server vectors backfill-norms on the vector it was made "
            "from (the sourceArtifact in its normBackfill block) with --revision "
            f"{pinned} --remeasure, or the vector-norms job with revision {pinned} "
            "and remeasure set, then use the new artifact. Nothing is refused, and "
            "a run is not changed")


SUBJECT = f"concept '{CONCEPT}' (vector artifact '{REFERENCE}')"


def test_a_table_measured_at_a_attached_to_a_study_at_b_is_said_at_attach_and_freeze(tmp_path):
    """The reviewer's probe: no extraction revision, norms stamped from a
    table measured at A, attached to a study pinned to B. It attaches,
    verifies, and freezes as before, and both attach and freeze say so."""
    root = str(tmp_path)
    reference = _vector(root, table_revision=A)
    _study(root)
    d = es.attach_artifact(STUDY, CONCEPT, reference, root=root)
    assert Manifest.load(STUDY, root).verify(root) == []
    pin = d["concepts"][0]["vectorArtifact"]
    assert pin["normTable"]["identity"]["revision"] == A
    with open(os.path.join(root, reference + ".json"), encoding="utf-8") as handle:
        assert json.load(handle).get("revision") is None  # never invented
    note = _expected(SUBJECT, A, B, "the study's pinned")
    assert es.pinned_artifact_advisories(d, CONCEPT, root) == [note]
    assert note in es.freeze_advisories(d, root)


def test_a_measurement_made_for_the_record_is_read_from_the_pinned_sidecar(tmp_path):
    root = str(tmp_path)
    reference = _vector(root, measured_revision=A.upper())
    _study(root)
    d = es.attach_artifact(STUDY, CONCEPT, reference, root=root)
    assert "normTable" not in d["concepts"][0]["vectorArtifact"]
    note = _expected(SUBJECT, A.upper(), B, "the study's pinned")
    assert es.pinned_artifact_advisories(d, CONCEPT, root) == [note]
    assert note in es.freeze_advisories(d, root)


@pytest.mark.parametrize("table, measured, study", [
    (None, None, B),          # measurement revision unknown: nothing said
    (B, None, B),             # same commit
    (B.upper(), None, B),     # same commit, other case
    (None, B, B),
    ("main", None, B),        # not a full commit
    (A[:12], None, B),        # a shortened commit
])
def test_nothing_is_said_when_the_revision_is_unknown_or_the_same(tmp_path, table, measured, study):
    root = str(tmp_path)
    reference = _vector(root, table_revision=table, measured_revision=measured)
    _study(root, study)
    d = es.attach_artifact(STUDY, CONCEPT, reference, root=root)
    assert es.pinned_artifact_advisories(d, CONCEPT, root) == []
    assert not [a for a in es.freeze_advisories(d, root) if "residual norms measured" in a]


def test_a_drifted_sidecar_is_not_read_for_the_note(tmp_path):
    """The sidecar is read only when it is the file the pin hashed; a drifted
    one is verify()'s finding."""
    root = str(tmp_path)
    reference = _vector(root, measured_revision=A)
    _study(root)
    d = es.attach_artifact(STUDY, CONCEPT, reference, root=root)
    path = os.path.join(root, reference + ".json")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("\n")
    assert es.pinned_artifact_advisories(d, CONCEPT, root) == []


def test_the_engine_attach_command_prints_the_note(tmp_path, monkeypatch, capsys):
    root = str(tmp_path)
    monkeypatch.setenv("STEERLAB_ROOT", root)
    reference = _vector(root, table_revision=A)
    _study(root)
    code = engine_cli.main(["experiment", "attach-artifact", STUDY, CONCEPT,
                            "--artifact", reference])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "ADVISORY: " + _expected(SUBJECT, A, B, "the study's pinned") in out


def test_the_client_attach_envelope_carries_the_note(tmp_path, capsys):
    root = str(tmp_path)
    reference = _vector(root, table_revision=A)
    _study(root)

    def run(*args):
        code = client_cli.main([*args, "--root", root, "--json"])
        return code, json.loads(capsys.readouterr().out)

    def digest(relative):
        with open(os.path.join(root, relative), "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()

    code, attached = run(
        "experiment", "attach-artifact", STUDY, CONCEPT, "--artifact", reference,
        "--manifest-sha256", digest(f"experiments/{STUDY}/experiment.json"),
        "--artifact-sha256", digest(reference + ".safetensors"),
        "--sidecar-sha256", digest(reference + ".json"))
    assert code == 0, attached
    assert attached["advisories"] == [{"code": "attachArtifactNote",
                                       "detail": _expected(SUBJECT, A, B, "the study's pinned")}]


def test_agent_create_preview_says_so(tmp_path, capsys):
    root = tmp_path
    reference = _vector(str(root), table_revision=A)
    digest = hashlib.sha256((root / (reference + ".safetensors")).read_bytes()).hexdigest()
    code = client_cli.main(["agent", "create", "steered", "--model", MODEL, "--revision", B,
                            "--vector", reference, "--vector-sha256", digest,
                            "--layer", "2", "--strength", "0.1", "--reason", "a test",
                            "--root", str(root), "--json"])
    preview = json.loads(capsys.readouterr().out)
    assert code == 0, preview
    assert {"code": "agentCreateNote",
            "detail": _expected(f"The vector {reference}", A, B, "the agent's") + "."} \
        in preview["advisories"]


def test_the_shared_sentence_reads_both_keys_and_prefers_the_table():
    assert norm_revision.measurement_revision({}) is None
    assert norm_revision.measurement_revision({"normTable": {"identity": {"revision": A}},
                                               "normBackfill": {"measurementRevision": B}}) == A
    assert norm_revision.measurement_revision({"normBackfill": {"measurementRevision": B}}) == B
    assert norm_revision.measurement_revision({"normTable": "odd", "normBackfill": []}) is None


def test_a_record_with_neither_block_names_the_vector_norms_job_only(tmp_path):
    """A record stamped from a table with no normBackfill block and not a lens
    direction: the backfill repair would name a block it does not have, so
    only the vector-norms job is named."""
    root = str(tmp_path)
    reference = _vector(root, table_revision=A, backfill=False)
    _study(root)
    d = es.attach_artifact(STUDY, CONCEPT, reference, root=root)
    expected = (
        f"{SUBJECT} has residual norms measured on revision {A} of {MODEL}, not on "
        f"the study's pinned revision {B}: its residual-norm denominator, and so every "
        f"strength in norm units, was measured on the other checkpoint. To measure it "
        f"on revision {B}, run the vector-norms job on the vector it came from, before "
        f"its norms were added, with revision {B} and remeasure set, then use the new "
        "artifact. Nothing is refused, and a run is not changed")
    assert es.pinned_artifact_advisories(d, CONCEPT, root) == [expected]
    assert expected in es.freeze_advisories(d, root)
