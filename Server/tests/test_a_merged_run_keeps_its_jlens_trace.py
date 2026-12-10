"""A run merged from shards keeps the J-lens trace its shards wrote.

Each shard of a study that declares a J-lens readout writes one row per
traced response to ``jlens-readout.jsonl``, and each of those responses'
records refers to the file. The merge copied the records and never the rows:
a merged run was marked complete with records pointing at a trace that was
not there, and the rows stayed behind in the shard partials.

The merge now assembles the trace as it assembles the records: the shards'
rows, byte for byte, in shard order. It first holds each shard's rows to that
shard's traced responses, one row each, so a merged run's trace covers its
records or the merge is refused.
"""
import json
import os
import tarfile

import pytest

from steerlab_server.experiment import bundles, resume, sharding
from steerlab_server.jlens import trace

import test_a_merged_runs_methods_say_what_its_shards_ran_under as merged
import test_shards_under_different_environments_are_held_until_accepted as held


def _records(directory):
    with open(os.path.join(directory, "generations.jsonl"), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _rows(directory):
    with open(os.path.join(directory, trace.TRACE_FILENAME), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _bytes(directory, name=trace.TRACE_FILENAME):
    with open(os.path.join(directory, name), "rb") as handle:
        return handle.read()


def _trace_shard(shard):
    """Give every sampled response of a finished shard a trace row, written
    by the trace's own writer, and the reference its record carries. Returns
    how many."""
    records = _records(shard)
    writer = trace.TraceWriter(shard)
    traced = 0
    for record in records:
        if resume.record_kind(record) != resume.KIND_SAMPLED:
            continue
        traced += 1
        writer.write({
            "run": os.path.basename(shard), "condition": record["condition"],
            "promptID": record["promptID"], "promptIndex": record["promptIndex"],
            "sampleIndex": record.get("sampleIndex"), "recordType": "jlensReadout",
            "observations": [{"layer": 0, "step": 0}], "observationCount": 1,
            "traceComplete": True})
        record["jlensReadout"] = {"trace": trace.TRACE_FILENAME, "configHash": "c",
                                  "observations": 1, "complete": True}
    writer.close()
    with open(os.path.join(shard, "generations.jsonl"), "w", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(record) + "\n" for record in records))
    return traced


def _traced(tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    return root, name, shards, sum(_trace_shard(shard) for shard in shards)


def _refused(name, shards, root, saying):
    runs = os.path.join(root, "runs")
    before = sorted(set(os.listdir(runs)) - {".merge-staging"})
    for accepted in (False, True):
        with pytest.raises(sharding.ShardMergeError) as refused:
            sharding.merge_shard_runs(name, shards, root=root,
                                      accept_mixed_environment=accepted)
        assert not isinstance(refused.value, sharding.ShardEnvironmentHeld)
        assert saying in str(refused.value), str(refused.value)
    assert sorted(set(os.listdir(runs)) - {".merge-staging"}) == before


# --- merged -------------------------------------------------------------------------------

def test_the_merged_run_holds_every_shards_rows_in_shard_order(tmp_path, monkeypatch):
    root, name, shards, total = _traced(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root)
    assert _bytes(run) == _bytes(shards[0]) + _bytes(shards[1])
    # The reader a report uses finds them all, and whole.
    summary = trace.read_summary(run)
    assert (summary["traceRows"], summary["complete"]) == (total, True)
    trace.require_complete(summary, expected_rows=total)
    # Each traced response has its row, and a row says which shard made it.
    rows = _rows(run)
    assert [resume.record_key(row) for row in rows] == [
        resume.record_key(record) for record in _records(run)
        if "jlensReadout" in record]
    assert [row["run"] for row in rows] == [
        os.path.basename(shard) for shard in shards
        for record in _records(shard) if "jlensReadout" in record]


def test_a_merge_made_on_an_acceptance_holds_them_too(tmp_path, monkeypatch):
    root, name, shards, total = _traced(tmp_path, monkeypatch)
    merged._edit_substrate(shards[0], gpu="card A")
    merged._edit_substrate(shards[1], gpu="card B")
    held._held(name, shards, root)
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    assert trace.read_summary(run)["traceRows"] == total


def test_a_study_with_no_readout_gets_no_trace(tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root)
    assert not os.path.exists(os.path.join(run, trace.TRACE_FILENAME))
    assert trace.read_summary(run) is None


def test_a_shard_that_traced_nothing_beside_one_that_did(tmp_path, monkeypatch):
    """A study whose readout covers some conditions: one shard's slice may
    hold no traced response at all."""
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    total = _trace_shard(shards[1])
    run = sharding.merge_shard_runs(name, shards, root=root)
    assert _bytes(run) == _bytes(shards[1])
    assert trace.read_summary(run)["traceRows"] == total


def test_the_evidence_bundle_carries_the_trace(tmp_path, monkeypatch):
    root, name, shards, _total = _traced(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root)
    bundle = bundles.package_evidence(run)["bundlePath"]
    with tarfile.open(bundle) as archive:
        names = [os.path.basename(member.name) for member in archive.getmembers()]
    assert trace.TRACE_FILENAME in names


# --- refused ------------------------------------------------------------------------------

def test_a_traced_response_with_no_row_is_not_merged(tmp_path, monkeypatch):
    root, name, shards, _total = _traced(tmp_path, monkeypatch)
    path = os.path.join(shards[1], trace.TRACE_FILENAME)
    kept = _bytes(shards[1]).splitlines(keepends=True)[:-1]
    with open(path, "wb") as handle:
        handle.write(b"".join(kept))
    _refused(name, shards, root,
             "1 traced response(s) of shard 1 have no row in its jlens-readout.jsonl")


def test_a_shard_whose_trace_is_gone_is_not_merged(tmp_path, monkeypatch):
    root, name, shards, _total = _traced(tmp_path, monkeypatch)
    os.remove(os.path.join(shards[0], trace.TRACE_FILENAME))
    count = sum("jlensReadout" in record for record in _records(shards[0]))
    _refused(name, shards, root,
             f"{count} traced response(s) of shard 0 have no row in its jlens-readout.jsonl")


def test_a_row_that_belongs_to_no_traced_response_is_not_merged(tmp_path, monkeypatch):
    root, name, shards, _total = _traced(tmp_path, monkeypatch)
    with open(os.path.join(shards[0], trace.TRACE_FILENAME), "a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "run": "r", "condition": "no-such-condition", "promptID": "p",
            "promptIndex": 0, "sampleIndex": 0, "traceComplete": True}) + "\n")
    _refused(name, shards, root,
             "1 row(s) of shard 0's jlens-readout.jsonl belong to no traced response")


def test_a_row_written_twice_is_not_merged(tmp_path, monkeypatch):
    root, name, shards, _total = _traced(tmp_path, monkeypatch)
    first = _bytes(shards[0]).splitlines(keepends=True)[0]
    with open(os.path.join(shards[0], trace.TRACE_FILENAME), "ab") as handle:
        handle.write(first)
    _refused(name, shards, root, "shard 0's jlens-readout.jsonl holds 2 rows for one response")


def test_a_trace_cut_off_in_a_row_is_not_merged(tmp_path, monkeypatch):
    root, name, shards, _total = _traced(tmp_path, monkeypatch)
    with open(os.path.join(shards[1], trace.TRACE_FILENAME), "ab") as handle:
        handle.write(b'{"run": "r", "condition": "base')
    _refused(name, shards, root, "shard 1's jlens-readout.jsonl is cut off")


@pytest.mark.parametrize("line, saying", [
    (b'[1, 2]\n', "is cut off in a row, or holds a line that is not a row"),
    (b'{"condition": ["a"], "promptIndex": 0, "promptID": "p"}\n',
     "holds a row that names no response"),
    (b'{"condition": "baseline", "promptIndex": 0, "promptID": {"a": 1}}\n',
     "holds a row that names no response"),
])
def test_a_line_that_is_no_row_is_refused_in_so_many_words(tmp_path, monkeypatch, line, saying):
    """And not as a fault of the merge itself."""
    root, name, shards, _total = _traced(tmp_path, monkeypatch)
    with open(os.path.join(shards[0], trace.TRACE_FILENAME), "ab") as handle:
        handle.write(line)
    _refused(name, shards, root, saying)


def test_a_large_shard_is_proved_in_time_that_grows_with_its_size():
    """The check for a traced response with no row took the difference of two
    sets once for every record."""
    import time
    count = 60_000
    records = [{"condition": "baseline", "promptID": f"p{index}", "promptIndex": index,
                "output": "x", "jlensReadout": {"trace": trace.TRACE_FILENAME}}
               for index in range(count)]

    class _Rows:
        torn = False

        def __init__(self, path):
            pass

        def __iter__(self):
            return ((record, b"") for record in records)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sharding.resume_mod, "_CompleteLines", _Rows)
        began = time.monotonic()
        assert sharding._prove_one_trace(
            [{"shardIndex": 0, "_dir": "/nowhere"}], [records]) == ("/nowhere/" + trace.TRACE_FILENAME,)
        assert time.monotonic() - began < 5


def test_a_row_the_run_writes_is_keyed_as_its_record_is(tmp_path):
    """The proof matches rows to records by key. This holds it to what a run
    writes, through the trace's own session, and not to this file's rows."""
    import torch
    from steerlab_server.experiment import generate as gen
    from steerlab_server.jlens import recorder as rec_mod
    from steerlab_server.jlens.readout import ReadoutConfig

    class _Reader:
        def watched_scores(self, h, layer, *, use_jacobian=True):
            return torch.tensor([1.0])

    class _Lens:
        lensID = "L"

        class source:
            tensorSHA256 = "abc"

    class _Condition:
        name = "steered"
        injections = [gen.CellInjection(layer=16, vector=[0.0], alpha=1.5, concept="courage")]

    config = ReadoutConfig(layers=[0], watchlist=[1], logitLensCompanion=False)
    writer = trace.TraceWriter(str(tmp_path))
    session = trace.TraceSession(record=_Lens(), config=config, readout=_Reader(),
                                 writer=writer, run_id="run-1", evidence_tier="testing")
    written = []
    for prompt_index, sample_index in ((0, None), (1, 0), (1, 1)):
        recorder = rec_mod.JLensReadoutRecorder(_Reader(), config, 2)
        recorder.apply(torch.zeros(1, 2, 4), 0, 0)
        record = {"condition": "steered", "promptID": f"p{prompt_index}",
                  "promptIndex": prompt_index, "output": "x"}
        if sample_index is not None:
            record["sampleIndex"] = sample_index
        record["jlensReadout"] = session.record_generation(
            recorder, _Condition(), {"id": f"p{prompt_index}"}, prompt_index, sample_index,
            model=type("M", (), {"revision": "r", "dtype": "bfloat16"})(),
            manifest=type("F", (), {"model_id": "org/model"})(), generated_ids=[7, 8])
        written.append(record)
    session.close(expected_records=3)
    assert [resume.record_key(row) for row in _rows(str(tmp_path))] == [
        resume.record_key(record) for record in written]
    # And the proof takes them.
    assert sharding._prove_one_trace(
        [{"shardIndex": 0, "_dir": str(tmp_path)}], [written]) == (writer.path,)


def test_these_refusals_come_before_anything_is_asked(tmp_path, monkeypatch):
    root, name, shards, _total = _traced(tmp_path, monkeypatch)
    merged._edit_substrate(shards[0], gpu="card A")
    merged._edit_substrate(shards[1], gpu="card B")
    os.remove(os.path.join(shards[1], trace.TRACE_FILENAME))
    _refused(name, shards, root, "have no row in its jlens-readout.jsonl")


# --- a half-written merge -----------------------------------------------------------------

def _half_written(run):
    os.unlink(os.path.join(run, "report.json"))


def test_a_half_written_merge_that_holds_the_trace_is_finished(tmp_path, monkeypatch):
    root, name, shards, total = _traced(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root)
    _half_written(run)
    whole = _bytes(run)
    assert "report.json" in sharding.complete_merged_run(name, run, shards, root=root)
    assert _bytes(run) == whole
    assert trace.read_summary(run)["traceRows"] == total


def test_a_half_written_merge_with_no_trace_is_given_it(tmp_path, monkeypatch):
    """What an earlier release's merge left: the records, and no rows."""
    root, name, shards, total = _traced(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root)
    _half_written(run)
    os.unlink(os.path.join(run, trace.TRACE_FILENAME))
    added = sharding.complete_merged_run(name, run, shards, root=root)
    assert added[-1] == "report.json" and trace.TRACE_FILENAME in added
    assert _bytes(run) == _bytes(shards[0]) + _bytes(shards[1])
    assert trace.read_summary(run)["traceRows"] == total


def test_a_half_written_merge_whose_trace_is_not_the_shards_is_not_finished(
        tmp_path, monkeypatch):
    root, name, shards, _total = _traced(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root)
    _half_written(run)
    with open(os.path.join(run, trace.TRACE_FILENAME), "wb") as handle:
        handle.write(_bytes(shards[1]) + _bytes(shards[0]))
    with pytest.raises(sharding.ShardMergeError,
                       match="jlens-readout.jsonl is not the byte concatenation"):
        sharding.complete_merged_run(name, run, shards, root=root)
    assert not os.path.exists(os.path.join(run, "report.json"))
    # A trace of another length is told apart without reading either.
    with open(os.path.join(run, trace.TRACE_FILENAME), "ab") as handle:
        handle.write(b"{}\n")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sharding, "_sha256_file", lambda path: pytest.fail("read"))
        with pytest.raises(sharding.ShardMergeError, match="is not the byte concatenation"):
            sharding.complete_merged_run(name, run, shards, root=root)


def test_a_half_written_merge_with_a_trace_no_shard_wrote_is_not_finished(
        tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root)
    _half_written(run)
    with open(os.path.join(run, trace.TRACE_FILENAME), "wb") as handle:
        handle.write(b"{}\n")
    with pytest.raises(sharding.ShardMergeError, match="holds a jlens-readout.jsonl"):
        sharding.complete_merged_run(name, run, shards, root=root)
