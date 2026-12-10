"""A split run made with the memory diagnostic on can be merged.

``STEERLAB_MEMORY_DIAGNOSTIC`` makes a run append one line per record to
``memory-diagnostic.jsonl`` in its own directory: that process's host
memory, its device memory, and its counters, each measured from that
process's start. Every shard of a fan-out writes its own, and no two are
alike. The merge took the file for a shared one, which must be the same
bytes in every shard, and refused every such run as "cross-shard
nondeterminism".

The file is a shard's own, like its device-memory readings: it stays in the
shard's partial and is neither compared nor carried into the merged run.
"""
import json
import os

import pytest

from steerlab_server import memory_diagnostic
from steerlab_server.experiment import sharding

import test_a_merged_runs_methods_say_what_its_shards_ran_under as merged


def _lines(directory):
    with open(os.path.join(directory, memory_diagnostic.FILENAME), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_shards_that_ran_with_the_diagnostic_on_are_merged(tmp_path, monkeypatch):
    """Through the diagnostic's own writer: the shards run with it armed."""
    monkeypatch.setenv(memory_diagnostic.ENV_VAR, "1")
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    written = [_lines(shard) for shard in shards]
    assert all(written), "each shard wrote its own diagnostic"
    before = [open(os.path.join(shard, memory_diagnostic.FILENAME), "rb").read()
              for shard in shards]
    assert before[0] != before[1]

    run = sharding.merge_shard_runs(name, shards, root=root)

    assert os.path.isfile(os.path.join(run, "report.json"))
    # A shard's readings are that process's own: the merged run, which no
    # one process made, carries none, and the partials keep theirs.
    assert not os.path.exists(os.path.join(run, memory_diagnostic.FILENAME))
    assert [open(os.path.join(shard, memory_diagnostic.FILENAME), "rb").read()
            for shard in shards] == before


@pytest.mark.parametrize("armed", [0, 1])
def test_one_shard_alone_with_the_diagnostic_on_is_merged(tmp_path, monkeypatch, armed):
    """A shard that was continued, or submitted again, with it switched on."""
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    with open(os.path.join(shards[armed], memory_diagnostic.FILENAME), "w",
              encoding="utf-8") as handle:
        handle.write(json.dumps({"schemaVersion": 2, "hostRSSBytes": 1}) + "\n")
    run = sharding.merge_shard_runs(name, shards, root=root)
    assert not os.path.exists(os.path.join(run, memory_diagnostic.FILENAME))


def test_a_half_written_merge_of_such_shards_is_finished(tmp_path, monkeypatch):
    monkeypatch.setenv(memory_diagnostic.ENV_VAR, "1")
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root)
    os.unlink(os.path.join(run, "report.json"))
    assert sharding.complete_merged_run(name, run, shards, root=root) == ["report.json"]
    assert not os.path.exists(os.path.join(run, memory_diagnostic.FILENAME))
