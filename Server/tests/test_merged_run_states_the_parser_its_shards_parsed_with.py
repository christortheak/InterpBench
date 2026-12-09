"""A merged run's ``report.json`` names the answer parser its shards parsed with.

A study that declares a ``numericParser`` has each answer parsed while it is
generated, by the registry entry the run resolved at its start, and each
shard's ``report.json`` stamps that parser: its name, kind, registry file,
and the registry file's hash. The merge parses nothing. It used to read the
registry again, as the workspace held it when the merge ran, only to write
that stamp. A registry edited after the shards finished then gave the merged
run the hash of a file none of its answers were parsed with, and a registry
removed after the shards finished stopped the merge.

The merge carries the shards' own stamp, refuses a shard set that states two,
and reads no registry.
"""
import json
import os

import pytest

from steerlab_server.experiment import parser_registry, sharding

import test_sharding as study

PARSER = "months"


def _write_registry(root, *, extra=None):
    parsers = {PARSER: {"kind": "number"}}
    parsers.update(extra or {})
    path = parser_registry.registry_path(root)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"schemaVersion": 1, "parsers": parsers}, handle)
    return parser_registry.registry_live_hash(root)


def _report(directory):
    with open(os.path.join(directory, "report.json"), encoding="utf-8") as handle:
        return json.load(handle)


def _edit_report(directory, change):
    report = _report(directory)
    change(report)
    with open(os.path.join(directory, "report.json"), "w",
              encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)


def _shards(tmp_path, monkeypatch, name="parsed"):
    """Two finished shards of a study that declares a registry parser."""
    root = str(tmp_path)
    prompts = study._study_fixture(root, name)
    digest = _write_registry(root)
    study.es.set_numeric_parser(name, PARSER, root)
    directories = []
    for index in range(2):
        study._patch_study_fakes(monkeypatch, study._seed_sensitive_generate())
        directories.append(study.tasks.run(
            name, prompts, root, model_provider=study._fake_model,
            log=lambda *_: None, shard=sharding.ShardSpec(index, 2)))
    stamp = {"name": PARSER, "kind": "number",
             "registryFile": parser_registry.REGISTRY_FILE, "registryHash": digest}
    assert [_report(d)["numericParser"] for d in directories] == [stamp, stamp]
    return root, name, directories, stamp


def test_a_registry_edited_after_the_shards_does_not_restamp_the_merge(
        tmp_path, monkeypatch):
    root, name, shards, stamp = _shards(tmp_path, monkeypatch)
    changed = _write_registry(root, extra={"other": {"kind": "number"}})
    assert changed != stamp["registryHash"]
    merged = sharding.merge_shard_runs(name, shards, root=root)
    assert _report(merged)["numericParser"] == stamp


def test_a_registry_removed_after_the_shards_does_not_stop_the_merge(
        tmp_path, monkeypatch):
    root, name, shards, stamp = _shards(tmp_path, monkeypatch)
    os.remove(parser_registry.registry_path(root))
    merged = sharding.merge_shard_runs(name, shards, root=root)
    assert _report(merged)["numericParser"] == stamp


def test_the_merge_reads_no_registry(tmp_path, monkeypatch):
    root, name, shards, stamp = _shards(tmp_path, monkeypatch)

    def no_read(*_args, **_kwargs):
        raise AssertionError("the merge read the parser registry")

    for reader in ("resolve", "parser_spec", "load_registry", "registry_live_hash"):
        monkeypatch.setattr(parser_registry, reader, no_read)
    merged = sharding.merge_shard_runs(name, shards, root=root)
    assert _report(merged)["numericParser"] == stamp


def test_shards_parsed_under_two_registries_are_not_merged(tmp_path, monkeypatch):
    root, name, shards, stamp = _shards(tmp_path, monkeypatch)
    _edit_report(shards[1], lambda report: report["numericParser"].update(
        registryHash="f" * 64))
    with pytest.raises(sharding.ShardMergeRefusal) as refusal:
        sharding.merge_shard_runs(name, shards, root=root)
    def shown(digest):
        return json.dumps(dict(stamp, registryHash=digest), sort_keys=True,
                          separators=(",", ":"))

    assert str(refusal.value) == (
        f"shard merge refused: the shards of '{name}' do not state one answer "
        f"parser: shard(s) 0 recorded {shown(stamp['registryHash'])}, but "
        f"shard(s) 1 recorded {shown('f' * 64)} (report.json numericParser). "
        "A merged run states one, and merging would describe as one run what "
        "ran as two; the shard partials are untouched")
    assert refusal.value.repair_action == (
        f"steerlab-server study submit {name} --verb run --executor slurm "
        "--parallel 2  (a fresh fan-out whose shards all run under one answer "
        "parser; do not merge these partials)")
    # Refused before anything was written: no merged run, no staging left.
    runs = sorted(os.listdir(os.path.join(root, "runs")))
    assert [entry for entry in runs if not entry.startswith(".")] == sorted(
        os.path.basename(directory) for directory in shards)
    assert study._staging_entries(root) == []


def test_shards_parsed_by_two_named_parsers_are_not_merged(tmp_path, monkeypatch):
    root, name, shards, _ = _shards(tmp_path, monkeypatch)
    _edit_report(shards[0], lambda report: report["numericParser"].update(
        name="other"))
    with pytest.raises(sharding.ShardMergeRefusal, match="answer parser"):
        sharding.merge_shard_runs(name, shards, root=root)


@pytest.mark.parametrize("without", [0, 1])
def test_a_stamp_one_shard_does_not_state_is_not_stated_for_the_run(
        tmp_path, monkeypatch, without):
    root, name, shards, _ = _shards(tmp_path, monkeypatch)
    _edit_report(shards[without], lambda report: report.pop("numericParser"))
    merged = sharding.merge_shard_runs(name, shards, root=root)
    assert "numericParser" not in _report(merged)


def test_a_study_that_declares_no_parser_merges_with_no_stamp(tmp_path, monkeypatch):
    root = str(tmp_path)
    prompts = study._study_fixture(root, "plain")
    shards = study._run_shards(root, "plain", prompts, monkeypatch, count=2)
    assert all("numericParser" not in _report(d) for d in shards)
    merged = sharding.merge_shard_runs("plain", shards, root=root)
    assert "numericParser" not in _report(merged)


def test_the_merged_records_are_the_shards_own_parses(tmp_path, monkeypatch):
    """Nothing is parsed again: every merged record is a shard's, byte for
    byte, whatever the registry says by then."""
    root, name, shards, _ = _shards(tmp_path, monkeypatch)
    lines = []
    for directory in shards:
        with open(os.path.join(directory, "generations.jsonl"),
                  encoding="utf-8") as handle:
            lines += [line for line in handle if line.strip()]
    _write_registry(root, extra={PARSER: {"kind": "number", "percent": "refuse"}})
    merged = sharding.merge_shard_runs(name, shards, root=root)
    with open(os.path.join(merged, "generations.jsonl"), encoding="utf-8") as handle:
        assert sorted(line for line in handle if line.strip()) == sorted(lines)


def test_a_shard_report_that_cannot_be_read_states_no_stamp(tmp_path, monkeypatch):
    root, name, shards, _ = _shards(tmp_path, monkeypatch)
    with open(os.path.join(shards[1], "report.json"), "w", encoding="utf-8") as handle:
        handle.write("{")
    merged = sharding.merge_shard_runs(name, shards, root=root)
    assert "numericParser" not in _report(merged)


def test_a_half_written_merge_is_finished_with_the_shards_stamp(tmp_path, monkeypatch):
    """The in-place completion of a merge that lost its report rebuilds it
    from the shards too, whatever the registry says by then."""
    root, name, shards, stamp = _shards(tmp_path, monkeypatch)
    merged = sharding.merge_shard_runs(name, shards, root=root)
    whole = _report(merged)
    os.unlink(os.path.join(merged, "report.json"))
    _write_registry(root, extra={"other": {"kind": "number"}})
    assert sharding.complete_merged_run(name, merged, shards, root=root) == [
        "report.json"]
    assert _report(merged) == whole
    assert whole["numericParser"] == stamp
