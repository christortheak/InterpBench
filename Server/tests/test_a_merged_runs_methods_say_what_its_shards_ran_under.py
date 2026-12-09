"""A merged run's methods say what software made its observations.

A run's ``config.json`` stamps the engine build, the platform, and the Python
libraries of the process that wrote it. For a run merged from shards that
process is the merge, which generates nothing: it runs on the controller, and
may be another build on another machine with other libraries. The exported
methods printed those three as "Software that made the run", the back end's
platform, and "Libraries the run used".

The merge now carries what its shards stated into ``notes.shardSoftware`` of
the merged ``config.json`` and refuses nothing over it: shards whose stamps
name different software are recorded as mixed, shard by shard. That is not
every difference. Each shard of a study's run also writes ``substrate.json``
(Python, torch, transformers, the platform, the card), and a merge has always
held those files to one and refused shards that differ there; that rule is
unchanged. So what can be mixed in such a run is what that file does not
hold: the engine build and the other libraries. A panel's shards write no
``substrate.json``, and theirs can be mixed in any of it. The top-level fields keep their meaning
(the process that wrote the file). Both exported
renderings, ``methods.md`` and ``report.html``, say what the shards ran
under, say separately what merged them, and say that a run merged by an
earlier release did not record the first.

The second half of the file is the in-place completion of a half-written
merge, which used to mark complete a ``config.json`` whose stamp the shards
contradict.
"""
import json
import os
import re

import pytest

from steerlab_server.client import results_export
from steerlab_server.experiment import run_config, sharding

import test_merged_run_states_what_its_shards_ran_under as ran
import test_sharding as study

MERGER_ONLY = ("this run was merged from shards by a release that recorded only "
               "the software that merged them")
MERGED_BY = (
    "- Software that merged the shards: `merger-build`, on platform "
    "`macOS-arm64`, with Python 3.12.0, torch 2.10.0, transformers 4.50.0, "
    "numpy 2.0.0, scipy 1.14.0. The merge assembled the shards' records and "
    "generated none of them.")
MIXED = (
    "- Mixed software: the shards of this run did not all run under the same "
    "software. Results made under different software or library versions can "
    "differ in their numbers. Say so wherever these results are reported.")


def _environment(torch, **more):
    return {"python": "3.12.0", "implementation": "cpython",
            "packages": {"torch": torch, "transformers": "4.50.0",
                         "numpy": "2.0.0", "scipy": "1.14.0", "peft": "0.11.0",
                         **more}}


def _software(monkeypatch, build, platform, torch):
    """What the process that writes the next ``config.json`` runs under."""
    monkeypatch.setattr(run_config, "engine_version", lambda: build)
    monkeypatch.setattr(run_config, "run_platform", lambda: platform)
    monkeypatch.setattr(run_config, "python_environment",
                        lambda: _environment(torch))


def _shards(tmp_path, monkeypatch):
    """Two shards made by one build, with the merger's software then in force."""
    _software(monkeypatch, "worker-build", "linux-x86_64", "2.8.0")
    root, name, shards = ran._study_shards(tmp_path, monkeypatch)
    _software(monkeypatch, "merger-build", "macOS-arm64", "2.10.0")
    return root, name, shards


def _exported(root, name, run):
    """``(the Methods lines, the results page's facts, what is not available)``."""
    result = results_export.export_results(root, name, run=os.path.basename(run))
    directory = result["exportDirectory"]
    with open(os.path.join(directory, "methods.md"), encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    with open(os.path.join(directory, "report.html"), encoding="utf-8") as handle:
        page = handle.read()
    facts = {
        term: re.sub(r"<[^>]+>", "", definition).replace("&#x27;", "'")
        for term, definition in re.findall(r"<dt>(.*?)</dt>\s*<dd>(.*?)</dd>", page, re.S)}
    return lines, facts, result["notAvailable"]


def _line(lines, label):
    found = [line for line in lines if line.startswith(f"- {label}:")]
    assert len(found) <= 1, found
    return found[0] if found else None


def _plain(line):
    """A Methods line as the page prints the same fact: no label, no marks."""
    return line.split(": ", 1)[1].replace("`", "").replace("**", "")


def _same_on_the_page(lines, facts, *labels):
    for label in labels:
        assert facts[label] == _plain(_line(lines, label)), label


# --- what the merge records ------------------------------------------------------


def test_the_merge_records_what_its_shards_ran_under(tmp_path, monkeypatch):
    root, name, shards = _shards(tmp_path, monkeypatch)
    assert [ran._config(d)["appVersion"] for d in shards] == ["worker-build"] * 2
    config = ran._config(sharding.merge_shard_runs(name, shards, root=root))
    assert config["notes"]["shardSoftware"] == {
        "appVersion": "worker-build", "platform": "linux-x86_64",
        "pythonEnvironment": _environment("2.8.0")}
    # The top-level stamp is still the process that wrote the file.
    assert config["appVersion"] == "merger-build"
    assert config["platform"] == "macOS-arm64"
    assert config["pythonEnvironment"] == _environment("2.10.0")
    assert sorted(config) == sorted(run_config.RUN_CONFIG_KEYS)


def test_shards_under_different_software_are_merged_and_recorded_as_mixed(
        tmp_path, monkeypatch):
    """Recorded, not refused: the compute is spent and the researcher cannot
    undo an upgrade between two jobs. Each shard's value is kept."""
    root, name, shards = _shards(tmp_path, monkeypatch)

    def another_build(config):
        config["appVersion"] = "worker-build-2"
        config["pythonEnvironment"] = _environment("2.8.0", numpy="2.1.0")
    ran._edit_config(shards[1], another_build)
    config = ran._config(sharding.merge_shard_runs(name, shards, root=root))
    assert config["notes"]["shardSoftware"] == {
        "appVersion": None, "platform": "linux-x86_64", "pythonEnvironment": None,
        "mixed": {
            "appVersion": [{"shards": [0], "value": "worker-build"},
                           {"shards": [1], "value": "worker-build-2"}],
            "pythonEnvironment": [
                {"shards": [0], "value": _environment("2.8.0")},
                {"shards": [1], "value": _environment("2.8.0", numpy="2.1.0")}]}}


def test_a_panels_shards_write_no_environment_file_so_theirs_can_be_mixed_in_torch(
        tmp_path, monkeypatch):
    """Nothing holds a panel's shards to one torch: recorded, as the rest is."""
    _software(monkeypatch, "worker-build", "linux-x86_64", "2.8.0")
    target, shards = ran._panel_shards(tmp_path, monkeypatch)
    root, name = str(target), "panel"
    assert not any(os.path.exists(os.path.join(shard, "substrate.json"))
                   for shard in shards)
    ran._edit_config(shards[1], lambda config: config.update(
        platform="linux-aarch64", pythonEnvironment=_environment("2.9.0")))
    block = ran._config(sharding.merge_shard_runs(name, shards, root=root))[
        "notes"]["shardSoftware"]
    assert block["platform"] is None and block["pythonEnvironment"] is None
    assert sorted(block["mixed"]) == ["platform", "pythonEnvironment"]


def _edit_substrate(directory, **change):
    path = os.path.join(directory, "substrate.json")
    with open(path, encoding="utf-8") as handle:
        substrate = json.load(handle)
    substrate.update(change)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(substrate, handle, indent=2, sort_keys=True)


@pytest.mark.parametrize("field, value", [
    ("torch", "2.9.0"), ("transformers", "4.51.0"), ("python", "3.12.9"),
    ("platform", "Linux-6.1-x86_64"), ("gpu", "another card")])
def test_shards_whose_environment_files_differ_are_refused_as_they_were(
        tmp_path, monkeypatch, field, value):
    """Not new and not changed: ``substrate.json`` is one of the files a merge
    holds to one across shards. So the mix a merged run can record is of what
    that file does not hold."""
    root, name, shards = _shards(tmp_path, monkeypatch)
    _edit_substrate(shards[1], **{field: value})
    with pytest.raises(sharding.ShardMergeError,
                       match=f"'substrate.json' differs between shard 0 and "
                             f"shard 1 in {field}"):
        sharding.merge_shard_runs(name, shards, root=root)


def test_a_shard_that_states_none_is_recorded_as_stating_none(tmp_path, monkeypatch):
    """A shard from before a field was stamped is not taken to agree."""
    root, name, shards = _shards(tmp_path, monkeypatch)
    ran._edit_config(shards[0], lambda config: config.pop("pythonEnvironment"))
    ran._edit_config(shards[1], lambda config: config.update(platform=None))
    block = ran._config(sharding.merge_shard_runs(name, shards, root=root))[
        "notes"]["shardSoftware"]
    assert block["appVersion"] == "worker-build"
    assert block["platform"] is None and block["pythonEnvironment"] is None
    assert block["mixed"] == {
        "platform": [{"shards": [0], "value": "linux-x86_64"},
                     {"shards": [1], "value": None}],
        "pythonEnvironment": [{"shards": [0], "value": None},
                              {"shards": [1], "value": _environment("2.8.0")}]}


def test_shards_that_state_nothing_leave_three_nulls(tmp_path, monkeypatch):
    root, name, shards = _shards(tmp_path, monkeypatch)
    for shard in shards:
        ran._edit_config(shard, lambda config: [
            config.pop(key) for key in ("appVersion", "platform", "pythonEnvironment")])
    block = ran._config(sharding.merge_shard_runs(name, shards, root=root))[
        "notes"]["shardSoftware"]
    assert block == {"appVersion": None, "platform": None, "pythonEnvironment": None}


# --- what the methods say --------------------------------------------------------


def test_the_methods_name_the_software_the_shards_ran_under(tmp_path, monkeypatch):
    """They used to print the merger's build, platform, and libraries as the
    run's."""
    root, name, shards = _shards(tmp_path, monkeypatch)
    merged = sharding.merge_shard_runs(name, shards, root=root)
    lines, facts, missing = _exported(root, name, merged)
    assert _line(lines, "Software that made the run") == (
        "- Software that made the run: `worker-build`")
    assert _line(lines, "Back end").endswith("platform `linux-x86_64`")
    assert _line(lines, "Libraries the run used") == (
        "- Libraries the run used: Python 3.12.0, torch 2.8.0, transformers "
        "4.50.0, numpy 2.0.0, scipy 1.14.0")
    assert _line(lines, "Software that merged the shards") == MERGED_BY
    assert _line(lines, "Mixed software") is None
    assert not [line for line in lines if "merger-build" in line
                and line != MERGED_BY]
    _same_on_the_page(lines, facts, "Software that made the run", "Back end",
                      "Libraries the run used", "Software that merged the shards")
    assert "Mixed software" not in facts
    assert not [entry for entry in missing if "software" in entry["what"]]


def test_the_methods_say_which_shards_ran_under_what(tmp_path, monkeypatch):
    root, name, shards = _shards(tmp_path, monkeypatch)

    def another_build(config):
        config.update(appVersion="worker-build-2",
                      pythonEnvironment=_environment("2.8.0", numpy="2.1.0"))
    ran._edit_config(shards[1], another_build)
    merged = sharding.merge_shard_runs(name, shards, root=root)
    lines, facts, _ = _exported(root, name, merged)
    assert _line(lines, "Software that made the run") == (
        "- Software that made the run: **mixed across shards**: `worker-build` "
        "(shard 0); `worker-build-2` (shard 1)")
    assert _line(lines, "Back end").endswith("platform `linux-x86_64`")
    assert _line(lines, "Libraries the run used") == (
        "- Libraries the run used: **mixed across shards**: Python 3.12.0, "
        "torch 2.8.0, transformers 4.50.0, numpy 2.0.0, scipy 1.14.0 (shard 0); "
        "Python 3.12.0, torch 2.8.0, transformers 4.50.0, numpy 2.1.0, scipy "
        "1.14.0 (shard 1)")
    assert _line(lines, "Mixed software") == MIXED
    assert _line(lines, "Software that merged the shards") == MERGED_BY
    _same_on_the_page(lines, facts, "Software that made the run", "Back end",
                      "Libraries the run used", "Mixed software",
                      "Software that merged the shards")


def test_a_library_the_methods_do_not_usually_name_is_named_when_it_differs(
        tmp_path, monkeypatch):
    """Otherwise two shards would be called mixed and shown alike."""
    root, name, shards = _shards(tmp_path, monkeypatch)
    ran._edit_config(shards[1], lambda config: config.update(
        pythonEnvironment=_environment("2.8.0", peft="0.12.0")))
    merged = sharding.merge_shard_runs(name, shards, root=root)
    lines, _, _ = _exported(root, name, merged)
    assert _line(lines, "Libraries the run used") == (
        "- Libraries the run used: **mixed across shards**: Python 3.12.0, "
        "torch 2.8.0, transformers 4.50.0, numpy 2.0.0, scipy 1.14.0, peft "
        "0.11.0 (shard 0); Python 3.12.0, torch 2.8.0, transformers 4.50.0, "
        "numpy 2.0.0, scipy 1.14.0, peft 0.12.0 (shard 1)")
    assert _line(lines, "Mixed software") == MIXED


def test_a_shard_that_recorded_none_is_shown_as_not_recorded(tmp_path, monkeypatch):
    root, name, shards = _shards(tmp_path, monkeypatch)
    ran._edit_config(shards[1], lambda config: config.pop("appVersion"))
    merged = sharding.merge_shard_runs(name, shards, root=root)
    lines, facts, _ = _exported(root, name, merged)
    assert _line(lines, "Software that made the run") == (
        "- Software that made the run: **mixed across shards**: `worker-build` "
        "(shard 0); not recorded (shard 1)")
    _same_on_the_page(lines, facts, "Software that made the run")


def test_shards_are_counted_in_words(tmp_path):
    assert results_export.shards_phrase([1]) == "shard 1"
    assert results_export.shards_phrase([0, 2]) == "shards 0 and 2"
    assert results_export.shards_phrase([0, 1, 3]) == "shards 0, 1, and 3"


def test_a_run_merged_by_an_earlier_release_says_its_shards_software_is_not_recorded(
        tmp_path, monkeypatch):
    """Such a run's stamp holds the merger's software alone. Its
    ``substrate.json`` is its shards' own, which the merge held to one: the
    platform, Python, torch, and transformers are read from there. The engine
    build and the other libraries are said to be not available."""
    root, name, shards = _shards(tmp_path, monkeypatch)
    merged = sharding.merge_shard_runs(name, shards, root=root)
    ran._edit_config(merged, lambda config: config["notes"].pop("shardSoftware"))
    with open(os.path.join(merged, "substrate.json"), encoding="utf-8") as handle:
        substrate = json.load(handle)
    lines, facts, missing = _exported(root, name, merged)
    assert _line(lines, "Software that made the run") == (
        f"- Software that made the run: not available ({MERGER_ONLY})")
    assert _line(lines, "Back end").endswith(f"platform `{substrate['platform']}`")
    assert _line(lines, "Libraries the run used") == (
        f"- Libraries the run used: Python {substrate['python']}, torch "
        f"{substrate['torch']}, transformers {substrate['transformers']}, as its "
        "shards recorded them in `substrate.json`. Other libraries: not "
        f"available ({MERGER_ONLY})")
    assert _line(lines, "Software that merged the shards") == MERGED_BY
    assert _line(lines, "Mixed software") is None
    _same_on_the_page(lines, facts, "Software that made the run", "Back end",
                      "Libraries the run used", "Software that merged the shards")
    assert [entry["what"] for entry in missing if entry["why"] == MERGER_ONLY] == [
        "the software that made the run", "the versions of the run's other libraries"]


def test_an_earlier_merge_with_no_environment_file_says_none_of_it_is_recorded(
        tmp_path, monkeypatch):
    root, name, shards = _shards(tmp_path, monkeypatch)
    merged = sharding.merge_shard_runs(name, shards, root=root)
    ran._edit_config(merged, lambda config: config["notes"].pop("shardSoftware"))
    os.unlink(os.path.join(merged, "substrate.json"))
    lines, facts, missing = _exported(root, name, merged)
    assert _line(lines, "Software that made the run") == (
        f"- Software that made the run: not available ({MERGER_ONLY})")
    assert _line(lines, "Back end").endswith(
        f"platform not available ({MERGER_ONLY})")
    assert _line(lines, "Libraries the run used") == (
        f"- Libraries the run used: not available ({MERGER_ONLY})")
    _same_on_the_page(lines, facts, "Software that made the run", "Back end",
                      "Libraries the run used")
    assert [entry["what"] for entry in missing if entry["why"] == MERGER_ONLY] == [
        "the platform the run was made on", "the software that made the run",
        "the libraries the run used"]


def test_a_merged_runs_stamp_time_is_called_the_time_of_the_merge(
        tmp_path, monkeypatch):
    """The stamp's ``createdAt`` is when the merge wrote it, after every shard
    had finished. It was printed as "Run started"."""
    root, name, shards = _shards(tmp_path, monkeypatch)
    merged = sharding.merge_shard_runs(name, shards, root=root)
    lines, facts, _ = _exported(root, name, merged)
    at = ran._config(merged)["createdAt"]
    assert _line(lines, "Run started") is None and "Run started" not in facts
    assert _line(lines, "Shards merged") == f"- Shards merged: {at}"
    assert facts["Shards merged"] == at


UNREADABLE = "the run's record of what its shards ran under cannot be read"


@pytest.mark.parametrize("block, made", [
    ({"mixed": 3}, ("unrecorded", results_export.NO_SHARD_RECORDED_IT)),
    ({"mixed": {"appVersion": 3}}, ("unrecorded", results_export.NO_SHARD_RECORDED_IT)),
    ({"mixed": {"appVersion": [3, {"value": "x", "shards": 3}]}},
     ("unrecorded", UNREADABLE)),
    ({"mixed": {"appVersion": [{"value": "x", "shards": [True, 1, "2"]},
                               {"value": 5, "shards": []}]}},
     ("mixed", [("x", [1]), (None, [])])),
    ({"appVersion": 5}, ("unrecorded", results_export.NO_SHARD_RECORDED_IT))])
def test_a_malformed_record_of_the_shards_software_does_not_stop_the_export(block, made):
    software = results_export.run_software({"notes": {"shardSoftware": block}}, {})
    assert software["appVersion"] == made
    phrases = results_export.software_phrases(
        software, code=lambda value: f"`{value}`", strong=lambda text: text,
        join=lambda *parts, sep="": sep.join(str(part) for part in parts),
        unavailable=lambda what, why: f"not available ({why})")
    assert phrases["made"] == (
        "mixed across shards: `x` (shard 1); not recorded (shards not recorded)"
        if made[0] == "mixed" else f"not available ({made[1]})")


def _markdown(software):
    return results_export.software_phrases(
        software, code=lambda value: f"`{value}`", strong=lambda text: f"**{text}**",
        join=lambda *parts, sep="": sep.join(str(part) for part in parts),
        unavailable=lambda what, why: f"not available ({why})")


@pytest.mark.parametrize("config, report, substrate", [
    ({"notes": 3}, [1], "x"), ({}, {"sharded": {}}, [1]), ({}, {"sharded": {}}, {"platform": 3}),
    ({"notes": {"shardSoftware": {"mixed": {"pythonEnvironment": [
        {"value": {"packages": 3}, "shards": [0]}, {"value": 3, "shards": [1]}]}}}}, None, None)])
def test_no_shape_of_the_documents_stops_the_export(config, report, substrate):
    _markdown(results_export.run_software(config, report, substrate))


def test_a_merged_run_with_no_stamp_is_not_said_to_be_an_earlier_releases(tmp_path):
    software = results_export.run_software({}, {"sharded": {}}, {"platform": "Linux-6"})
    why = "this merged run has no readable config.json stamp"
    assert software["appVersion"] == ("unrecorded", why)
    assert software["platform"] == ("one", "Linux-6")
    assert results_export.merged_without_a_shard_record({}, {"sharded": {}})
    assert not results_export.merged_without_a_shard_record({}, {})


def test_what_the_stamp_holds_is_escaped_on_the_page(tmp_path, monkeypatch):
    root, name, shards = _shards(tmp_path, monkeypatch)
    merged = sharding.merge_shard_runs(name, shards, root=root)
    ran._edit_config(merged, lambda config: config["notes"]["shardSoftware"].update(
        appVersion="v<b>&", platform="p<i>&"))
    result = results_export.export_results(root, name, run=os.path.basename(merged))
    with open(os.path.join(result["exportDirectory"], "report.html"),
              encoding="utf-8") as handle:
        page = handle.read()
    assert "v&lt;b&gt;&amp;" in page and "p&lt;i&gt;&amp;" in page
    assert "v<b>" not in page and "p<i>" not in page


def test_one_jobs_stamp_is_printed_as_it_always_was():
    """Whatever its type: only a merged run's stamp is read differently."""
    software = results_export.run_software({"appVersion": 5, "platform": 7}, {})
    assert software["appVersion"] == ("one", 5) and software["platform"] == ("one", 7)
    printed = _markdown(software)
    assert (printed["made"], printed["platform"], printed["libraries"]) == ("`5`", "`7`", None)
    assert software["pythonEnvironment"] == ("absent", None)
    assert results_export.run_software({}, {})["appVersion"] == ("absent", None)


def test_shards_that_recorded_nothing_are_said_to_have_recorded_nothing(
        tmp_path, monkeypatch):
    root, name, shards = _shards(tmp_path, monkeypatch)
    for shard in shards:
        ran._edit_config(shard, lambda config: [
            config.pop(key) for key in ("appVersion", "platform", "pythonEnvironment")])
    merged = sharding.merge_shard_runs(name, shards, root=root)
    lines, _, _ = _exported(root, name, merged)
    assert _line(lines, "Software that made the run") == (
        "- Software that made the run: not available (no shard of this merged "
        "run recorded it)")
    assert _line(lines, "Software that merged the shards") == MERGED_BY


def test_a_run_made_in_one_job_reads_as_it_did(tmp_path, monkeypatch):
    """The control: one job's stamp is the software that made it."""
    _software(monkeypatch, "one-build", "linux-x86_64", "2.8.0")
    root = str(tmp_path)
    prompts = study._study_fixture(root, "single")
    study._patch_study_fakes(monkeypatch, study._seed_sensitive_generate())
    run = study.tasks.run("single", prompts, root,
                          model_provider=ran._half_precision_model,
                          log=lambda *_: None)
    assert "shardSoftware" not in ran._config(run)["notes"]
    _software(monkeypatch, "exporting-build", "macOS-arm64", "2.10.0")
    lines, facts, _ = _exported(root, "single", run)
    assert _line(lines, "Software that made the run") == (
        "- Software that made the run: `one-build`")
    assert _line(lines, "Back end").endswith("platform `linux-x86_64`")
    assert _line(lines, "Libraries the run used") == (
        "- Libraries the run used: Python 3.12.0, torch 2.8.0, transformers "
        "4.50.0, numpy 2.0.0, scipy 1.14.0")
    assert _line(lines, "Software that merged the shards") is None
    assert "Software that merged the shards" not in facts
    assert _line(lines, "Run started") == (
        f"- Run started: {ran._config(run)['createdAt']}")
    assert _line(lines, "Shards merged") is None
    _same_on_the_page(lines, facts, "Software that made the run", "Back end",
                      "Libraries the run used")
    # Its substrate.json is not read, so its list of files read is as it was.
    assert os.path.isfile(os.path.join(run, "substrate.json"))
    assert "substrate.json" not in _files_read(root, "single", run)


def _files_read(root, name, run):
    stored = results_export.read_results(root, name, run=os.path.basename(run))
    return {os.path.basename(entry["path"]) for entry in stored["sources"]}


def test_a_merged_runs_environment_file_is_read_only_for_an_earlier_merge(
        tmp_path, monkeypatch):
    root, name, shards = _shards(tmp_path, monkeypatch)
    merged = sharding.merge_shard_runs(name, shards, root=root)
    assert "substrate.json" not in _files_read(root, name, merged)
    ran._edit_config(merged, lambda config: config["notes"].pop("shardSoftware"))
    assert "substrate.json" in _files_read(root, name, merged)


# --- finishing a half-written merge ----------------------------------------------
#
# ``complete_merged_run`` adds the files a merged directory lacks, ``report.json``
# (the completion marker) last. It proved the shard set and the record bytes,
# and compared the derived files it rebuilds; the ``config.json`` already in the
# directory was not among them.


def _half_written(merged, change=None):
    """The merged directory as an interrupted merge left it: no report, and
    ``change`` applied to its stamp (as an earlier release's merge wrote it)."""
    os.unlink(os.path.join(merged, "report.json"))
    if change is not None:
        ran._edit_config(merged, change)
    with open(os.path.join(merged, "config.json"), "rb") as handle:
        return handle.read()


def _refused(name, merged, shards, root, stamp):
    with pytest.raises(sharding.ShardMergeError) as refused:
        sharding.complete_merged_run(name, merged, shards, root=str(root))
    # Not marked complete, and the stamp is as it was.
    assert not os.path.exists(os.path.join(merged, "report.json"))
    with open(os.path.join(merged, "config.json"), "rb") as handle:
        assert handle.read() == stamp
    assert study._staging_entries(str(root)) == []
    assert "merge the shard partials afresh" in str(refused.value)
    return str(refused.value)


def test_a_half_written_merge_whose_stamp_its_shards_contradict_is_not_finished(
        tmp_path, monkeypatch):
    """An earlier release's merge asked the workspace for the seed policy. Both
    shards say ``derivedSHA256``; the directory says ``manifestSeeds``, and the
    completion used to return ``["report.json"]`` over it."""
    target, shards = ran._panel_shards(tmp_path, monkeypatch)
    assert [ran._config(d)["seedPolicy"] for d in shards] == ["derivedSHA256"] * 2
    merged = ran._merge(target, shards)
    stamp = _half_written(merged, lambda config: config.update(
        seedPolicy="manifestSeeds"))
    said = _refused("panel", merged, shards, target, stamp)
    assert said.startswith(
        f"merge completion refused: {merged} states seedPolicy "
        '"manifestSeeds" in its config.json, but its shards ran under '
        '"derivedSHA256"')


def test_a_contradicted_precision_is_refused_by_name(tmp_path, monkeypatch):
    root, name, shards = ran._study_shards(tmp_path, monkeypatch)
    merged = sharding.merge_shard_runs(name, shards, root=root)
    stamp = _half_written(merged, lambda config: config.update(dtype="float32"))
    said = _refused(name, merged, shards, root, stamp)
    assert 'states dtype "float32" in its config.json' in said
    assert 'its shards ran under "bfloat16"' in said


def test_a_contradicted_reading_of_the_chat_template_is_refused_by_name(
        tmp_path, monkeypatch):
    target, shards = ran._panel_shards(tmp_path, monkeypatch)
    merged = ran._merge(target, shards)
    stated = ran._config(merged)["notes"]["modelCapabilities"]["thinkingSwitch"]
    stamp = _half_written(merged, lambda config: config["notes"][
        "modelCapabilities"].update(thinkingSwitch="another"))
    said = _refused("panel", merged, shards, target, stamp)
    assert ('states notes.modelCapabilities.thinkingSwitch "another" in its '
            "config.json") in said
    assert f"its shards ran under {json.dumps(stated)}" in said


def test_a_contradicted_record_of_the_shards_software_is_refused_by_name(
        tmp_path, monkeypatch):
    root, name, shards = _shards(tmp_path, monkeypatch)
    merged = sharding.merge_shard_runs(name, shards, root=root)
    stamp = _half_written(merged, lambda config: config["notes"][
        "shardSoftware"].update(appVersion="some-other-build"))
    said = _refused(name, merged, shards, root, stamp)
    assert "states notes.shardSoftware" in said
    assert '"appVersion": "some-other-build"' in said.split("but its shards")[0]
    assert '"appVersion": "worker-build"' in said.split("but its shards")[1]


def test_a_directory_with_no_readable_stamp_is_finished_and_said_so(
        tmp_path, monkeypatch):
    """There is nothing to hold to the shards. That was so before, and silent."""
    root, name, shards = _shards(tmp_path, monkeypatch)
    merged = sharding.merge_shard_runs(name, shards, root=root)
    _half_written(merged)
    with open(os.path.join(merged, "config.json"), "w", encoding="utf-8") as handle:
        handle.write("{")
    said = []
    assert sharding.complete_merged_run(name, merged, shards, root=root,
                                        log=said.append) == ["report.json"]
    assert said[0] == (
        f"merge completion: {os.path.basename(merged)} has no readable "
        "config.json, so its stamp was not compared with its shards")


def test_an_empty_value_in_the_stamp_states_nothing(tmp_path, monkeypatch):
    root, name, shards = _shards(tmp_path, monkeypatch)
    merged = sharding.merge_shard_runs(name, shards, root=root)
    _half_written(merged, lambda config: config.update(dtype=""))
    said = []
    assert sharding.complete_merged_run(name, merged, shards, root=root,
                                        log=said.append) == ["report.json"]
    assert 'dtype (the shards state "bfloat16")' in said[0]


def test_a_stamp_from_before_a_field_was_carried_is_finished_and_said_so(
        tmp_path, monkeypatch):
    """A missing field is not a contradiction. The directory is finished, its
    stamp is left as it was written, and the log says what it does not state."""
    root, name, shards = _shards(tmp_path, monkeypatch)
    merged = sharding.merge_shard_runs(name, shards, root=root)

    def as_an_earlier_release_wrote_it(config):
        config["dtype"] = None
        config["notes"].pop("shardSoftware")
    stamp = _half_written(merged, as_an_earlier_release_wrote_it)
    said = []
    assert sharding.complete_merged_run(name, merged, shards, root=root,
                                        log=said.append) == ["report.json"]
    with open(os.path.join(merged, "config.json"), "rb") as handle:
        assert handle.read() == stamp
    run = os.path.basename(merged)
    assert [line for line in said if "added report.json" not in line] == [
        f"merge completion: {run} was stamped before a merge carried these from "
        "its shards, and its config.json is left as it was written: dtype "
        '(the shards state "bfloat16"), notes.shardSoftware. A fresh merge of '
        "the shard partials states them"]


def test_a_stamp_that_agrees_is_finished_without_a_word(tmp_path, monkeypatch):
    """The repair this command exists for still works."""
    root, name, shards = _shards(tmp_path, monkeypatch)
    merged = sharding.merge_shard_runs(name, shards, root=root)
    _half_written(merged)
    said = []
    assert sharding.complete_merged_run(name, merged, shards, root=root,
                                        log=said.append) == ["report.json"]
    assert [line for line in said if "stamped before" in line] == []
    assert len(said) == 1 and "added report.json" in said[0]


def test_a_stamp_that_states_what_the_shards_do_not_is_not_a_contradiction(
        tmp_path, monkeypatch):
    """One shard states no precision, so the shards establish none; a stamp
    that states one is not contradicted by them."""
    root, name, shards = _shards(tmp_path, monkeypatch)
    ran._edit_config(shards[1], lambda config: config.update(dtype=None))
    merged = sharding.merge_shard_runs(name, shards, root=root)
    assert ran._config(merged)["dtype"] is None
    _half_written(merged, lambda config: config.update(dtype="float32"))
    assert sharding.complete_merged_run(name, merged, shards, root=root) == [
        "report.json"]
