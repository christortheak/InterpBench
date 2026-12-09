"""A fan-out whose shards did not all run under one environment is merged
only once the researcher accepts that.

Shards are consecutive slices of a run's records, and the records are in
condition order. So a difference between two shards' software or hardware is
a difference between conditions, which is the comparison a study reports. A
line in the methods saying "mixed" does not say that. The merge therefore
stops, names what differs and which conditions each shard ran, keeps the
partials, and merges when it is told the difference is accepted; the merged
run then records the difference, the acceptance, and the shard-to-condition
map (``notes.shardEnvironment``), and its ``substrate.json`` says which
shards ran under what.

Three kinds of difference, by what they mean (maintainer's ruling,
2026-12-09):

- the shards ran different things (the model, its revision, its precision,
  the sampling settings, the engine kind in ``substrate.json``): refused, and
  no acceptance changes that;
- the shards ran under different software or hardware (engine build,
  platform, Python, any library, CUDA, the card): held until accepted;
- only the operating system's build string differs: merged and recorded,
  without asking.

A panel's shards write no ``substrate.json``; theirs are held on what their
stamps name.
"""
import json
import os
import time

import pytest

from steerlab_server.client import results_export
from steerlab_server.experiment import sharding

import test_a_merged_runs_methods_say_what_its_shards_ran_under as merged
import test_merged_run_states_what_its_shards_ran_under as ran


def _substrate(directory):
    with open(os.path.join(directory, "substrate.json"), encoding="utf-8") as handle:
        return json.load(handle)


def _note(run):
    return ran._config(run)["notes"].get("shardEnvironment")


def _held(name, shards, root, **more):
    runs = os.path.join(root, "runs")
    before = sorted(set(os.listdir(runs)) - {".merge-staging"})
    with pytest.raises(sharding.ShardEnvironmentHeld) as held:
        sharding.merge_shard_runs(name, shards, root=root, **more)
    assert sorted(set(os.listdir(runs)) - {".merge-staging"}) == before, (
        "a held merge leaves no run directory")
    return held.value


CARDS = [{"shards": [0], "value": "card A"}, {"shards": [1], "value": "card B"}]


def _two_cards(tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    merged._edit_substrate(shards[0], gpu="card A")
    merged._edit_substrate(shards[1], gpu="card B")
    return root, name, shards


# --- held ---------------------------------------------------------------------------------

@pytest.mark.parametrize("field, value, named", [
    ("gpu", "another card", "card"), ("cuda", "13.0", "CUDA"),
    ("torch", "2.9.0", "torch (as loaded)"),
    ("transformers", "4.51.0", "transformers (as loaded)"),
    ("python", "3.12.9", "Python (as loaded)")])
def test_shards_whose_environment_files_differ_are_held(
        tmp_path, monkeypatch, field, value, named):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    before = _substrate(shards[0])[field]
    merged._edit_substrate(shards[1], **{field: value})
    held = _held(name, shards, root)
    assert held.needs_acceptance == [named]
    assert held.differences == {named: [{"shards": [0], "value": before},
                                        {"shards": [1], "value": value}]}


def test_the_refusal_says_what_differs_which_conditions_each_shard_ran_and_how_to_go_on(
        tmp_path, monkeypatch):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    held = _held(name, shards, root, job_id="job-7")
    said = str(held)
    assert said.startswith(
        "shard merge held for the researcher's acceptance: the shards of "
        f"'{name}' did not all run under one environment — card: card A "
        "(shard 0), card B (shard 1). ")
    conditions = held.shard_conditions
    assert [entry["shard"] for entry in conditions] == [0, 1]
    for entry in conditions:
        for ran_under in entry["conditions"]:
            assert f"{ran_under['condition']} ({ran_under['records']}" in said
    assert ("Shards are consecutive slices of the run, in condition order, so a "
            "difference between shards is a difference between conditions") in said
    assert "Each shard's own records are sound, and the shard partials are kept" in said
    assert held.repair_action == (
        "steerlab-server jobs merge job-7 --accept-mixed-environment")


def test_what_the_stamps_name_is_held_too(tmp_path, monkeypatch):
    """The engine build and a library ``substrate.json`` does not name. These
    were merged and recorded as mixed without asking."""
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    ran._edit_config(shards[1], lambda config: config.update(
        appVersion="worker-build-2",
        pythonEnvironment=merged._environment("2.8.0", numpy="2.1.0")))
    held = _held(name, shards, root)
    assert held.needs_acceptance == ["engine build", "library numpy"]


def test_a_library_only_a_later_shard_names_is_a_difference(tmp_path, monkeypatch):
    """What is compared is what any shard states, not what the first does."""
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    ran._edit_config(shards[1], lambda config: config.update(
        pythonEnvironment=merged._environment("2.8.0", sae_lens="6.0.0")))
    held = _held(name, shards, root)
    assert held.needs_acceptance == ["library sae_lens"]
    assert held.differences["library sae_lens"] == [
        {"shards": [0], "value": None}, {"shards": [1], "value": "6.0.0"}]
    assert "library sae_lens: not recorded (shard 0), 6.0.0 (shard 1)" in str(held)


def test_a_loaded_library_is_named_once_when_the_stamp_names_it_too(tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    ran._edit_config(shards[1], lambda config: config.update(
        pythonEnvironment=merged._environment("2.9.0")))
    merged._edit_substrate(shards[1], torch="2.9.0")
    assert _held(name, shards, root).needs_acceptance == ["library torch"]


def test_a_panels_shards_are_held_on_what_their_stamps_name(tmp_path, monkeypatch):
    merged._software(monkeypatch, "worker-build", "linux-x86_64", "2.8.0")
    target, shards = ran._panel_shards(tmp_path, monkeypatch)
    ran._edit_config(shards[1], lambda config: config.update(
        platform="linux-aarch64", pythonEnvironment=merged._environment("2.9.0")))
    held = _held("panel", shards, str(target))
    assert held.needs_acceptance == ["platform", "library torch"]


# --- accepted -----------------------------------------------------------------------------

def test_an_accepted_difference_is_merged_and_recorded(tmp_path, monkeypatch):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    held = _held(name, shards, root)
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    note = _note(run)
    assert note["differs"] == {"card": CARDS}
    assert note["needsAcceptance"] == ["card"]
    assert note["accepted"]["differences"] == ["card"]
    assert note["accepted"]["at"].endswith("Z")
    assert note["shardConditions"] == held.shard_conditions
    with open(os.path.join(run, "generations.jsonl"), encoding="utf-8") as handle:
        records = len(handle.read().splitlines())
    assert sum(entry["records"] for shard in note["shardConditions"]
               for entry in shard["conditions"]) == records


def test_the_merged_environment_file_says_which_shards_ran_under_what(tmp_path, monkeypatch):
    """It was shard 0's copy, which is not what shard 1 ran under."""
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    one = _substrate(shards[0])
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    assert _substrate(run) == {**one, "gpu": None, "mixed": {"gpu": CARDS}}


def test_shards_under_one_environment_merge_as_they_did(tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    with open(os.path.join(shards[0], "substrate.json"), "rb") as handle:
        one = handle.read()
    run = sharding.merge_shard_runs(name, shards, root=root)
    assert _note(run) is None
    with open(os.path.join(run, "substrate.json"), "rb") as handle:
        assert handle.read() == one


def test_accepting_where_nothing_differs_records_no_acceptance(tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    assert _note(run) is None


# --- only the operating system's build ----------------------------------------------------

def test_an_operating_system_build_alone_is_merged_and_recorded_without_asking(
        tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    before = _substrate(shards[0])["platform"]
    merged._edit_substrate(shards[1], platform="Linux-6.1.0-9-x86_64")
    run = sharding.merge_shard_runs(name, shards, root=root)
    builds = [{"shards": [0], "value": before},
              {"shards": [1], "value": "Linux-6.1.0-9-x86_64"}]
    assert _note(run) == {
        "differs": {"operating-system build": builds}, "needsAcceptance": [],
        "shardConditions": _note(run)["shardConditions"]}
    assert _substrate(run)["platform"] is None
    assert _substrate(run)["mixed"] == {"platform": builds}


# --- refused whatever is accepted ---------------------------------------------------------

@pytest.mark.parametrize("field, value", [
    ("modelRevision", "another-revision"), ("engine", "another-engine"),
    ("dtype", "float16"), ("device", "cpu"), ("sampling", {"temperature": 9})])
def test_shards_that_ran_different_things_are_refused_whatever_is_accepted(
        tmp_path, monkeypatch, field, value):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    merged._edit_substrate(shards[1], **{field: value})
    for accept in (False, True):
        with pytest.raises(sharding.ShardMergeError,
                           match=f"'substrate.json' differs between shard 0 and "
                                 f"shard 1 in {field}") as refused:
            sharding.merge_shard_runs(name, shards, root=root,
                                      accept_mixed_environment=accept)
        assert not isinstance(refused.value, sharding.ShardEnvironmentHeld)


def test_what_ran_is_judged_before_where_it_ran(tmp_path, monkeypatch):
    """One refusal, not an acceptance followed by a refusal."""
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    merged._edit_substrate(shards[1], modelRevision="another-revision")
    with pytest.raises(sharding.ShardMergeError) as refused:
        sharding.merge_shard_runs(name, shards, root=root)
    assert not isinstance(refused.value, sharding.ShardEnvironmentHeld)


# --- finishing a half-written merge -------------------------------------------------------

def test_a_half_written_accepted_merge_is_finished(tmp_path, monkeypatch):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    accepted = _note(run)["accepted"]
    merged._half_written(run)
    assert sharding.complete_merged_run(name, run, shards, root=root) == ["report.json"]
    assert _note(run)["accepted"] == accepted


def test_a_half_written_merge_with_no_acceptance_on_record_is_not_finished(
        tmp_path, monkeypatch):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    merged._half_written(run, lambda config: config["notes"].pop("shardEnvironment"))
    with pytest.raises(sharding.ShardMergeError) as refused:
        sharding.complete_merged_run(name, run, shards, root=root)
    # Not the hold: nothing a researcher accepts now is in this directory's
    # stamp, which is written. The directory is what cannot be finished.
    assert not isinstance(refused.value, sharding.ShardEnvironmentHeld)
    assert str(refused.value) == (
        f"merged run {run} cannot be completed in place: its shards did not "
        "all run under one environment (card), and its stamp records no "
        "acceptance of that")
    assert not os.path.exists(os.path.join(run, "report.json"))


def test_a_half_written_merge_whose_record_names_another_difference_is_refused(
        tmp_path, monkeypatch):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)

    def another(config):
        config["notes"]["shardEnvironment"]["differs"]["card"][1]["value"] = "card C"
    merged._half_written(run, another)
    with pytest.raises(sharding.ShardMergeError, match="states notes.shardEnvironment"):
        sharding.complete_merged_run(name, run, shards, root=root)


def test_a_half_written_merge_whose_acceptance_does_not_cover_the_difference_is_not_finished(
        tmp_path, monkeypatch):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)

    def narrower(config):
        config["notes"]["shardEnvironment"]["accepted"]["differences"] = ["engine build"]
    merged._half_written(run, narrower)
    with pytest.raises(sharding.ShardMergeError, match="records no acceptance of that"):
        sharding.complete_merged_run(name, run, shards, root=root)
    assert not os.path.exists(os.path.join(run, "report.json"))


def test_what_was_loaded_is_named_when_it_tells_other_shards_apart(tmp_path):
    """A shard's ``substrate.json`` says what was loaded and its stamp what
    was installed. Where both differ and divide the shards alike, one name
    says it. Here they divide three shards differently, and both are named."""
    stamps = []
    for index, (installed, loaded) in enumerate(
            [("2.8.0", "2.8.0"), ("2.8.0", "2.9.0"), ("2.9.0", "2.9.0")]):
        directory = tmp_path / f"shard{index}"
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps({
            "appVersion": "build", "platform": "linux-x86_64",
            "pythonEnvironment": {"python": "3.12.0",
                                  "packages": {"torch": installed}}}), encoding="utf-8")
        (directory / "substrate.json").write_text(json.dumps({
            "engine": "python-hf-transformers", "torch": loaded}), encoding="utf-8")
        stamps.append({"_dir": str(directory), "shardIndex": index})
    note = sharding._prove_one_environment(
        "study", stamps, [[{"condition": "baseline"}]] * 3, accepted=True, job_id=None)
    assert note["needsAcceptance"] == ["library torch", "torch (as loaded)"]
    assert note["differs"]["library torch"] == [
        {"shards": [0, 1], "value": "2.8.0"}, {"shards": [2], "value": "2.9.0"}]
    assert note["differs"]["torch (as loaded)"] == [
        {"shards": [0], "value": "2.8.0"}, {"shards": [1, 2], "value": "2.9.0"}]


# --- the methods --------------------------------------------------------------------------

@pytest.mark.parametrize("note", [
    {"differs": {"card": None}},
    {"differs": {"card": [None, {"shards": None, "value": {"a": 1}}]}},
    {"differs": {"card": [{"shards": [0, True, "1"], "value": None}]},
     "shardConditions": [None, {"shard": None, "conditions": [None, {"condition": None}]}],
     "needsAcceptance": "card", "accepted": "yes"},
    {"differs": {"card": CARDS}, "shardConditions": {"shard": 0},
     "needsAcceptance": [], "accepted": {"at": 7}},
])
def test_no_shape_of_the_record_stops_an_export(tmp_path, monkeypatch, note):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    ran._edit_config(run, lambda config: config["notes"].update(shardEnvironment=note))
    lines, facts, _ = merged._exported(root, name, run)
    assert merged._line(lines, "Software that made the run")

def test_the_methods_say_what_differed_who_ran_what_and_that_it_was_accepted(
        tmp_path, monkeypatch):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    note = _note(run)
    lines, facts, _ = merged._exported(root, name, run)
    line = merged._line(lines, "Mixed environment")
    assert line.startswith(
        "- Mixed environment: the shards of this run did not all run under one "
        "environment. card: `card A` (shard 0); `card B` (shard 1). ")
    for shard in note["shardConditions"]:
        for entry in shard["conditions"]:
            assert f"`{entry['condition']}` ({entry['records']}" in line
    assert ("Shards are consecutive slices of the run, in condition order, so this "
            "difference lies between conditions") in line
    assert (f"The researcher accepted this before the shards were merged "
            f"({note['accepted']['at']})") in line
    assert line.endswith(results_export.MIXED_ENVIRONMENT)
    assert merged._line(lines, "Mixed software") is None
    merged._same_on_the_page(lines, facts, "Mixed environment")


def test_the_methods_say_an_operating_system_build_differed_and_nothing_was_asked(
        tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    merged._edit_substrate(shards[1], platform="Linux-6.1.0-9-x86_64")
    run = sharding.merge_shard_runs(name, shards, root=root)
    lines, facts, _ = merged._exported(root, name, run)
    line = merged._line(lines, "Mixed environment")
    assert "operating-system build: " in line
    assert line.endswith(
        "Only the operating system's build differs, which the merge records "
        "without asking.")
    assert "accepted" not in line
    merged._same_on_the_page(lines, facts, "Mixed environment")


def test_a_run_whose_shards_agree_has_no_such_line(tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root)
    lines, facts, _ = merged._exported(root, name, run)
    assert merged._line(lines, "Mixed environment") is None
    assert "Mixed environment" not in facts


# --- the job ------------------------------------------------------------------------------
#
# The merge runs unattended, on the controller's monitor. A held merge stops
# the fan-out's parent job with what it waits for, on the record, and the
# researcher's acceptance is a request on that job: the monitor then merges
# the kept shards.

import test_manual_resubmit as routes
import test_sharding as fanout

from steerlab_server.api.jobs import MergeAcceptRefused


def _parent(tmp_path, jobs, name, shards, root):
    children = [jobs.record_external(
        "study-submit-bundle-shard", status="succeeded", executor="slurm",
        executor_job_id=str(100 + index),
        result={"runDirectory": directory,
                "shard": {"index": index, "count": len(shards)}})
        for index, directory in enumerate(shards)]
    return jobs.record_external(
        "study-submit-bundle", status="running", executor="slurm",
        requested_resources={
            "shardChildren": [child.id for child in children],
            "recordsDirectory": str(tmp_path / "records"),
            "shardMerge": {"experiment": name, "verb": "run",
                           "targetRoot": root, "packageEvidence": False}},
        result={"shardJobs": [child.id for child in children]})


def _held_parent(tmp_path, monkeypatch, jobs=None):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    jobs = jobs or fanout._manager(tmp_path)
    parent = _parent(tmp_path, jobs, name, shards, root)
    assert jobs._reconcile_shard_parents() == 1
    return jobs, jobs.get(parent.id)


def test_a_held_merge_stops_the_parent_job_and_says_what_it_waits_for(tmp_path, monkeypatch):
    jobs, parent = _held_parent(tmp_path, monkeypatch)
    assert parent.status == "failed"
    assert parent.error.startswith("shard merge held for the researcher's acceptance")
    command = f"steerlab-server jobs merge {parent.id} --accept-mixed-environment"
    assert command in parent.error
    held = parent.result["mergeHeld"]
    assert held["reason"] == "mixedShardEnvironment"
    assert held["needsAcceptance"] == ["card"]
    assert held["differences"] == {"card": CARDS}
    assert [entry["shard"] for entry in held["shardConditions"]] == [0, 1]
    assert held["repairAction"] == command
    assert "runDirectory" not in parent.result
    # Nothing more happens on its own, and the partials are not read again.
    assert jobs._reconcile_shard_parents() == 0
    assert jobs.get(parent.id).status == "failed"


def test_accepting_merges_the_kept_shards_and_records_the_acceptance(tmp_path, monkeypatch):
    jobs, parent = _held_parent(tmp_path, monkeypatch)
    assert jobs.accept_mixed_merge(parent.id) == {
        "ok": True, "jobId": parent.id, "status": "merging", "accepted": ["card"]}
    waiting = jobs.get(parent.id)
    assert (waiting.status, waiting.error, waiting.finished_at) == ("merging", None, None)
    assert "mergeHeld" not in waiting.result
    assert waiting.result["mergeAccepted"]["differences"] == ["card"]
    assert jobs._reconcile_shard_parents() == 1
    done = jobs.get(parent.id)
    assert done.status == "succeeded"
    note = _note(done.result["runDirectory"])
    assert note["accepted"]["differences"] == ["card"]
    assert done.result["mergeAccepted"]["differences"] == ["card"]


def test_the_run_records_when_the_researcher_accepted_not_when_it_was_merged(
        tmp_path, monkeypatch):
    """The merge follows the acceptance by a monitor's pass, or by a
    controller's restart."""
    from steerlab_server.api import jobs as jobs_module
    jobs, parent = _held_parent(tmp_path, monkeypatch)
    with monkeypatch.context() as clock:
        clock.setattr(jobs_module.time, "gmtime",
                      lambda *_: time.struct_time((2026, 1, 2, 3, 4, 5, 4, 2, 0)))
        jobs.accept_mixed_merge(parent.id)
    assert jobs.get(parent.id).result["mergeAccepted"]["at"] == "2026-01-02T03:04:05Z"
    jobs._reconcile_shard_parents()
    done = jobs.get(parent.id)
    assert _note(done.result["runDirectory"])["accepted"] == {
        "at": "2026-01-02T03:04:05Z", "differences": ["card"]}


def test_an_acceptance_covers_what_was_shown_and_no_more(tmp_path, monkeypatch):
    """A merge that would now need more than the job's acceptance names is
    held again, with that."""
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    held = _held(name, shards, root, accept_mixed_environment={
        "at": "2026-01-02T03:04:05Z", "differences": ["engine build"]})
    assert held.needs_acceptance == ["card"]
    run = sharding.merge_shard_runs(name, shards, root=root, accept_mixed_environment={
        "at": "2026-01-02T03:04:05Z", "differences": ["card", "CUDA"]})
    assert _note(run)["accepted"] == {"at": "2026-01-02T03:04:05Z",
                                      "differences": ["card", "CUDA"]}


def test_an_acceptance_is_for_a_merge_that_is_waiting_for_one(tmp_path, monkeypatch):
    jobs, parent = _held_parent(tmp_path, monkeypatch)
    with pytest.raises(KeyError):
        jobs.accept_mixed_merge("no-such-job")
    shard = jobs.get(parent.requested_resources["shardChildren"][0])
    with pytest.raises(MergeAcceptRefused, match="is not a run that was split"):
        jobs.accept_mixed_merge(shard.id)
    jobs.accept_mixed_merge(parent.id)
    with pytest.raises(MergeAcceptRefused, match="has already been accepted"):
        jobs.accept_mixed_merge(parent.id)
    jobs._reconcile_shard_parents()
    with pytest.raises(MergeAcceptRefused, match="is already merged"):
        jobs.accept_mixed_merge(parent.id)


def test_a_parent_that_failed_for_another_reason_is_not_merged_by_an_acceptance(
        tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    merged._edit_substrate(shards[1], modelRevision="another-revision")
    jobs = fanout._manager(tmp_path)
    parent = _parent(tmp_path, jobs, name, shards, root)
    jobs._reconcile_shard_parents()
    assert "mergeHeld" not in jobs.get(parent.id).result
    with pytest.raises(MergeAcceptRefused, match="is not waiting for an acceptance"):
        jobs.accept_mixed_merge(parent.id)
    assert jobs.get(parent.id).status == "failed"


def test_shards_under_one_environment_merge_without_anyone_asking(tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    jobs = fanout._manager(tmp_path)
    parent = _parent(tmp_path, jobs, name, shards, root)
    jobs._reconcile_shard_parents()
    done = jobs.get(parent.id)
    assert done.status == "succeeded" and "mergeHeld" not in done.result


def test_the_route_takes_the_acceptance_in_so_many_words(tmp_path, monkeypatch):
    client, state = routes._route_client(tmp_path, monkeypatch)
    jobs, parent = _held_parent(tmp_path, monkeypatch, jobs=state.jobs)
    url = f"/api/jobs/{parent.id}/merge"
    assert client.post("/api/jobs/no-such-job/merge",
                       json={"acceptMixedEnvironment": True}).status_code == 404
    for body in ({}, {"acceptMixedEnvironment": "yes"}, {"acceptMixedEnvironment": False}):
        unasked = client.post(url, json=body)
        assert unasked.status_code == 400
        assert "acceptMixedEnvironment" in unasked.json()["detail"]
        assert jobs.get(parent.id).status == "failed"
    accepted = client.post(url, json={"acceptMixedEnvironment": True})
    assert accepted.status_code == 200
    assert accepted.json() == {"ok": True, "jobId": parent.id, "status": "merging",
                               "accepted": ["card"]}
    again = client.post(url, json={"acceptMixedEnvironment": True})
    assert again.status_code == 409
    assert again.json()["code"] == "mergeAcceptRefused"
    assert "has already been accepted" in again.json()["detail"]


def test_a_jobs_record_says_a_merge_is_held_wherever_the_job_is_read(tmp_path, monkeypatch):
    client, state = routes._route_client(tmp_path, monkeypatch)
    jobs, parent = _held_parent(tmp_path, monkeypatch, jobs=state.jobs)
    record = client.get(f"/api/jobs/{parent.id}").json()
    assert record["status"] == "failed"
    assert record["result"]["mergeHeld"]["needsAcceptance"] == ["card"]
    status = client.get(f"/api/jobs/{parent.id}/status").json()
    assert status["status"] == "failed"
    assert status["mergeHeld"] == record["result"]["mergeHeld"]
    assert [note for note in status["notes"] if note.startswith(
        "every part finished, and the merge is held for your acceptance: the "
        "parts did not all run under one environment (card). ")]
    # The engine cannot know which client is reading, so its note names none.
    assert "steerlab" not in " ".join(status["notes"])
    # A job with nothing held says nothing about it.
    shard = parent.requested_resources["shardChildren"][0]
    assert "mergeHeld" not in client.get(f"/api/jobs/{shard}/status").json()


@pytest.mark.parametrize("differences, needs, conditions", [
    (None, None, None), (7, 7, 7), ({"card": 7}, ["card", 7, None], [7, None]),
    ({"card": [7, {"shards": 7, "value": {"a": 1}}]}, ["card"],
     [{"shard": None, "conditions": 7}, {"conditions": [7, {"records": 1}]}]),
])
def test_the_account_reads_a_record_in_any_shape(differences, needs, conditions):
    """A client reads it from a job record it did not write."""
    said = sharding.held_account(differences, needs, conditions)
    assert said.endswith("the comparison between those conditions.")


def test_the_engines_sentence_names_each_clients_command_as_it_is_typed(
        tmp_path, monkeypatch):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    held = _held(name, shards, root, job_id="job-7")
    for command in (
            "steerlab-cli remote merge job-7 --accept-mixed-environment --site <id>",
            "steerlab runner merge job-7 --accept-mixed-environment --runner <url>",
            "steerlab-server jobs merge job-7 --accept-mixed-environment"):
        assert command in str(held), command


# --- the commands -------------------------------------------------------------------------
#
# The same request from the engine's own command line and from the Python
# client. Without the flag each shows what would be accepted and changes
# nothing (state ``needsApproval``, exit 11); the flag is the acceptance.

def _later(gmtime):
    """A clock an hour on, for times the controller would stamp itself."""
    return lambda *given: gmtime(*given) if given else gmtime(time.time() + 3600)


def _engine(monkeypatch, tmp_path, capsys, *argv):
    from steerlab_server import cli
    monkeypatch.setenv("STEERLAB_JOBS_DB", str(tmp_path / "jobs.sqlite"))
    code = cli.main(["jobs", "merge", *argv, "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_the_engines_command_shows_what_would_be_accepted_and_then_accepts(
        tmp_path, monkeypatch, capsys):
    jobs, parent = _held_parent(tmp_path, monkeypatch)
    command = f"steerlab-server jobs merge {parent.id} --accept-mixed-environment"
    code, shown = _engine(monkeypatch, tmp_path, capsys, parent.id)
    assert code == 11 and shown["state"] == "needsApproval"
    assert shown["changed"] is False
    assert shown["error"]["code"] == "mergeNeedsAcceptance"
    assert shown["error"]["repairAction"] == command
    assert shown["result"]["mergeHeld"]["differences"] == {"card": CARDS}
    assert "card: card A (shard 0), card B (shard 1)" in shown["message"]
    assert jobs.get(parent.id).status == "failed"

    code, accepted = _engine(monkeypatch, tmp_path, capsys, parent.id,
                             "--accept-mixed-environment")
    assert code == 0 and accepted["changed"] is True
    assert accepted["result"] == {"ok": True, "jobId": parent.id,
                                  "status": "accepted", "accepted": ["card"]}
    # The command is another process than the controller, which holds its
    # jobs in memory and is the one writer of their rows: the acceptance is
    # recorded, and the job's row is as it was.
    assert jobs.store.load_all()[parent.id].status == "failed"
    assert jobs.get(parent.id).status == "failed"
    [(asked, at)] = jobs.store.merge_acceptance_requests()
    requested = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(at))
    assert asked == parent.id
    monkeypatch.setattr("steerlab_server.api.jobs.time.gmtime", _later(time.gmtime))

    code, again = _engine(monkeypatch, tmp_path, capsys, parent.id,
                          "--accept-mixed-environment")
    assert code == 65 and again["error"]["code"] == "mergeAcceptRefused"
    assert "has already been accepted" in again["message"]
    code, missing = _engine(monkeypatch, tmp_path, capsys, "no-such-job",
                            "--accept-mixed-environment")
    assert code == 66 and missing["state"] == "notFound"

    # The controller's next pass applies it and merges.
    assert jobs._reconcile_shard_parents() >= 1
    done = jobs.get(parent.id)
    assert done.status == "succeeded"
    assert _note(done.result["runDirectory"])["accepted"]["differences"] == ["card"]
    assert jobs.store.merge_acceptance_requests() == []
    # The time on record is the time the command was given.
    assert done.result["mergeAccepted"]["at"] == requested
    assert _note(done.result["runDirectory"])["accepted"]["at"] == requested


def test_a_recorded_acceptance_for_a_job_that_is_not_waiting_is_dropped(
        tmp_path, monkeypatch):
    jobs, parent = _held_parent(tmp_path, monkeypatch)
    shard = parent.requested_resources["shardChildren"][0]
    jobs.store.request_merge_acceptance(shard)
    jobs.store.request_merge_acceptance("no-such-job")
    assert jobs._reconcile_shard_parents() == 0
    assert jobs.store.merge_acceptance_requests() == []
    assert jobs.get(parent.id).status == "failed"
    assert any("a recorded acceptance was not applied" in line
               for line in jobs.get(shard).all_logs())


import httpx

from steerlab_server import client_cli
from steerlab_server.client import runner as runner_module

ENDPOINT = "https://runner.example.invalid"


def _client(monkeypatch, capsys, record, *argv, accept=None):
    """The Python client against a runner that holds ``record``."""
    sent = []

    def respond(request):
        sent.append((request.method, request.url.path, request.content))
        if request.method == "POST" and request.url.path.endswith("/merge"):
            return accept(request)
        if request.url.path.endswith("/status"):
            return httpx.Response(200, json={
                "jobId": record["id"], "status": record["status"], "notes": [],
                **({"mergeHeld": record["result"]["mergeHeld"]}
                   if "mergeHeld" in (record.get("result") or {}) else {})})
        return httpx.Response(200, json=record)

    original = runner_module.RunnerClient
    monkeypatch.setattr(runner_module, "RunnerClient", lambda **kwargs: original(
        **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond))))
    code = client_cli.main(["runner", *argv, "--runner", ENDPOINT, "--json"])
    return code, json.loads(capsys.readouterr().out), sent


HELD_RECORD = {
    "id": "job-7", "kind": "study-submit-bundle", "status": "failed",
    "executor": "slurm", "error": "shard merge held for the researcher's acceptance: …",
    "result": {"mergeHeld": {
        "reason": "mixedShardEnvironment", "needsAcceptance": ["card"],
        "differences": {"card": CARDS},
        "shardConditions": [
            {"shard": 0, "conditions": [{"condition": "baseline", "records": 7}]},
            {"shard": 1, "conditions": [{"condition": "fear-a1", "records": 7}]}],
        "repairAction": "steerlab-server jobs merge job-7 --accept-mixed-environment"}}}
CLIENT_COMMAND = (f"steerlab runner merge job-7 --accept-mixed-environment "
                  f"--runner {ENDPOINT}")


def test_the_python_client_shows_what_would_be_accepted_and_sends_nothing(
        monkeypatch, capsys):
    code, shown, sent = _client(monkeypatch, capsys, HELD_RECORD, "merge", "job-7")
    assert code == 11 and shown["state"] == "needsApproval"
    assert shown["error"]["code"] == "mergeNeedsAcceptance"
    assert shown["error"]["repairAction"] == CLIENT_COMMAND
    assert shown["result"]["mergeHeld"] == HELD_RECORD["result"]["mergeHeld"]
    for said in ("card: card A (shard 0), card B (shard 1)",
                 "shard 0 ran baseline (7 records); shard 1 ran fear-a1 (7 records)",
                 "a difference between shards is a difference between conditions"):
        assert said in shown["message"], said
    assert not [request for request in sent if request[0] == "POST"]


def test_the_python_client_accepts_in_so_many_words(monkeypatch, capsys):
    def accept(request):
        assert json.loads(request.content) == {"acceptMixedEnvironment": True}
        return httpx.Response(200, json={"ok": True, "jobId": "job-7",
                                         "status": "merging", "accepted": ["card"]})

    code, done, sent = _client(monkeypatch, capsys, HELD_RECORD, "merge", "job-7",
                               "--accept-mixed-environment", accept=accept)
    assert code == 0 and done["changed"] is True
    assert done["result"]["accepted"] == ["card"]
    assert done["result"]["response"]["status"] == "merging"
    assert "card" in done["message"] and "merg" in done["message"]
    assert done["nextAction"]["verb"] == (
        f"steerlab runner status job-7 --runner {ENDPOINT}")
    assert [request[:2] for request in sent if request[0] == "POST"] == [
        ("POST", "/api/jobs/job-7/merge")]


@pytest.mark.parametrize("flags", [(), ("--accept-mixed-environment",)])
def test_the_python_client_sends_nothing_for_a_job_that_is_not_waiting(
        monkeypatch, capsys, flags):
    """So a runner whose engine predates the request is never asked, and its
    "not found" never reads as "no such job"."""
    record = {"id": "job-7", "kind": "study-submit-bundle", "status": "succeeded",
              "result": {"runDirectory": "/runs/merged"}}
    code, refused, sent = _client(monkeypatch, capsys, record, "merge", "job-7", *flags)
    assert code == 65 and refused["error"]["code"] == "mergeNotHeld"
    assert "is not waiting for an acceptance (it is succeeded)" in refused["message"]
    assert not [request for request in sent if request[0] == "POST"]


def test_the_python_clients_status_names_its_own_command(monkeypatch, capsys):
    monkeypatch.setattr(runner_module.RunnerClient, "capabilities",
                        lambda self: {"cluster": {"jobStatus": True}})
    code, status, _ = _client(monkeypatch, capsys, HELD_RECORD, "status", "job-7")
    assert code == 0
    assert status["nextAction"]["verb"] == (
        f"steerlab runner merge job-7 --runner {ENDPOINT}")
    assert "merge is held for your acceptance" in status["message"]
