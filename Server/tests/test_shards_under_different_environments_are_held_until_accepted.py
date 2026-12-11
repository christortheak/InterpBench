"""A fan-out whose shards did not all run under one environment is merged
only once the researcher accepts that.

Shards are consecutive slices of a run's records, and the records are in
condition order. So a difference between two shards' software or hardware
falls on whatever is compared across them: two conditions, or two parts of
one. A line in the methods saying "mixed" does not say which records ran
under what. The merge therefore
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

A panel's shards write ``substrate.json`` too, so they are held to one card
as a study's are. Every refusal comes before the hold: an acceptance is asked
for only where it completes the merge.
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
    assert ("so a comparison that sets one shard's records against another's "
            "carries that difference, whether the two shards ran different "
            "conditions or parts of one.") in said
    assert "between conditions" not in said
    assert "Each shard's own records are sound, and the shard partials are kept" in said
    assert held.repair_action == (
        "steerlab-server jobs merge job-7 --accept-mixed-environment "
        f"--review {held.review}")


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
        # Said as what it is, and not as files that happen to differ.
        assert "did not run the same thing, which no acceptance changes" in str(
            refused.value)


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
    note = sharding._shard_environment(stamps, [[{"condition": "baseline"}]] * 3)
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
    assert ("Shards are consecutive slices of the run, in condition order, so a "
            "comparison that sets one shard's records against another's carries "
            "this difference, whether the two shards ran different conditions or "
            "parts of one.") in line
    assert "between conditions" not in line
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
    command = (f"steerlab-server jobs merge {parent.id} --accept-mixed-environment "
               f"--review {parent.result['mergeHeld']['review']}")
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
    review = parent.result["mergeHeld"]["review"]
    with monkeypatch.context() as clock:
        clock.setattr(jobs_module.time, "gmtime",
                      lambda *_: time.struct_time((2026, 1, 2, 3, 4, 5, 4, 2, 0)))
        jobs.accept_mixed_merge(parent.id)
    assert jobs.get(parent.id).result["mergeAccepted"]["at"] == "2026-01-02T03:04:05Z"
    jobs._reconcile_shard_parents()
    done = jobs.get(parent.id)
    assert _note(done.result["runDirectory"])["accepted"] == {
        "at": "2026-01-02T03:04:05Z", "differences": ["card"], "review": review}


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
    assert said.endswith("ran different conditions or parts of one.")


def test_the_engines_sentence_names_each_clients_command_as_it_is_typed(
        tmp_path, monkeypatch):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    held = _held(name, shards, root, job_id="job-7")
    accept = f"--accept-mixed-environment --review {held.review}"
    for command in (
            f"steerlab-cli remote merge job-7 {accept} --site <id>",
            f"steerlab runner merge job-7 {accept} --runner <url>",
            f"steerlab-server jobs merge job-7 {accept}"):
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
    command = (f"steerlab-server jobs merge {parent.id} --accept-mixed-environment "
               f"--review {parent.result['mergeHeld']['review']}")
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
    [(asked, at, _review)] = jobs.store.merge_acceptance_requests()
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
CLIENT_COMMAND = (
    "steerlab runner merge job-7 --accept-mixed-environment --review "
    + sharding.review_named(HELD_RECORD["result"]["mergeHeld"])
    + f" --runner {ENDPOINT}")


def test_the_python_client_shows_what_would_be_accepted_and_sends_nothing(
        monkeypatch, capsys):
    code, shown, sent = _client(monkeypatch, capsys, HELD_RECORD, "merge", "job-7")
    assert code == 11 and shown["state"] == "needsApproval"
    assert shown["error"]["code"] == "mergeNeedsAcceptance"
    assert shown["error"]["repairAction"] == CLIENT_COMMAND
    assert shown["result"]["mergeHeld"] == HELD_RECORD["result"]["mergeHeld"]
    for said in ("card: card A (shard 0), card B (shard 1)",
                 "shard 0 ran baseline (7 records); shard 1 ran fear-a1 (7 records)",
                 "a comparison that sets one shard's records against another's carries"):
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


# --- a panel says where it ran ------------------------------------------------------------

def test_a_panel_run_says_where_it_ran(tmp_path, monkeypatch):
    """The file a study run writes, less what it says of a model: a panel's
    seats may name different ones, and each turn's record carries what ran."""
    import torch
    _target, shards = ran._panel_shards(tmp_path, monkeypatch)
    for shard in shards:
        found = _substrate(shard)
        assert set(found) == {"engine", "python", "platform", "torch",
                              "transformers", "cuda", "gpu", "visibleGPUs"}
        assert (found["engine"], found["torch"]) == (
            "python-hf-transformers", torch.__version__)


def test_a_panels_shards_on_two_cards_are_held(tmp_path, monkeypatch):
    target, shards = ran._panel_shards(tmp_path, monkeypatch)
    merged._edit_substrate(shards[0], gpu="card A")
    merged._edit_substrate(shards[1], gpu="card B")
    held = _held("panel", shards, str(target))
    assert held.needs_acceptance == ["card"]
    run = sharding.merge_shard_runs("panel", shards, root=str(target),
                                    accept_mixed_environment=True)
    assert _note(run)["accepted"]["differences"] == ["card"]
    assert _substrate(run)["mixed"] == {"gpu": CARDS}


def test_a_panels_shards_made_by_two_kinds_of_engine_are_refused(tmp_path, monkeypatch):
    target, shards = ran._panel_shards(tmp_path, monkeypatch)
    merged._edit_substrate(shards[1], engine="another-engine")
    with pytest.raises(sharding.ShardMergeError) as refused:
        sharding.merge_shard_runs("panel", shards, root=str(target),
                                  accept_mixed_environment=True)
    assert not isinstance(refused.value, sharding.ShardEnvironmentHeld)


@pytest.mark.parametrize("without", [0, 1])
def test_a_panel_shard_with_no_environment_file_beside_one_that_has_one_is_a_difference(
        tmp_path, monkeypatch, without):
    """A panel's fan-out that straddles the release in which panels began to
    write the file: held on what one shard says and the other does not, and
    merged, once accepted, with which shard said what."""
    target, shards = ran._panel_shards(tmp_path, monkeypatch)
    stated = 1 - without
    merged._edit_substrate(shards[stated], gpu="card A")
    os.remove(os.path.join(shards[without], "substrate.json"))
    held = _held("panel", shards, str(target))
    assert held.needs_acceptance == [
        "Python (as loaded)", "torch (as loaded)", "transformers (as loaded)", "card"]
    groups = sorted([{"shards": [stated], "value": "card A"},
                     {"shards": [without], "value": None}],
                    key=lambda group: group["shards"])
    assert held.differences["card"] == groups
    assert "not recorded (shard %d)" % without in str(held)
    run = sharding.merge_shard_runs("panel", shards, root=str(target),
                                    accept_mixed_environment=True)
    found = _substrate(run)
    assert found["gpu"] is None and found["mixed"]["gpu"] == groups
    assert found["engine"] == "python-hf-transformers"


@pytest.mark.parametrize("without", [0, 1])
def test_a_study_shard_with_no_environment_file_is_refused_and_nothing_is_asked(
        tmp_path, monkeypatch, without):
    """A study's file names the model the shard ran, and nothing else of
    the shard's says what the file would: a shard without one is not held
    to what the others ran, so it is not merged on an acceptance."""
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    os.remove(os.path.join(shards[without], "substrate.json"))
    _never_held(name, shards, root,
                f"shard {without} lacks the shared artifact 'substrate.json'")


# --- every refusal comes before the question ----------------------------------------------

def _never_held(name, shards, root, saying):
    for accepted in (False, True):
        with pytest.raises(sharding.ShardMergeError) as refused:
            sharding.merge_shard_runs(name, shards, root=root,
                                      accept_mixed_environment=accepted)
        assert not isinstance(refused.value, sharding.ShardEnvironmentHeld)
        assert saying in str(refused.value)


def test_a_shared_file_that_differs_is_refused_before_anything_is_asked(
        tmp_path, monkeypatch):
    """An acceptance is never asked for and then followed by a refusal."""
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    for index, shard in enumerate(shards):
        with open(os.path.join(shard, "direction.bin"), "wb") as handle:
            handle.write(bytes([index]))
    _never_held(name, shards, root, "shared artifact 'direction.bin' differs")


def test_a_shared_file_one_shard_lacks_is_refused_before_anything_is_asked(
        tmp_path, monkeypatch):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    with open(os.path.join(shards[0], "direction.bin"), "wb") as handle:
        handle.write(b"\0")
    _never_held(name, shards, root, "lacks the shared artifact 'direction.bin'")


@pytest.mark.parametrize("cards", [True, False])
@pytest.mark.parametrize("without", [0, 1])
def test_a_vector_one_shard_lacks_is_refused_whichever_shard_it_is(
        tmp_path, monkeypatch, without, cards):
    """The check read shard 0's files, so weights only a later shard held
    were never looked for: the run was merged, marked complete, and kept the
    vector's sidecar without its weights."""
    root, name, shards = (_two_cards if cards else merged._shards)(tmp_path, monkeypatch)
    os.remove(os.path.join(shards[without], "fear.safetensors"))
    _never_held(name, shards, root,
                f"shard {without} lacks the shared artifact 'fear.safetensors' "
                f"that shard {1 - without} produced")
    assert sorted(set(os.listdir(os.path.join(root, "runs"))) - {".merge-staging"}) == sorted(
        os.path.basename(shard) for shard in shards)


def test_a_shared_file_only_a_later_shard_holds_is_seen(tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    with open(os.path.join(shards[1], "direction.bin"), "wb") as handle:
        handle.write(b"\0")
    _never_held(name, shards, root,
                "shard 0 lacks the shared artifact 'direction.bin' that shard 1 produced")


def test_a_shared_file_every_shard_holds_alike_is_copied_once(tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    for shard in shards:
        with open(os.path.join(shard, "direction.bin"), "wb") as handle:
            handle.write(b"\7")
    run = sharding.merge_shard_runs(name, shards, root=root)
    with open(os.path.join(run, "direction.bin"), "rb") as handle:
        assert handle.read() == b"\7"


@pytest.mark.parametrize("leftover", [".nfs0000000a1b2c", ".DS_Store",
                                      "jlens-readout.jsonl.tmp"])
@pytest.mark.parametrize("where", [0, 1])
def test_a_leftover_in_one_shard_is_no_shared_file(tmp_path, monkeypatch, leftover, where):
    """What a file system or a stopped rewrite leaves behind is no input of
    the run. With every shard's files read, one in a later shard would have
    refused a finished run."""
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    with open(os.path.join(shards[where], leftover), "wb") as handle:
        handle.write(b"left behind")
    run = sharding.merge_shard_runs(name, shards, root=root)
    assert not os.path.exists(os.path.join(run, leftover))


def _panel_on_two_cards(tmp_path, monkeypatch):
    target, shards = ran._panel_shards(tmp_path, monkeypatch)
    merged._edit_substrate(shards[0], gpu="card A")
    merged._edit_substrate(shards[1], gpu="card B")
    return target, shards


def test_a_transcript_two_shards_wrote_differently_is_refused_before_anything_is_asked(
        tmp_path, monkeypatch):
    """Found only once the merge was writing, after the acceptance."""
    import shutil
    target, shards = _panel_on_two_cards(tmp_path, monkeypatch)
    theirs = os.path.join(shards[1], "configured", "replicate-1")
    shutil.copytree(os.path.join(shards[0], "configured", "replicate-1"), theirs)
    with open(os.path.join(theirs, "turns.jsonl"), "a", encoding="utf-8") as handle:
        handle.write("{}\n")
    _never_held("panel", shards, str(target),
                "'configured/replicate-1/turns.jsonl' was produced by shard 0 AND shard 1")


def test_a_transcript_two_shards_wrote_alike_and_the_rest_are_carried(tmp_path, monkeypatch):
    import shutil
    target, shards = _panel_on_two_cards(tmp_path, monkeypatch)
    shutil.copytree(os.path.join(shards[0], "configured", "replicate-1"),
                    os.path.join(shards[1], "configured", "replicate-1"))
    _held("panel", shards, str(target))
    run = sharding.merge_shard_runs("panel", shards, root=str(target),
                                    accept_mixed_environment=True)
    for condition in ("configured", "baseline"):
        for replicate in ("replicate-0", "replicate-1"):
            assert os.path.isfile(os.path.join(run, condition, replicate, "turns.jsonl"))


def test_a_pinned_input_that_changed_stops_the_merge_before_anything_is_asked(
        tmp_path, monkeypatch):
    """The merge scores by the study's pinned taxonomy, and reads it after
    the proof: one that no longer matches its pin stopped an accepted merge
    for good."""
    from steerlab_server.experiment import reasoning_style
    root, name, shards = _two_cards(tmp_path, monkeypatch)

    def drifted(manifest, root=None):
        raise reasoning_style.TaxonomyError("the taxonomy changed since pinning")
    monkeypatch.setattr(reasoning_style, "load_pinned", drifted)
    for accepted in (False, True):
        with pytest.raises(reasoning_style.TaxonomyError):
            sharding.merge_shard_runs(name, shards, root=root,
                                      accept_mixed_environment=accepted)


def test_a_battery_two_shards_scored_is_refused_before_anything_is_asked(
        tmp_path, monkeypatch):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    for shard in shards:
        with open(os.path.join(shard, "battery.jsonl"), "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"condition": "baseline", "item": "one"}) + "\n")
    _never_held(name, shards, root, "battery ownership")


# --- advisories -----------------------------------------------------------------------------

def _advise(shard, *lines):
    with open(os.path.join(shard, "advisories.txt"), "w", encoding="utf-8") as handle:
        handle.write("".join(line + "\n" for line in lines))


def _silence(shard):
    """A shard that wrote no advisory (the fixture's own, where this
    machine's libraries are not the lock's, is removed)."""
    path = os.path.join(shard, "advisories.txt")
    if os.path.exists(path):
        os.remove(path)


def _advisories(run):
    with open(os.path.join(run, "advisories.txt"), encoding="utf-8") as handle:
        return handle.read().splitlines()


def _two_torches(tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    ran._edit_config(shards[1], lambda config: config.update(
        pythonEnvironment=merged._environment("2.9.0")))
    return root, name, shards


def test_advisories_that_differ_with_the_environment_are_kept_and_say_whose_they_are(
        tmp_path, monkeypatch):
    """A shard's advisory of the library it loaded names the version, so
    shards under two versions never wrote the same file."""
    root, name, shards = _two_torches(tmp_path, monkeypatch)
    _advise(shards[0], "every shard said this", "torch 2.8.0 is not the lock's")
    _advise(shards[1], "every shard said this", "torch 2.9.0 is not the lock's")
    assert _held(name, shards, root).needs_acceptance == ["library torch"]
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    assert _advisories(run) == [
        "every shard said this",
        "[shard 0 only] torch 2.8.0 is not the lock's",
        "[shard 1 only] torch 2.9.0 is not the lock's"]


@pytest.mark.parametrize("silent", [0, 1])
def test_an_advisory_only_one_shard_wrote_is_kept(tmp_path, monkeypatch, silent):
    root, name, shards = _two_torches(tmp_path, monkeypatch)
    _advise(shards[1 - silent], "this torch is not the lock's")
    _silence(shards[silent])
    _held(name, shards, root)
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    assert _advisories(run) == [f"[shard {1 - silent} only] this torch is not the lock's"]


def test_advisories_that_differ_under_one_environment_are_kept_too(tmp_path, monkeypatch):
    """An advisory is a note to the reader and no input of the run. Shards
    under one environment can still write different ones (a panel shard that
    was continued writes its own again; one shard alone may find a
    transcript incomplete), and a finished run was refused over that, or
    lost the note where only a later shard wrote it."""
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    _advise(shards[0], "one thing")
    _advise(shards[1], "another")
    run = sharding.merge_shard_runs(name, shards, root=root)
    assert _advisories(run) == ["[shard 0 only] one thing", "[shard 1 only] another"]


@pytest.mark.parametrize("silent", [0, 1])
def test_an_advisory_only_one_shard_wrote_under_one_environment_is_kept(
        tmp_path, monkeypatch, silent):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    _advise(shards[1 - silent], "only this shard said so")
    _silence(shards[silent])
    run = sharding.merge_shard_runs(name, shards, root=root)
    assert _advisories(run) == [f"[shard {1 - silent} only] only this shard said so"]


def test_advisories_every_shard_wrote_alike_are_copied_as_they_are(tmp_path, monkeypatch):
    root, name, shards = _two_torches(tmp_path, monkeypatch)
    for shard in shards:
        _advise(shard, "every shard said this")
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    assert _advisories(run) == ["every shard said this"]


def test_a_line_a_shard_wrote_twice_is_kept_once(tmp_path, monkeypatch):
    """A panel shard that was continued writes its advisory again."""
    root, name, shards = _two_torches(tmp_path, monkeypatch)
    _advise(shards[0], "every shard said this")
    _advise(shards[1], "every shard said this", "every shard said this")
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    assert _advisories(run) == ["every shard said this"]


# --- shards that carry no notes -------------------------------------------------------------

def test_a_difference_is_recorded_for_shards_whose_stamps_carry_no_notes(
        tmp_path, monkeypatch):
    """Shards from before runs recorded their prompt reading."""
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    for shard in shards:
        ran._edit_config(shard, lambda config: config.pop("notes", None))
    merged._edit_substrate(shards[1], platform="another-build")
    run = sharding.merge_shard_runs(name, shards, root=root)
    assert _note(run)["needsAcceptance"] == []
    assert sorted(_note(run)["differs"]) == [sharding.OS_BUILD]


# --- the controller, again ------------------------------------------------------------------

def _shards_of(jobs, parent):
    return [jobs.get(child).result["runDirectory"]
            for child in parent.requested_resources["shardChildren"]]


def test_a_difference_that_appears_after_an_acceptance_is_held_again_with_it(
        tmp_path, monkeypatch):
    jobs, parent = _held_parent(tmp_path, monkeypatch)
    jobs.accept_mixed_merge(parent.id)
    merged._edit_substrate(_shards_of(jobs, parent)[1], cuda="13.0")
    assert jobs._reconcile_shard_parents() == 1
    again = jobs.get(parent.id)
    assert again.status == "failed"
    assert again.result["mergeHeld"]["needsAcceptance"] == ["CUDA", "card"]
    # The earlier acceptance named less, and is no longer the job's.
    assert "mergeAccepted" not in again.result
    assert "acceptMixedEnvironment" not in again.requested_resources["shardMerge"]
    assert any("accepted earlier" in line for line in again.all_logs())
    assert jobs.accept_mixed_merge(parent.id)["accepted"] == ["CUDA", "card"]
    assert jobs._reconcile_shard_parents() == 1
    done = jobs.get(parent.id)
    assert done.status == "succeeded"
    assert _note(done.result["runDirectory"])["accepted"]["differences"] == ["CUDA", "card"]


def test_a_held_merge_and_its_acceptance_outlast_the_controller(tmp_path, monkeypatch):
    jobs, parent = _held_parent(tmp_path, monkeypatch)
    second = fanout._manager(tmp_path)
    assert second._reconcile_shard_parents() == 0
    waiting = second.get(parent.id)
    assert waiting.status == "failed"
    assert waiting.result["mergeHeld"]["needsAcceptance"] == ["card"]
    review = waiting.result["mergeHeld"]["review"]
    with monkeypatch.context() as clock:
        clock.setattr("steerlab_server.api.jobs.time.gmtime",
                      lambda *_: time.struct_time((2026, 1, 2, 3, 4, 5, 4, 2, 0)))
        second.accept_mixed_merge(parent.id)
    third = fanout._manager(tmp_path)
    assert third.get(parent.id).status == "merging"
    assert third._reconcile_shard_parents() == 1
    done = third.get(parent.id)
    assert done.status == "succeeded"
    assert _note(done.result["runDirectory"])["accepted"] == {
        "at": "2026-01-02T03:04:05Z", "differences": ["card"], "review": review}


def test_a_pipelines_held_merge_goes_on_to_its_remaining_stages_once_accepted(
        tmp_path, monkeypatch):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    jobs = fanout._manager(tmp_path)
    parent = _parent(tmp_path, jobs, name, shards, root)
    parent.requested_resources["shardMerge"]["verb"] = "pipeline"
    jobs.store.update(parent)
    went_on = []
    monkeypatch.setattr(jobs, "_start_pipeline_continuation",
                        lambda parent, run, config: went_on.append(run) or True)
    assert jobs._reconcile_shard_parents() == 1
    assert jobs.get(parent.id).result["mergeHeld"]["needsAcceptance"] == ["card"]
    assert went_on == []
    jobs.accept_mixed_merge(parent.id)
    assert jobs._reconcile_shard_parents() == 1
    [run] = went_on
    assert _note(run)["accepted"]["differences"] == ["card"]


def test_a_recorded_acceptance_does_not_wait_for_some_job_to_be_held(tmp_path, monkeypatch):
    """One recorded on the engine and then given again over the route is
    dropped at the next pass, not kept for a later hold of the same job."""
    jobs, parent = _held_parent(tmp_path, monkeypatch)
    jobs.store.request_merge_acceptance(parent.id)
    jobs.accept_mixed_merge(parent.id)
    assert jobs._reconcile_shard_parents() == 1
    assert jobs.get(parent.id).status == "succeeded"
    assert jobs.store.merge_acceptance_requests() == []


def test_a_recorded_acceptance_that_cannot_be_applied_does_not_stop_the_pass(
        tmp_path, monkeypatch):
    jobs, parent = _held_parent(tmp_path, monkeypatch)
    other_root, name, shards = _two_cards(tmp_path / "other", monkeypatch)
    for shard in shards:
        merged._edit_substrate(shard, gpu="one card")
    other = _parent(tmp_path / "other", jobs, name, shards, other_root)
    jobs.store.request_merge_acceptance(parent.id)

    def broken(job_id, **_):
        raise RuntimeError("no")
    monkeypatch.setattr(jobs, "accept_mixed_merge", broken)
    assert jobs._reconcile_shard_parents() == 1
    assert jobs.get(other.id).status == "succeeded"
    assert jobs.store.merge_acceptance_requests() == []
    assert any("a recorded acceptance was not applied: RuntimeError: no" in line
               for line in jobs.get(parent.id).all_logs())


def test_a_store_that_fails_while_a_request_is_answered_does_not_stop_the_pass(
        tmp_path, monkeypatch):
    import sqlite3
    jobs, parent = _held_parent(tmp_path, monkeypatch)
    jobs.store.request_merge_acceptance(parent.id)

    def locked(job_id):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(jobs.store, "clear_merge_acceptance", locked)
    assert jobs._reconcile_shard_parents() == 2
    assert jobs.get(parent.id).status == "succeeded"
    # Answered again at the next pass, and refused there in a line of the
    # job's log: it stays merged.
    assert jobs._reconcile_shard_parents() == 0
    assert jobs.get(parent.id).status == "succeeded"


@pytest.mark.parametrize("needs", [5, "card", {"card": 1}, [5, None], None])
def test_a_held_record_in_any_shape_is_read_by_the_controller_and_the_status(
        tmp_path, monkeypatch, needs):
    from steerlab_server.api import job_status
    jobs, parent = _held_parent(tmp_path, monkeypatch)
    parent.result["mergeHeld"]["needsAcceptance"] = needs
    jobs.store.update(parent)
    document = job_status.job_status(jobs, jobs.get(parent.id))
    assert document["mergeHeld"]["needsAcceptance"] == needs
    jobs.accept_mixed_merge(parent.id)
    # What the record did not name is not accepted: held again, in full.
    assert jobs._reconcile_shard_parents() == 1
    assert jobs.get(parent.id).result["mergeHeld"]["needsAcceptance"] == ["card"]


def test_a_cancel_of_a_held_merge_says_the_merge_waits(tmp_path, monkeypatch):
    jobs, parent = _held_parent(tmp_path, monkeypatch)
    assert jobs.cancel(parent.id) is True
    after = jobs.get(parent.id)
    assert after.status == "failed" and "mergeHeld" in after.result
    said = "\n".join(after.all_logs())
    assert "the merge is held for an acceptance, and the shards are kept" in said
    assert "the reconciler completes the merge" not in said


# --- where the shard boundary falls -------------------------------------------------------

ONE_CONDITION = [
    {"shard": 0, "conditions": [{"condition": "baseline", "records": 4}]},
    {"shard": 1, "conditions": [{"condition": "baseline", "records": 4}]}]
TWO_CONDITIONS = [
    {"shard": 0, "conditions": [{"condition": "baseline", "records": 4}]},
    {"shard": 1, "conditions": [{"condition": "fear-a1", "records": 4}]}]


@pytest.mark.parametrize("ran_conditions", [ONE_CONDITION, TWO_CONDITIONS])
def test_neither_account_says_where_the_shard_boundary_falls(ran_conditions):
    """A study of one condition split in two has no difference between
    conditions to speak of, and the methods said it had one. The allocation
    is stated; what it means for a comparison is the reader's to take from
    it."""
    account = sharding.held_account({"card": CARDS}, ["card"], ran_conditions)
    line = results_export.environment_phrase(
        {"notes": {"shardEnvironment": {
            "differs": {"card": CARDS}, "needsAcceptance": ["card"],
            "shardConditions": ran_conditions,
            "accepted": {"at": "2026-12-09T00:00:00Z"}}}},
        code=lambda text: f"`{text}`", join=lambda *parts, sep="": sep.join(
            part for part in parts if part))
    for said in (account, line):
        assert "between conditions" not in said and "between those conditions" not in said
        assert "whether the two shards ran different conditions or parts of one" in said
        for entry in ran_conditions:
            assert entry["conditions"][0]["condition"] in said
