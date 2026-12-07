"""Which records of its source run an analysis read (``source_snapshot``).

Review finding (October 23, 2026): an analysis of a run parked at a
checkpoint (6 over two pairs) was later exported as the analysis of the
completed run (3 over four pairs), because an analysis named its source by
directory alone and a continuation appends to the same directory. These tests
hold the repair:

* the snapshot, its status, and the comparison answer the hand-authored
  cross-engine contract (the Swift suite reads the same fixture);
* an analysis stamps the exact bytes it parsed and the source's status;
* the default source is the newest COMPLETED run, and an unfinished one is
  analyzed only when none has completed, or when named, always with a
  warning (and an envelope advisory from the CLI);
* checkpoint → analyze → continue → export: the export does not present the
  checkpoint's 6 as the completed run's effect, says what it is, and a fresh
  analysis gives 3 over four pairs, which the export then copies;
* an export with no run named reads the run a bare analyze reads (one rule
  for "completed"), and a named run that is not completed is exported and
  said to be what it is, never completed;
* a completed stamp beside a run whose records cannot be read is not compared,
  which is said, and is never called a match; nothing that went ahead before
  refuses because of it.

All data is synthetic; the analysis, status, settlement, and export owners are
the real ones. No model runs.
"""

import csv
import html
import io
import json
import os

import pytest

from steerlab_server.client import results_export
from steerlab_server.experiment import run_status, source_snapshot, tasks
from steerlab_server.experiment.manifest import Manifest
from test_results_export import STUDY, _manifest, _write_run, _write_study

FIXTURE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "Tests", "Fixtures", "cross-engine", "source-snapshot.json")
RUN = f"20261004T000000000-exp-{STUDY}-run"
NEWER = f"20261005T000000000-exp-{STUDY}-run"


@pytest.fixture
def root(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.delenv("STEERLAB_ROOT", raising=False)
    return workspace


def _fixture():
    with open(FIXTURE, encoding="utf-8") as handle:
        return json.load(handle)


# --- the shared contract -------------------------------------------------------


@pytest.mark.parametrize("case", _fixture()["describe"], ids=lambda case: case["label"])
def test_describe_matches_the_cross_engine_contract(case):
    assert source_snapshot.describe(case["generations"].encode("utf-8")) == case["expected"]


@pytest.mark.parametrize("case", _fixture()["status"], ids=lambda case: case["label"])
def test_status_matches_the_cross_engine_contract(case, tmp_path):
    directory = tmp_path / "run"
    directory.mkdir()
    if case.get("statusFileText") is not None:
        (directory / run_status.STATUS_FILENAME).write_text(case["statusFileText"])
    elif case["statusFile"] is not None:
        (directory / run_status.STATUS_FILENAME).write_text(json.dumps(case["statusFile"]))
    if case["report"]:
        (directory / "report.json").write_text("{}")
    assert source_snapshot.status(str(directory)) == case["expected"]
    assert source_snapshot.was_continued(str(directory)) is case["continued"]


@pytest.mark.parametrize("case", _fixture()["verdicts"], ids=lambda case: case["label"])
def test_verdicts_and_sentences_match_the_cross_engine_contract(case):
    found = source_snapshot.verdict(case["stamp"], case["now"], continued=case["continued"])
    assert found["state"] == case["expected"]["state"]
    assert source_snapshot.sentence(found, "R") == case["expected"]["sentence"]
    if "verdict" in case["expected"]:
        assert found == case["expected"]["verdict"]


def test_a_comparison_that_was_not_made_is_never_a_match_and_never_a_warning():
    """The stamp says completed and the run's records cannot be read where the
    comparison is made (a remote view holds only the stamp): its own state,
    said in its own sentence, and not among the warnings."""
    stamp = dict(_fixture()["verdicts"][0]["stamp"])
    found = source_snapshot.verdict(stamp, None, continued=False)
    assert found["state"] == source_snapshot.NOT_COMPARED == "notCompared"
    assert found["state"] != source_snapshot.MATCHES
    assert source_snapshot.NOT_COMPARED not in source_snapshot.NOTEWORTHY
    # An unfinished stamp still speaks for itself when the run cannot be read.
    assert source_snapshot.verdict({**stamp, "status": "failed"}, None, continued=False)[
        "state"] == source_snapshot.UNFINISHED_SOURCE
    # And a readable run is compared as before.
    now = {"records": 8, "generationsBytes": 800, "generationsSHA256": stamp["generationsSHA256"]}
    assert source_snapshot.verdict(stamp, now, continued=False)["state"] == source_snapshot.MATCHES


def test_a_stamp_missing_a_key_or_of_the_wrong_type_is_not_read(tmp_path):
    """As strict as the Swift decoder: half a stamp is no stamp."""
    stamp = dict(_fixture()["verdicts"][0]["stamp"])
    for broken in ({k: v for k, v in stamp.items() if k != "records"},
                   {**stamp, "records": "8"}, {**stamp, "records": True}):
        (tmp_path / source_snapshot.STAMP_FILE).write_text(json.dumps(broken))
        assert source_snapshot.read_stamp(str(tmp_path)) is None
    (tmp_path / source_snapshot.STAMP_FILE).write_text(json.dumps(stamp))
    assert source_snapshot.read_stamp(str(tmp_path)) == stamp


# --- a study whose run can be parked, analyzed, and continued ------------------


def _records(manifest_hash, diffs):
    """One sample per item; ``formal`` minus ``baseline`` word count is the
    item's diff, so the effect is the mean of ``diffs``."""
    rows = []
    for item, diff in diffs:
        for condition in ("baseline", "formal"):
            words = 10 + (diff if condition == "formal" else 0)
            rows.append({
                "experiment": STUDY, "experimentHash": manifest_hash,
                "modelID": "test/model", "modelRevision": "rev-1",
                "promptMode": "chatAssistant", "condition": condition,
                "seed": 1000, "seedPolicy": "derivedSHA256", "sampleIndex": 0,
                "promptIndex": int(item.split("-")[1]) - 1, "promptID": item,
                "prompt": f"Describe a quiet weekend ({item}).",
                "interventionState": {"slots": []},
                "output": " ".join(["word"] * words), "wordCount": words,
                "distinct2": 0.5, "finishReason": "stop", "temperature": 0.7,
                "doSample": True, "topP": 0.9, "topK": None,
                "dtype": "torch.float32", "device": "cpu",
                "engine": "python-hf-transformers"})
    return rows


def _study(root):
    manifest = _manifest(samplesPerItem=1)
    _write_study(root, manifest)
    return manifest, Manifest.from_dict(manifest).content_hash()


def _parked_run(root, manifest, manifest_hash, *, name=RUN):
    """A run parked at a checkpoint after two items: four records, no report."""
    directory = _write_run(root, manifest, _records(manifest_hash, [("item-1", 6), ("item-2", 6)]),
                           name=name, complete=False)
    run_status.RunStatus(directory, stage="run", experiment=STUDY).checkpointed("walltime")
    return directory


def _continue(directory, manifest_hash):
    """The continuation: two more items appended, the report written, and the
    park settled, exactly as a resumed run finishes."""
    with open(os.path.join(directory, "generations.jsonl"), "a", encoding="utf-8") as handle:
        for row in _records(manifest_hash, [("item-3", 0), ("item-4", 0)]):
            handle.write(json.dumps(row) + "\n")
    with open(os.path.join(directory, "report.json"), "w", encoding="utf-8") as handle:
        json.dump({"experiment": STUDY, "experimentHash": manifest_hash, "conditions": {},
                   "truncation": {"classified": 8, "lengthStopped": 0}}, handle)
    assert run_status.settle_after_resumed_completion(
        directory, completion_file="report.json", items_written=8)


def _word_count_effect(directory):
    with open(os.path.join(directory, "effect-sizes.csv"), encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle)
                if row["stratifyBy"] == "pooled" and row["endpoint"] == "wordCount"]
    assert len(rows) == 1
    return float(rows[0]["deltaMean"]), int(rows[0]["n"])


def _stamp(directory):
    with open(os.path.join(directory, source_snapshot.STAMP_FILE), encoding="utf-8") as handle:
        return json.load(handle)


# --- the analysis --------------------------------------------------------------


def test_an_analysis_stamps_the_bytes_it_read_and_the_sources_status(root):
    manifest, manifest_hash = _study(root)
    directory = _write_run(root, manifest, _records(manifest_hash, [("item-1", 6), ("item-2", 6)]))
    analysis = tasks.analyze(STUDY, root=str(root), log=lambda _: None)
    with open(os.path.join(directory, "generations.jsonl"), "rb") as handle:
        described = source_snapshot.describe(handle.read())
    assert _stamp(analysis) == {"schemaVersion": 1, "sourceRun": RUN, "status": "completed",
                                **described}
    assert described["records"] == 4
    assert source_snapshot.compare(analysis, directory)["state"] == source_snapshot.MATCHES


def test_the_default_source_is_the_newest_completed_run_not_a_newer_unfinished_one(root):
    manifest, manifest_hash = _study(root)
    _write_run(root, manifest, _records(manifest_hash, [("item-1", 6), ("item-2", 6),
                                                        ("item-3", 0), ("item-4", 0)]))
    _parked_run(root, manifest, manifest_hash, name=NEWER)
    said = []
    analysis = tasks.analyze(STUDY, root=str(root), log=said.append)
    assert _stamp(analysis)["sourceRun"] == RUN
    assert _stamp(analysis)["status"] == "completed"
    assert _word_count_effect(analysis) == (3.0, 4)
    assert not [line for line in said if "is paused" in line]


def test_with_no_completed_run_the_newest_is_analyzed_as_it_stands_and_said_so(root):
    manifest, manifest_hash = _study(root)
    _parked_run(root, manifest, manifest_hash)
    said = []
    analysis = tasks.analyze(STUDY, root=str(root), log=said.append)
    assert _stamp(analysis)["status"] == "checkpointed"
    assert _stamp(analysis)["records"] == 4
    assert [line for line in said if line.startswith("WARNING: source run")
            and "paused at a checkpoint" in line and "no run of" in line]


@pytest.mark.parametrize("park", ["checkpointed", "failed"])
def test_a_named_unfinished_source_is_analyzed_with_a_warning_and_stamped(root, park):
    manifest, manifest_hash = _study(root)
    directory = _write_run(root, manifest, _records(manifest_hash, [("item-1", 6), ("item-2", 6)]),
                           complete=False)
    status = run_status.RunStatus(directory, stage="run", experiment=STUDY)
    if park == "failed":
        status.fail(RuntimeError("the node went away"))
    else:
        status.checkpointed("walltime")
    said = []
    analysis = tasks.analyze(STUDY, root=str(root), source_run=directory, log=said.append)
    assert _stamp(analysis)["status"] == park
    assert [line for line in said if line.startswith("WARNING: source run")]
    # The source run itself is untouched: its status and failure record stay.
    assert run_status.read_status(directory)["status"] == park


def test_the_cli_says_an_unfinished_source_was_analyzed_in_its_envelope(root, capsys, monkeypatch):
    from steerlab_server import cli
    manifest, manifest_hash = _study(root)
    _parked_run(root, manifest, manifest_hash)
    monkeypatch.setenv("STEERLAB_ROOT", str(root))
    code = cli.main(["experiment", "analyze", STUDY, "--json"])
    envelope = json.loads(capsys.readouterr().out)
    assert code == 0, envelope
    advisories = {a["code"]: a["detail"] for a in envelope["advisories"]}
    assert advisories["unfinishedSourceAnalyzed"] == (
        f"This analysis read run {RUN} while it was paused at a checkpoint, with 4 "
        "records. Re-analyze the run for effects over all its records.")


# --- checkpoint → analyze → continue → export ------------------------------------


def test_a_checkpoints_analysis_is_never_exported_as_the_completed_runs(root):
    manifest, manifest_hash = _study(root)
    directory = _parked_run(root, manifest, manifest_hash)
    early = tasks.analyze(STUDY, root=str(root), source_run=directory, log=lambda _: None)
    assert _word_count_effect(early) == (6.0, 2)

    _continue(directory, manifest_hash)
    assert source_snapshot.status(directory) == "completed"

    # The only analysis is the checkpoint's: copied as it is, and said so —
    # in the flags, beside the effects, in the methods, and as not available.
    stale = results_export.export_results(str(root), STUDY)
    assert stale["analysis"] == "runs/" + os.path.basename(early)
    with open(os.path.join(stale["exportDirectory"], "manifest.json"), encoding="utf-8") as handle:
        exported = json.load(handle)
    assert exported["analysisSourceSnapshot"] == {
        "state": "unfinishedSource", "analyzedRecords": 4, "analyzedStatus": "checkpointed",
        "runRecords": 8}
    sentence = (f"This analysis read run {RUN} while it was paused at a checkpoint, with 4 "
                "records, and the run now holds 8. Re-analyze the run for effects over all "
                "its records.")
    with open(os.path.join(stale["exportDirectory"], "methods.md"), encoding="utf-8") as handle:
        assert "- Source records: " + sentence in handle.read()
    # The results page says it first, before the headline drawn from it.
    with open(os.path.join(stale["exportDirectory"], "report.html"), encoding="utf-8") as handle:
        page = handle.read()
    first = page.index("Read this first")
    notice = page[first:page.index("</div>", first)]
    assert sentence in notice
    assert "The headline and effects on this page come from that analysis." in notice
    assert [entry for entry in stale["notAvailable"]
            if entry["what"] == "effects over the run's current records"
            and entry["why"] == sentence
            and entry["repair"].startswith(
                f"steerlab run {STUDY} --runner <url> --verb analyze --source runs/{RUN}")]

    # A fresh analysis reads the completed run, and the export copies it.
    final = tasks.analyze(STUDY, root=str(root), log=lambda _: None)
    assert _word_count_effect(final) == (3.0, 4)
    assert _stamp(final)["status"] == "completed" and _stamp(final)["records"] == 8
    current = results_export.export_results(str(root), STUDY)
    assert current["analysis"] == "runs/" + os.path.basename(final)
    with open(os.path.join(current["exportDirectory"], "effects.csv"), encoding="utf-8") as handle:
        words = [row for row in csv.DictReader(handle) if row["outcome"] == "wordCount"]
    assert [(float(row["estimate"]), row["n_pairs"]) for row in words] == [(3.0, "4")]
    with open(os.path.join(current["exportDirectory"], "manifest.json"), encoding="utf-8") as handle:
        assert json.load(handle)["analysisSourceSnapshot"]["state"] == "matches"
    assert not [entry for entry in current["notAvailable"]
                if entry["what"] == "effects over the run's current records"]


def test_a_run_continued_before_parks_were_settled_is_the_completed_run_it_is(root):
    """A report beside a never-settled park (a run continued before 0.9.16):
    its records are final, so it is the default source, its analysis is
    stamped completed, and an export with no analysis yet names THIS run in
    its repair rather than a bare analyze that would read another one."""
    manifest, manifest_hash = _study(root)
    older = f"20261003T000000000-exp-{STUDY}-run"
    _write_run(root, manifest, _records(manifest_hash, [("item-1", 6), ("item-2", 6)]), name=older)
    directory = _parked_run(root, manifest, manifest_hash)
    with open(os.path.join(directory, "generations.jsonl"), "a", encoding="utf-8") as handle:
        for row in _records(manifest_hash, [("item-3", 0), ("item-4", 0)]):
            handle.write(json.dumps(row) + "\n")
    with open(os.path.join(directory, "report.json"), "w", encoding="utf-8") as handle:
        json.dump({"experiment": STUDY, "experimentHash": manifest_hash, "conditions": {},
                   "truncation": {"classified": 8, "lengthStopped": 0}}, handle)
    assert run_status.read_status(directory)["status"] == "checkpointed"  # never settled
    assert source_snapshot.status(directory) == "completed"
    assert source_snapshot.was_continued(directory)

    exported = results_export.export_results(str(root), STUDY)
    assert exported["run"] == "runs/" + RUN
    assert [entry for entry in exported["notAvailable"] if entry["what"] == "effects.csv"
            and entry["repair"].startswith(
                f"steerlab run {STUDY} --runner <url> --verb analyze --source runs/{RUN}")]

    analysis = tasks.analyze(STUDY, root=str(root), log=lambda _: None)
    assert _stamp(analysis)["sourceRun"] == RUN and _stamp(analysis)["status"] == "completed"
    assert _word_count_effect(analysis) == (3.0, 4)
    assert source_snapshot.compare(analysis, directory)["state"] == source_snapshot.MATCHES


def test_a_matching_analysis_is_preferred_to_a_newer_one_of_an_earlier_snapshot(root):
    """An explicit analysis of the parked state made AFTER the final one is
    still not the run's analysis."""
    manifest, manifest_hash = _study(root)
    directory = _parked_run(root, manifest, manifest_hash)
    early = tasks.analyze(STUDY, root=str(root), source_run=directory, log=lambda _: None)
    _continue(directory, manifest_hash)
    final = tasks.analyze(STUDY, root=str(root), log=lambda _: None)
    # Make the early analysis the newest by name.
    renamed = os.path.join(os.path.dirname(early), f"20991231T000000000-exp-{STUDY}-analyze")
    os.rename(early, renamed)
    found = results_export._find_analysis_and_snapshot(str(root), STUDY, RUN)
    assert found[0] == os.path.basename(final)
    assert found[1]["state"] == source_snapshot.MATCHES


def test_a_legacy_analysis_of_a_continued_run_is_flagged_and_of_any_other_run_is_not(root):
    manifest, manifest_hash = _study(root)
    directory = _parked_run(root, manifest, manifest_hash)
    early = tasks.analyze(STUDY, root=str(root), source_run=directory, log=lambda _: None)
    os.remove(os.path.join(early, source_snapshot.STAMP_FILE))  # as before the stamp existed
    _continue(directory, manifest_hash)
    exported = results_export.export_results(str(root), STUDY)
    assert [entry for entry in exported["notAvailable"]
            if entry["what"] == "effects over the run's current records"
            and "may predate the continuation" in entry["why"]]

    # The same legacy analysis of a run that was never paused says nothing.
    os.remove(os.path.join(directory, run_status.STATUS_FILENAME))
    quiet = results_export.export_results(str(root), STUDY)
    assert not [entry for entry in quiet["notAvailable"]
                if entry["what"] == "effects over the run's current records"]


# --- which run an export reads -------------------------------------------------
#
# Review finding (December 2026): an export called a run completed when its
# records and its report both existed, so a newer run that wrote both and
# recorded a failure was exported as "the newest completed run", while a bare
# analyze read the older completed one. An export now asks the owner an
# analysis asks (``source_snapshot.status``).

FOUR_ITEMS = [("item-1", 6), ("item-2", 6), ("item-3", 0), ("item-4", 0)]


def _failed_with_a_report(root, manifest, manifest_hash, *, name=NEWER):
    """A run that wrote its records and its report, and recorded a failure."""
    directory = _write_run(root, manifest, _records(manifest_hash, [("item-1", 6), ("item-2", 6)]),
                           name=name)
    run_status.RunStatus(directory, stage="run", experiment=STUDY).fail(
        RuntimeError("the node went away"))
    return directory


def _default_analysis_source(root):
    return os.path.basename(source_snapshot.choose_source(
        STUDY, str(root), None, log=lambda _: None))


def _exported_text(result, name):
    with open(os.path.join(result["exportDirectory"], name), encoding="utf-8") as handle:
        return handle.read()


def test_a_default_export_reads_the_run_a_default_analysis_reads_not_a_newer_failed_one(root):
    manifest, manifest_hash = _study(root)
    _write_run(root, manifest, _records(manifest_hash, FOUR_ITEMS))
    failed = _failed_with_a_report(root, manifest, manifest_hash)
    assert not results_export._missing_run_files(failed)  # both files are there
    assert _default_analysis_source(root) == RUN

    exported = results_export.export_results(str(root), STUDY)
    assert exported["run"] == "runs/" + RUN
    assert exported["runStatus"] == "completed" and "runStatusNote" not in exported
    assert "from one completed run." in _exported_text(exported, "methods.md")
    # The results page and the choice check choose the run the same way.
    assert results_export.selected_run(str(root), STUDY)[1] == RUN


@pytest.mark.parametrize("case", _fixture()["status"], ids=lambda case: case["label"])
def test_a_default_export_and_a_default_analysis_agree_on_every_status_of_the_contract(case, root):
    """Each status of the shared contract, on a run newer than a completed
    one: the export reads the newer run exactly when the contract calls it
    completed, and always the run a bare analyze reads."""
    manifest, manifest_hash = _study(root)
    _write_run(root, manifest, _records(manifest_hash, FOUR_ITEMS))
    newer = _write_run(root, manifest, _records(manifest_hash, [("item-1", 6), ("item-2", 6)]),
                       name=NEWER, complete=case["report"])
    if case.get("statusFileText") is not None:
        with open(os.path.join(newer, run_status.STATUS_FILENAME), "w", encoding="utf-8") as handle:
            handle.write(case["statusFileText"])
    elif case["statusFile"] is not None:
        with open(os.path.join(newer, run_status.STATUS_FILENAME), "w", encoding="utf-8") as handle:
            json.dump(case["statusFile"], handle)
    expected = NEWER if case["expected"] == "completed" else RUN
    assert _default_analysis_source(root) == expected
    assert results_export.export_results(str(root), STUDY)["run"] == "runs/" + expected


def test_a_run_with_a_torn_status_file_is_not_the_default_and_is_exported_as_unknown_when_named(root):
    manifest, manifest_hash = _study(root)
    _write_run(root, manifest, _records(manifest_hash, FOUR_ITEMS))
    torn = _write_run(root, manifest, _records(manifest_hash, [("item-1", 6), ("item-2", 6)]),
                      name=NEWER)
    with open(os.path.join(torn, run_status.STATUS_FILENAME), "w", encoding="utf-8") as handle:
        handle.write('{"status": "chec')
    assert results_export.export_results(str(root), STUDY)["run"] == "runs/" + RUN

    named = results_export.export_results(str(root), STUDY, run="runs/" + NEWER)
    note = ("This run is in an unknown state (its status file could not be read), "
            "so it is not a completed run.")
    assert (named["run"], named["runStatus"], named["runStatusNote"]) == (
        "runs/" + NEWER, "unreadable", note)
    assert note in _exported_text(named, "methods.md")


@pytest.mark.parametrize("settled", [True, False])
def test_a_run_that_was_parked_and_continued_to_its_report_is_a_completed_run(root, settled):
    """Parked, continued, and finished: the newest completed run, whether the
    continuation settled the park or (before 0.9.16) left it beside the
    report."""
    manifest, manifest_hash = _study(root)
    _write_run(root, manifest, _records(manifest_hash, [("item-1", 6), ("item-2", 6)]),
               name=f"20261003T000000000-exp-{STUDY}-run")
    directory = _parked_run(root, manifest, manifest_hash)
    if settled:
        _continue(directory, manifest_hash)
    else:
        with open(os.path.join(directory, "generations.jsonl"), "a", encoding="utf-8") as handle:
            for row in _records(manifest_hash, [("item-3", 0), ("item-4", 0)]):
                handle.write(json.dumps(row) + "\n")
        with open(os.path.join(directory, "report.json"), "w", encoding="utf-8") as handle:
            json.dump({"experiment": STUDY, "experimentHash": manifest_hash, "conditions": {},
                       "truncation": {"classified": 8, "lengthStopped": 0}}, handle)
    assert run_status.read_status(directory)["status"] == (
        "completed" if settled else "checkpointed")
    assert _default_analysis_source(root) == RUN

    exported = results_export.export_results(str(root), STUDY)
    assert exported["run"] == "runs/" + RUN
    assert exported["runStatus"] == "completed" and "runStatusNote" not in exported
    assert "from one completed run." in _exported_text(exported, "methods.md")


def test_a_named_failed_run_is_exported_and_said_to_be_failed_never_completed(root, capsys):
    from steerlab_server import client_cli
    from steerlab_server.client import results_commands, results_report
    manifest, manifest_hash = _study(root)
    _write_run(root, manifest, _records(manifest_hash, FOUR_ITEMS))
    _failed_with_a_report(root, manifest, manifest_hash)
    note = "This run is marked failed, so it is not a completed run."

    exported = results_export.export_results(str(root), STUDY, run="runs/" + NEWER)
    assert (exported["run"], exported["runStatus"], exported["runStatusNote"]) == (
        "runs/" + NEWER, "failed", note)
    assert len(list(csv.DictReader(io.StringIO(
        _exported_text(exported, "responses.csv"))))) == 4  # its evidence is exported
    methods = _exported_text(exported, "methods.md")
    assert "from one run that is marked failed, not a completed run." in methods
    assert "**Read this first.** " + note in methods
    assert "completed run" not in methods.replace("not a completed run", "")
    assert json.loads(_exported_text(exported, "manifest.json"))["runStatus"] == "failed"
    # The readable page says it first too.
    page = _exported_text(exported, "report.html")
    first = page.index("Read this first")
    assert note in page[first:page.index("</div>", first)]
    # What a person reads at a terminal, and the one-sentence answer.
    assert "  note: " + note in results_commands.summary_lines(exported)
    assert note in results_commands.message(exported)

    capsys.readouterr()
    code = client_cli.main(["--root", str(root), "results", "export", STUDY,
                            "--run", "runs/" + NEWER, "--json"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    document = json.loads(captured.out)
    assert document["result"]["runStatus"] == "failed"
    assert note in document["message"] and "  note: " + note in captured.err

    # The page written on its own (`results report`) answers the same way.
    written = results_report.write_report(str(root), STUDY, run="runs/" + NEWER)
    assert (written["runStatus"], written["runStatusNote"]) == ("failed", note)
    assert note in results_report.message(written)
    assert "  note: " + note in results_report.summary_lines(written)


@pytest.mark.parametrize("client, named", [
    (results_export.PYTHON_CLIENT, f"steerlab results export {STUDY} --run runs/{NEWER}"),
    (results_export.MAC_CLIENT, f"steerlab-cli results export {STUDY} --run runs/{NEWER}"),
    (results_export.APP_CLIENT, "select it in the study's results, then choose Export "
                                "Results again"),
])
def test_with_no_completed_run_a_failed_one_is_not_the_default_and_the_repair_names_it(
        root, client, named):
    manifest, manifest_hash = _study(root)
    _failed_with_a_report(root, manifest, manifest_hash)
    with pytest.raises(results_export.ResultsExportRefusal) as refusal:
        results_export.export_results(str(root), STUDY, client=client)
    assert (refusal.value.code, refusal.value.state) == (
        results_export.NO_COMPLETED_RUN_CODE, "refused")
    assert refusal.value.reason == (
        f"Study '{STUDY}' has no completed run in this workspace yet, so there are no "
        "results to export. 1 run of it wrote its report and is not a completed run: "
        f"{NEWER} is marked failed.")
    assert refusal.value.repair_action.endswith(
        f" To export that run as it stands, {named}.")
    assert not os.path.exists(os.path.join(str(root), "exports"))


def test_with_several_runs_that_are_not_completed_the_refusal_names_the_newest(root):
    manifest, manifest_hash = _study(root)
    _failed_with_a_report(root, manifest, manifest_hash, name=RUN)
    torn = _write_run(root, manifest, _records(manifest_hash, [("item-1", 6)]), name=NEWER)
    with open(os.path.join(torn, run_status.STATUS_FILENAME), "w", encoding="utf-8") as handle:
        handle.write('{"status": "chec')
    # And one with no report: said as before, in its own sentence.
    _parked_run(root, manifest, manifest_hash, name=f"20261006T000000000-exp-{STUDY}-run")
    with pytest.raises(results_export.ResultsExportRefusal) as refusal:
        results_export.export_results(str(root), STUDY)
    assert refusal.value.reason == (
        f"Study '{STUDY}' has no completed run in this workspace yet, so there are no "
        "results to export. 1 run of it is unfinished: a run writes report.json when it "
        "completes, and this one has none. 2 runs of it wrote their reports and are not "
        f"completed runs: the newest, {NEWER}, is in an unknown state (its status file "
        "could not be read).")
    assert refusal.value.repair_action.endswith(
        " To export that run as it stands, steerlab results export "
        f"{STUDY} --run runs/{NEWER}.")


# --- a comparison that could not be made ---------------------------------------
#
# Review finding (December 2026): a completed stamp beside a run whose
# records could not be read was called a match, a comparison that did not
# happen. It is its own state now. Nothing that went ahead before refuses.


def _three_analyses_of_one_run(root):
    """A run with, newest first by name: a checkpoint's analysis, a legacy
    analysis that records no snapshot, and the completed run's analysis."""
    manifest, manifest_hash = _study(root)
    directory = _parked_run(root, manifest, manifest_hash)
    early = tasks.analyze(STUDY, root=str(root), source_run=directory, log=lambda _: None)
    _continue(directory, manifest_hash)
    final = tasks.analyze(STUDY, root=str(root), log=lambda _: None)
    legacy = tasks.analyze(STUDY, root=str(root), log=lambda _: None)
    os.remove(os.path.join(legacy, source_snapshot.STAMP_FILE))
    runs = os.path.dirname(final)
    names = {}
    for label, made, stamp in (("final", final, "20990101"), ("legacy", legacy, "20990102"),
                               ("early", early, "20990103")):
        names[label] = f"{stamp}T000000000-exp-{STUDY}-analyze"
        os.rename(made, os.path.join(runs, names[label]))
    return names


def test_analyses_are_ranked_match_then_not_compared_then_not_recorded_then_the_rest(root, monkeypatch):
    assert results_export.ANALYSIS_PREFERENCE == (
        ("matches",), ("notCompared",), ("notRecorded", "notRecordedRunContinued")) == (
        (source_snapshot.MATCHES,), (source_snapshot.NOT_COMPARED,),
        (source_snapshot.NOT_RECORDED, source_snapshot.NOT_RECORDED_RUN_CONTINUED))
    names = _three_analyses_of_one_run(root)
    # The run's records can be read: the completed run's analysis is a match.
    found = results_export._find_analysis_and_snapshot(str(root), STUDY, RUN)
    assert (found[0], found[1]["state"]) == (names["final"], "matches")

    # They cannot be read: the same analysis is still preferred to a legacy
    # one and to a checkpoint's, and is said to be not compared.
    monkeypatch.setattr(source_snapshot, "current", lambda run_dir: None)
    found = results_export._find_analysis_and_snapshot(str(root), STUDY, RUN)
    assert found == (names["final"], {
        "state": "notCompared", "analyzedRecords": 8, "analyzedStatus": "completed"})


def test_an_export_that_could_not_compare_goes_ahead_and_says_so(root, monkeypatch):
    names = _three_analyses_of_one_run(root)
    monkeypatch.setattr(source_snapshot, "current", lambda run_dir: None)
    sentence = (f"This analysis read 8 records of run {RUN} and recorded the run as completed. "
                "The run's records could not be read here, so nothing was compared.")

    exported = results_export.export_results(str(root), STUDY)  # not refused
    assert exported["analysis"] == "runs/" + names["final"]
    assert json.loads(_exported_text(exported, "manifest.json"))["analysisSourceSnapshot"] == {
        "state": "notCompared", "analyzedRecords": 8, "analyzedStatus": "completed"}
    assert "- Source records: " + sentence in _exported_text(exported, "methods.md")
    page = _exported_text(exported, "report.html")
    first = page.index("Read this first")
    assert html.escape(sentence) + (" The headline and effects on this page come from that "
                                    "analysis.") in page[first:page.index("</div>", first)]
    # Unverified is not a fault of the analysis: nothing is said to be
    # missing, and no re-analysis is asked for.
    assert not [entry for entry in exported["notAvailable"]
                if entry["what"] == "effects over the run's current records"]
    assert "Re-analyze" not in _exported_text(exported, "methods.md")
