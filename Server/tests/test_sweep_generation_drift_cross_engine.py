"""Both engines read a continued sweep's drift record the same way.

``Tests/Fixtures/cross-engine/sweep-generation-drift.json`` holds a sweep
run's ``generationDriftAtContinuation`` entries, the note a recommendation
carries for them, and what promoting from that run gives: the agent's
reasoning level and the note its birth certificate carries. This module
checks every case against ``sweep_workflow.generation_drift_note`` and
``promote``; the Mac engine checks the same cases in
``Tests/ExperimentKitTests/SweepGenerationDriftTests.swift``
(``SweepGenerationDrift`` and ``AgentPromotion``).
"""

from __future__ import annotations

import json
import os

import pytest

from steerlab_server.experiment import promote
from steerlab_server.experiment import sweep_workflow as sw

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "..", "Tests", "Fixtures",
                       "cross-engine", "sweep-generation-drift.json")

with open(FIXTURE, encoding="utf-8") as _handle:
    CONTRACT = json.load(_handle)


@pytest.mark.parametrize("case", CONTRACT["cases"], ids=lambda c: c["label"])
def test_a_continued_sweep_reads_as_the_contract_says(case, tmp_path):
    expect = case["expect"]
    assert sw.generation_drift_note(case["entries"]) == expect["note"]
    run = CONTRACT["sweepRun"]
    run_dir = tmp_path / "runs" / run
    run_dir.mkdir(parents=True)
    (run_dir / "experiment.json").write_text(
        json.dumps({"reasoningEffort": case["snapshotEffort"]}), encoding="utf-8")
    (run_dir / "config.json").write_text(
        json.dumps({"notes": {sw.GENERATION_DRIFT_KEY: case["entries"]}}),
        encoding="utf-8")
    effort, thinking = promote._sweep_run_level(run, "pr", "fear", str(tmp_path))
    assert effort == expect["agentReasoningEffort"]
    assert thinking is expect["agentThinking"]
    promotion = {"sweepRun": run}
    promote._stamp_promotion_drift(promotion, str(tmp_path), effort)
    assert promotion.get(sw.GENERATION_DRIFT_NOTE_KEY) == expect["certificateNote"]
    assert (sw.GENERATION_DRIFT_KEY in promotion) is expect["certificateCarriesEntries"]
    # Only the entries every reader saw (``readable_drift_entry``).
    assert promotion.get(sw.GENERATION_DRIFT_KEY) == expect["certificateEntries"]


@pytest.mark.parametrize("config", [
    "not json", '{"notes": 3}', '{"notes": {"generationDriftAtContinuation": 3}}',
    '{"notes": {"generationDriftAtContinuation": [3, {"kind": "checkpointPredatesRecord"}]}}',
    '{"notes": {"generationDriftAtContinuation": [{"kind": "mixedGrid", "previous": 3}]}}',
])
def test_a_drift_record_that_cannot_be_read_is_no_drift(config, tmp_path):
    """The Mac's ``aDriftRecordThatCannotBeReadIsNoDrift``: a damaged stamp
    is passed over by both engines, and a promotion goes on at the level the
    snapshot declares."""
    run = CONTRACT["sweepRun"]
    run_dir = tmp_path / "runs" / run
    run_dir.mkdir(parents=True)
    (run_dir / "experiment.json").write_text(
        json.dumps({"reasoningEffort": "low"}), encoding="utf-8")
    (run_dir / "config.json").write_text(config, encoding="utf-8")
    effort, _thinking = promote._sweep_run_level(run, "pr", "fear", str(tmp_path))
    assert effort == "low"
    promotion = {"sweepRun": run}
    promote._stamp_promotion_drift(promotion, str(tmp_path), effort)
    assert sw.GENERATION_DRIFT_NOTE_KEY not in promotion
    assert sw.GENERATION_DRIFT_KEY not in promotion


@pytest.mark.parametrize("case", CONTRACT["completedSweeps"], ids=lambda c: c["label"])
def test_a_completed_sweep_from_before_the_record_reads_as_the_contract_says(
        case, tmp_path):
    """A sweep that COMPLETED with no record of its generation settings is
    promoted at the level its engine establishes, with the note a
    continuation of the same checkpoint gives, or with the settings said to be
    unknown (sixth review, F4). The Mac's
    ``aCompletedSweepFromBeforeTheRecordReadsAsTheContractSays``."""
    expect = case["expect"]
    run = CONTRACT["sweepRun"]
    run_dir = tmp_path / "runs" / run
    run_dir.mkdir(parents=True)
    (run_dir / "experiment.json").write_text(json.dumps(case["snapshot"]), encoding="utf-8")
    (run_dir / "config.json").write_text(case["config"], encoding="utf-8")
    effort, thinking = promote._sweep_run_level(run, "pr", "fear", str(tmp_path))
    assert effort == expect["agentReasoningEffort"]
    assert thinking is expect["agentThinking"]
    promotion = {"sweepRun": run}
    promote._stamp_promotion_drift(promotion, str(tmp_path), effort)
    assert promotion.get(sw.GENERATION_DRIFT_NOTE_KEY) == expect["certificateNote"]
    assert (sw.GENERATION_DRIFT_KEY in promotion) is expect["certificateCarriesEntries"]
    assert promotion.get(sw.GENERATION_DRIFT_KEY) == expect["certificateEntries"]
