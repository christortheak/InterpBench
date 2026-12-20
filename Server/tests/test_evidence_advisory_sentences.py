"""The advisory sentences both clients say, held to the Python client.

``Tests/ExperimentKitTests/Fixtures/evidence-readiness/advisory-sentences.json``
records what ``client/runner.py``'s ``evidence_advisory`` says for each
record: its kinds, files, counts, and every message, character for
character. The app's reader (``EvidenceReadiness.advisory``, read by
``EvidenceReadinessTests.swift``) is held to the same file, so a sentence
changed here without the app, or there without this client, fails one side.
"""

import json
from pathlib import Path

import pytest

from steerlab_server.client import runner as runner_api

FIXTURE = (Path(__file__).resolve().parents[2] / "Tests" / "ExperimentKitTests"
           / "Fixtures" / "evidence-readiness" / "advisory-sentences.json")
_COUNTS = {
    "affectedFilesCount": ("discrepancy", "affectedFilesCount"),
    "missingCount": ("departsFromVerified", "missingCount"),
    "changedCount": ("departsFromVerified", "changedCount"),
    "gainedCount": ("gainedSinceRecorded", "gainedCount"),
}


def _cases():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", _cases(), ids=lambda case: case["case"])
def test_the_python_client_says_what_the_shared_sentences_say(case):
    said = runner_api.evidence_advisory(
        {"id": "j", "kind": "experiment:run", "status": "succeeded",
         "result": case["result"]})
    expected = case["advisory"]
    if expected is None:
        assert said is None
        return
    assert said["kinds"] == expected["kinds"]
    assert said["files"] == expected["files"]
    assert said["filesCount"] == expected["filesCount"]
    assert said["messages"] == expected["messages"]
    counts = {}
    for name, (kind, key) in _COUNTS.items():
        if key in (said.get(kind) or {}):
            counts[name] = said[kind][key]
    if "unavailableEvidenceBundlesCount" in said:
        counts["unavailableEvidenceBundlesCount"] = said["unavailableEvidenceBundlesCount"]
    assert counts == expected["counts"]


def test_the_shared_sentences_hold_every_combination_and_limit():
    names = {case["case"] for case in _cases()}
    for needed in ("accepted and discrepancy", "uncompared and gained",
                   "uncompared, unusable", "two differ, cut short", "twelve differ",
                   "twelve gone", "gone, suppressed by gained", "unsafe names",
                   "uncompared, then a later archive that held more: each of its own archive",
                   "accepted beside an uncompared archive",
                   "two hundred and fifty differ: capped at two hundred, counted",
                   "two hundred and fifty gone, with repeats: capped, counted once each",
                   "an Arabic letter mark and lone surrogates",
                   "gained, one named: only what is known"):
        assert needed in names
    # The limits are pinned past the cap, and the unsafe text as JSON
    # carries it (a lone surrogate is an escape no text can hold).
    raw = FIXTURE.read_text(encoding="utf-8")
    assert "\\u061c" in raw and "\\ud800" in raw
    cases = {case["case"]: case for case in _cases()}
    capped = cases["two hundred and fifty differ: capped at two hundred, counted"]["advisory"]
    assert len(capped["files"]) == 200 and capped["filesCount"] == 250
    gone = cases["two hundred and fifty gone, with repeats: capped, counted once each"]
    assert len(gone["result"]["unavailableEvidenceBundles"]) == 300
    assert gone["advisory"]["counts"]["unavailableEvidenceBundlesCount"] == 250
