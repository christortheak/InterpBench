"""A judged sweep that scored cells while it had a judge credential, and was
resumed without one.

The resumed attempt cannot judge, so it emits blinded packets
(``sweep_judging``) and a person's judging completes the sweep. The cells
scored before the pause have no packet of their own. Each is one of:

- CARRIED: the attempt that scored it recorded its judge panel when it parked
  (one :data:`PANEL_KIND` journal line), and that is the panel the packets
  pin. Its score travels in the deferred context under :data:`CARRIED_KEY`
  with the panel's identity, and completion counts it after checking that
  identity again.
- JUDGED AGAIN: the panel is not recorded (an earlier build's checkpoint, a
  killed attempt) or is another one. Its retained replies become packets.
- NEITHER: its replies are not retained whole either. The concept gets no
  packet and no winner, and says which cells and why, before anyone judges.

A score is never made up for a cell, and a packet set is only issued where
answering all of it completes the sweep. No Mac twin: its sweep always starts
in a new run directory.
"""
from __future__ import annotations

import json

from . import evaluation_evidence
from . import scoring
from . import sweep_baseline
from . import sweep_evidence

#: The progress-journal line's ``kind``: the panel that scored the rows
#: ``fromRow`` up to ``toRow`` (positions among the journal's rows). Written
#: only by an attempt that parks or is cancelled; earlier engines pass over it.
PANEL_KIND = "judgePanel"
#: The deferred context's cell key holding a carried score.
CARRIED_KEY = "judgedInline"
#: The selection-block key naming the cells whose scores were carried.
CARRIED_CELLS_KEY = "cellsJudgedBeforeResume"
#: The deferred context's key for concepts selected before the pause: their
#: finished blocks, which completion writes into the draft with its own.
FINISHED_KEY = "finished"
#: A context entry's marks: what its recommendation must carry, as a
#: selection block (``block``) or as a reason string's ending (``reason``).
MARKS_KEY = "marks"


def panel(objective) -> dict:
    """The identity a judged score rests on: the resolved judges and the
    rubric, as the judging manifest pins them."""
    return {"judges": evaluation_evidence.normalized_judge_entries(objective.judges),
            "rubricHash": objective.judge_rubric_hash}


def panel_entry(objective, from_row: int, to_row: int) -> dict:
    return {"kind": PANEL_KIND, "fromRow": from_row, "toRow": to_row, **panel(objective)}


def carried_cells(run_directory: str, rows: list, objective) -> set:
    """``(concept, layer, alpha)`` of each of ``rows`` (the journal's, in
    order) that a recorded panel equal to this attempt's scored."""
    wanted = panel(objective)
    covered: set = set()
    try:
        with open(sweep_evidence.sweep_progress_path(run_directory),
                  encoding="utf-8") as handle:
            lines = handle.read().split("\n")
    except OSError:
        return set()
    for line in lines:
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            break  # as ``load_sweep_progress``: nothing after it is counted
        if not isinstance(entry, dict) or entry.get("kind") != PANEL_KIND:
            continue
        start, end = entry.get("fromRow"), entry.get("toRow")
        if (type(start) is int and type(end) is int and 0 <= start <= end
                and {k: entry.get(k) for k in wanted} == wanted):
            covered.update(range(start, end))
    return {(row.get("concept"), int(row["layer"]), float(row["alpha"]))
            for index, row in enumerate(rows)
            if index in covered and row.get("objective") not in (None, "")}


def retained_texts(generations: dict, row: dict, prompt_count: int, facts):
    """The replies ``row``'s cell was scored on, from the generation log
    (``sweep_evidence.load_dev_generations``), or None: one per development
    prompt, each whole, and giving the row's own text statistics. ``facts``
    as ``sweep_baseline`` takes them (None on a sweep that does not reason)."""
    from .sweep_workflow import DevTexts
    texts = DevTexts()
    try:
        for index in range(prompt_count):
            texts.add(*sweep_baseline._retained_reply(generations[
                ("cell", row["concept"], int(row["layer"]), float(row["alpha"]), index)],
                facts))
    except (KeyError, sweep_baseline.NotRecoverable):
        return None
    distinct = sum(scoring.distinct_bigram_ratio(t) for t in texts) / prompt_count
    words = sum(scoring.word_count(t) for t in texts) / prompt_count
    if row.get("distinct2") != distinct or row.get("words") not in (None, "", words):
        return None
    return texts


def carried_entry(score: float, objective) -> dict:
    """What a carried cell adds to its deferred-context entry."""
    return {CARRIED_KEY: {"judgeScore": score, **panel(objective)}}


def carried_score(cell: dict, concept: str, judging_manifest: dict) -> float | None:
    """A context cell's carried score, its panel checked against the one the
    packets pin; None for a cell judged from packets."""
    carried = cell.get(CARRIED_KEY)
    if carried is None:
        return None
    score = carried.get("judgeScore") if isinstance(carried, dict) else None
    if not sweep_baseline._number(score) or any(
            carried.get(key) != judging_manifest.get(key) for key in ("judges", "rubricHash")):
        raise ValueError(
            f"the score of cell {concept} L{cell['layer']} α{cell['alpha']:g}, judged "
            "before the sweep was resumed, does not name the judge panel and rubric "
            "this sweep pins — re-sweep")
    return float(score)


def unjudgeable_reason(cells: list) -> str:
    """Why a concept with cells that can be neither counted nor judged again
    has no winner. ``cells`` is ``[(layer, alpha)]``."""
    named = ", ".join(f"L{layer} α{alpha:g}" for layer, alpha in cells)
    return (
        "no winner was chosen: this sweep was resumed from a checkpoint, and "
        f"{len(cells)} of this concept's cell(s) ({named}) can be neither counted nor "
        "judged again. The run holds no score of theirs from the pinned judges "
        "that it can verify, and their replies are not kept whole in "
        f"{sweep_evidence.DEV_GENERATIONS_FILE}. No judging packet was issued for "
        "this concept, since judging the other cells could not complete it. Every "
        "row is kept in sweep.csv. Sweep again for a winner, or promote a cell by "
        "hand, with your reason")
