"""Read and verify sweep/evaluate judgment completion evidence.

A matching but invalid completion remains a refusal, never an absent result.
"""
from __future__ import annotations
import hashlib
import json
import os
from . import paths

JUDGMENT_MARKER_SCHEMA = 1

def verify_judgment_marker(run_dir: str, marker: dict, *, name: str,
                            sweep_jm: dict | None) -> None:
    """Strict verification of a completion record (engineer review
    2026-07-18, third pass): a marker is CANONICAL — it suppresses
    "awaiting" and projects conditions into the manifest — so a bare or
    altered one must never be trusted. Schema-versioned, bound to the
    experiment identity and the sweep's packet pin, and hash-linked to the
    run's own judgment artifacts. Raises ValueError naming the run."""
    run = os.path.basename(run_dir)

    def _refuse(why: str):
        raise ValueError(
            f"completion record in '{run}' failed verification ({why}) — "
            "an unverified judgment run is never canonical; inspect it by "
            "hand (completing again does not repair it: restore the run "
            "folder from an intact copy if you have one)")

    if marker.get("schema") != JUDGMENT_MARKER_SCHEMA:
        _refuse(f"schema {marker.get('schema')!r}, expected "
                f"{JUDGMENT_MARKER_SCHEMA}")
    if marker.get("experiment") != name:
        _refuse(f"experiment {marker.get('experiment')!r}, expected {name!r}")
    # FAIL CLOSED on missing sweep evidence (engineer review 2026-07-18,
    # fourth pass): no readable judging manifest means no pin to verify
    # against — an unverifiable record is never canonical.
    if sweep_jm is None:
        _refuse("the sweep run's judging manifest cannot be read — no "
                "packet pin to verify against")
    if marker.get("packetsSha256") != sweep_jm.get("packetsSha256"):
        _refuse("packet pin does not match the sweep's judging manifest")
    if marker.get("experimentHashAtJudgment") != sweep_jm.get("experimentHash"):
        _refuse("judgment epoch does not match the sweep's experiment hash")
    for artifact, key in (("judgments.jsonl", "judgmentsSha256"),
                          ("recommendations.json", "recommendationsSha256")):
        stamped = marker.get(key)
        if not stamped:
            _refuse(f"no {key} stamp")
        path = os.path.join(run_dir, artifact)
        try:
            with open(path, "rb") as handle:
                digest = hashlib.sha256(handle.read()).hexdigest()
        except OSError:
            _refuse(f"{artifact} is missing")
        if digest != stamped:
            _refuse(f"{artifact} does not hash to its stamp")



def sweep_judging_manifest(runs_root: str, sweep_run: str) -> dict | None:
    """``sweep_run``'s judging manifest, or None when unreadable — in which
    case the marker verifier REFUSES (fail closed): a completion record
    with no recoverable sweep evidence is never canonical."""
    try:
        with open(os.path.join(runs_root, sweep_run,
                               "judging-manifest.json"),
                  encoding="utf-8") as handle:
            loaded = json.load(handle)
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None



def accepted_judgments(name: str, sweep_run: str, runs_root: str) -> list[tuple[str, dict]]:
    """Every ``(run_dir, VERIFIED marker)`` that completes ``sweep_run``, in
    name order. There should be one; a writer stopped for longer than its
    claim lasts can leave a second. The rule for more than one is
    :func:`find_judgment_run`'s, and every reader uses it.

    A candidate that fails verification RAISES when no verified one comes
    before it: silently ignoring a corrupt canonical record would re-run
    judging on top of it. After a verified one it is no accepted judgment,
    and is passed over. Swift twin: ``AgentPromotion.acceptedJudgments``."""
    try:
        entries = sorted(os.listdir(runs_root))
    except OSError:
        return []
    found: list[tuple[str, dict]] = []
    for entry in entries:
        src = os.path.join(runs_root, entry, "judgment-source.json")
        if not os.path.exists(src):
            continue
        try:
            with open(src, encoding="utf-8") as handle:
                marker = json.load(handle)
        except (OSError, ValueError):
            # An unreadable marker cannot even say which sweep it refers
            # to: skip it (our own writer is atomic, so this is external
            # damage) rather than letting one damaged run anywhere under
            # runs/ block every unrelated completion (engineer review
            # 2026-07-18, fourth pass). Immutability means we never
            # overwrite it; a re-judge creates a fresh run.
            continue
        if not isinstance(marker, dict):
            continue  # damaged: it names no sweep, as an unreadable one
        if marker.get("sweepRun") != sweep_run:
            continue
        run_dir = os.path.join(runs_root, entry)
        try:
            verify_judgment_marker(
                run_dir, marker, name=name,
                sweep_jm=sweep_judging_manifest(runs_root, sweep_run))
        except ValueError:
            if found:
                continue
            raise
        found.append((run_dir, marker))
    return found


def _recommendations(run_dir: str) -> dict:
    try:
        with open(os.path.join(run_dir, "recommendations.json"),
                  encoding="utf-8") as handle:
            found = json.load(handle)
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _outcome(entry):
    """What two judgments must share to agree on a concept: the winning cell
    and its scores, or the reason no cell won."""
    if isinstance(entry, dict):
        return tuple(entry.get(key) for key in ("winningCell", "metrics", "control"))
    return entry if isinstance(entry, str) else None


def _number_text(value) -> str:
    """The shortest text that reads back as the same number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "?"
    return repr(float(value))


def _said(entry) -> str:
    """One judgment's result for a concept, in words."""
    if isinstance(entry, str):
        return f"no cell won ({entry})"
    if not isinstance(entry, dict):
        return "nothing is recorded"
    cell = entry.get("winningCell")
    cell = cell if isinstance(cell, dict) else {}
    layer = _number_text(cell.get("layer"))
    metrics = entry.get("metrics")
    score = metrics.get("judgeScore") if isinstance(metrics, dict) else None
    return (f"L{layer[:-2] if layer.endswith('.0') else layer} "
            f"α{_number_text(cell.get('alpha'))} (judgeScore {_number_text(score)})")


class ConflictingJudgments(ValueError):
    """A sweep has more than one accepted judgment and they disagree, so none
    is used automatically. All are kept as they are; a person chooses.
    ``judgments`` is ``[(judgment run, its recommendations)]``."""

    def __init__(self, sweep_run: str, judgments: list[tuple[str, dict]]):
        self.sweep_run = sweep_run
        self.judgments = judgments
        super().__init__(self.sentence())

    def concepts(self) -> list[str]:
        """The concepts they disagree on."""
        every = sorted({concept for _, entries in self.judgments for concept in entries})
        return [concept for concept in every
                if any(_outcome(entries.get(concept))
                       != _outcome(self.judgments[0][1].get(concept))
                       for _, entries in self.judgments[1:])]

    def sentence(self, subject: str | None = None) -> str:
        """Every folder, and what each says. Swift twin:
        ``AgentPromotion.JudgmentConflict.sentence``."""
        differing = self.concepts()
        said = [(run, ", and ".join(f"for '{concept}': {_said(entries.get(concept))}"
                                    for concept in differing))
                for run, entries in self.judgments]
        same = " (the recorded scores differ)" if len({text for _, text in said}) == 1 else ""
        subject = subject or f"sweep run '{self.sweep_run}'"
        return (f"{subject} has {len(said)} accepted "
                "judgments, and they disagree: "
                + "; ".join(f"judgment run '{run}' says {text}" for run, text in said)
                + same)

    def cells(self, concept: str) -> list[tuple]:
        """The ``(layer, alpha)`` each judgment chose for ``concept``, without
        repeats."""
        out: list[tuple] = []
        for _, entries in self.judgments:
            entry = entries.get(concept)
            cell = entry.get("winningCell") if isinstance(entry, dict) else None
            if isinstance(cell, dict) and (cell.get("layer"), cell.get("alpha")) not in out:
                out.append((cell.get("layer"), cell.get("alpha")))
        return out


def conflict_among(sweep_run: str, found: list) -> ConflictingJudgments | None:
    """The disagreement among a sweep's :func:`accepted_judgments`, or None."""
    if len(found) < 2:
        return None
    conflict = ConflictingJudgments(
        sweep_run, [(os.path.basename(run_dir), _recommendations(run_dir))
                    for run_dir, _ in found])
    return conflict if conflict.concepts() else None


def find_judgment_run(name: str, sweep_run: str,
                       root: str | None) -> tuple[str, dict] | None:
    """``(run_dir, VERIFIED marker)`` of the completed judgment run for
    ``sweep_run``, else None: the one rule every reader of a judged sweep
    uses. Several that agree on every concept count as the earliest
    (:func:`duplicates_note` says so); several that disagree RAISE
    :class:`ConflictingJudgments`, and so does a candidate that fails
    verification (:func:`accepted_judgments`)."""
    found = accepted_judgments(name, sweep_run, paths.runs_directory(root))
    if not found:
        return None
    conflict = conflict_among(sweep_run, found)
    if conflict is not None:
        raise conflict
    return found[0]


def duplicates_note(name: str, sweep_run, root: str | None) -> str | None:
    """What is said of a sweep with more than one accepted judgment, or None:
    which one counts where they agree, else the conflict. Never raises."""
    if not isinstance(sweep_run, str) or not sweep_run:
        return None
    try:
        find_judgment_run(name, sweep_run, root)
        found = accepted_judgments(name, sweep_run, paths.runs_directory(root))
    except ConflictingJudgments as conflict:
        return str(conflict)
    except ValueError:
        return None
    if len(found) < 2:
        return None
    runs = [os.path.basename(run_dir) for run_dir, _ in found]
    return (f"sweep run '{sweep_run}' has {len(runs)} accepted judgments, and they agree: "
            + ", ".join(f"'{run}'" for run in runs)
            + f". The earliest, '{runs[0]}', is the one used")



def evaluate_judging_manifest(runs_root: str,
                               evaluate_run: str) -> dict | None:
    """``evaluate_run``'s judging manifest, or None when unreadable — the
    verifier then REFUSES (fail closed, same rule as sweeps)."""
    try:
        with open(os.path.join(runs_root, evaluate_run,
                               "judging-manifest.json"),
                  encoding="utf-8") as handle:
            loaded = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(loaded, dict) or loaded.get("kind") != "evaluate":
        return None
    return loaded



def verify_evaluate_marker(run_dir: str, marker: dict, *, name: str,
                            eval_jm: dict | None) -> None:
    """Strict verification of an evaluate-judgment completion record —
    the same discipline as `verify_judgment_marker`: schema-versioned,
    bound to the experiment and the emission's packet pin + epoch, and
    hash-linked to the run's own artifacts. Raises ValueError."""
    run = os.path.basename(run_dir)

    def _refuse(why: str):
        raise ValueError(
            f"evaluate completion record in '{run}' failed verification "
            f"({why}) — an unverified judgment run is never canonical; "
            "inspect it by hand (completing again does not repair it: "
            "restore the run folder from an intact copy if you have one)")

    if marker.get("schema") != JUDGMENT_MARKER_SCHEMA:
        _refuse(f"schema {marker.get('schema')!r}, expected "
                f"{JUDGMENT_MARKER_SCHEMA}")
    if marker.get("kind") != "evaluate":
        _refuse(f"kind {marker.get('kind')!r}, expected 'evaluate'")
    if marker.get("experiment") != name:
        _refuse(f"experiment {marker.get('experiment')!r}, expected {name!r}")
    if eval_jm is None:
        _refuse("the evaluate run's judging manifest cannot be read — no "
                "packet pin to verify against")
    if marker.get("packetsSha256") != eval_jm.get("packetsSha256"):
        _refuse("packet pin does not match the evaluate run's judging "
                "manifest")
    if marker.get("experimentHashAtJudgment") != eval_jm.get("experimentHash"):
        _refuse("judgment epoch does not match the evaluate run's "
                "experiment hash")
    for artifact, key in (("judgments.jsonl", "judgmentsSha256"),
                          ("judge-report.json", "judgeReportSha256")):
        stamped = marker.get(key)
        if not stamped:
            _refuse(f"no {key} stamp")
        path = os.path.join(run_dir, artifact)
        try:
            with open(path, "rb") as handle:
                digest = hashlib.sha256(handle.read()).hexdigest()
        except OSError:
            _refuse(f"{artifact} is missing")
        if digest != stamped:
            _refuse(f"{artifact} does not hash to its stamp")



def find_evaluate_judgment_run(name: str, evaluate_run: str,
                                root: str | None) -> tuple[str, dict] | None:
    """``(run_dir, VERIFIED marker)`` of the completed judgment run for
    ``evaluate_run``, else None — unreadable unrelated markers skip, a
    matching candidate that fails verification RAISES (sweep rule)."""
    runs_root = paths.runs_directory(root)
    try:
        entries = sorted(os.listdir(runs_root))
    except OSError:
        return None
    for entry in entries:
        src = os.path.join(runs_root, entry, "judgment-source.json")
        if not os.path.exists(src):
            continue
        try:
            with open(src, encoding="utf-8") as handle:
                marker = json.load(handle)
        except (OSError, ValueError):
            continue
        if (marker.get("kind") != "evaluate"
                or marker.get("evaluateRun") != evaluate_run):
            continue
        run_dir = os.path.join(runs_root, entry)
        verify_evaluate_marker(
            run_dir, marker, name=name,
            eval_jm=evaluate_judging_manifest(runs_root, evaluate_run))
        return run_dir, marker
    return None
