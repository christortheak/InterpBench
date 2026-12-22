"""Sweep checkpoints, retained generations and deferred-judgment completion.

This owner never imports the task compatibility facade.
"""
from __future__ import annotations
import hashlib
import json
import os
import shlex
from datetime import datetime
from . import paths
from . import completion_claims
from . import condition_execution
from . import evaluation_evidence
from . import judgment_evidence
from . import lifecycle_gates
from . import manifest as manifest_module
from . import rubric_inputs
from . import run_artifacts
from . import run_epoch
from . import study_admission


def list_awaiting_judgment(name: str, root: str | None = None) -> list[dict]:
    """Sweep runs for ``name`` that emitted judging packets and have no
    completion run referencing them yet — what the app's "judge on this Mac"
    affordance lists."""
    runs_root = paths.runs_directory(root)
    try:
        entries = sorted(os.listdir(runs_root))
    except OSError:
        return []
    completed: set[str] = set()
    for entry in entries:
        src = os.path.join(runs_root, entry, "judgment-source.json")
        if not os.path.exists(src):
            continue
        try:
            with open(src, encoding="utf-8") as handle:
                marker = json.load(handle)
        except (OSError, ValueError):
            continue
        # Evaluate-judgment markers have their own scanner (kind-keyed);
        # a sweep marker carries no kind (pre-2026-07-19) or "sweep".
        if marker.get("kind") not in (None, "sweep"):
            continue
        sweep_ref = str(marker.get("sweepRun"))
        try:
            # Only a VERIFIED completion record suppresses "awaiting" —
            # a bare/altered marker must not hide judgable work (engineer
            # review 2026-07-18, third pass).
            judgment_evidence.verify_judgment_marker(
                os.path.join(runs_root, entry), marker, name=name,
                sweep_jm=judgment_evidence.sweep_judging_manifest(runs_root, sweep_ref))
        except ValueError:
            continue
        completed.add(sweep_ref)
    out: list[dict] = []
    for entry in entries:
        jm_path = os.path.join(runs_root, entry, "judging-manifest.json")
        if not os.path.exists(jm_path):
            continue
        try:
            with open(jm_path, encoding="utf-8") as handle:
                jm = json.load(handle)
        except (OSError, ValueError):
            continue
        if jm.get("experiment") != name or entry in completed:
            continue
        # Evaluate-awaiting runs share the artifact shape but have their own
        # scanner + completion verb; legacy manifests without a kind are
        # sweeps (the only kind that existed before 2026-07-19).
        if jm.get("kind", "sweep") != "sweep":
            continue
        out.append({
            "run": entry,
            "packetCount": jm.get("packetCount"),
            "judges": jm.get("judges"),
            "rubricFile": jm.get("rubricFile"),
            "rubricHash": jm.get("rubricHash"),
            "rubricTextSha256": jm.get("rubricTextSha256"),
            "rubric": jm.get("rubric"),
            "experimentHash": jm.get("experimentHash"),
            "packetsFile": jm.get("packetsFile"),
            "packetsSha256": jm.get("packetsSha256"),
        })
    return out


def _conditions_from_recommendations(run_dir: str) -> list[dict]:
    """The projection payload, RECONSTRUCTED from the judgment run's
    hash-verified ``recommendations.json`` (engineer review 2026-07-18,
    fourth pass): a marker-carried conditions list was an independent claim
    the verifier never bound to the judged artifacts — deriving conditions
    from the verified selection blocks makes them a pure function of the
    evidence. String entries (failures / gate refusals) project nothing."""
    with open(os.path.join(run_dir, "recommendations.json"),
              encoding="utf-8") as handle:
        recommendations = json.load(handle)
    out: list[dict] = []
    for concept, block in sorted((recommendations or {}).items()):
        if not isinstance(block, dict):
            continue
        cell = block.get("winningCell") or {}
        out.append({"name": f"{concept}-recommended",
                    "slots": [{"concept": concept,
                               "layer": cell.get("layer"),
                               "alpha": cell.get("alpha")}],
                    "bandWidth": 1, "alphaInNormUnits": True,
                    "selection": block})
    return out


def _projectable_conditions(run_dir: str, sweep_run: str, root) -> tuple[list, list]:
    """``(to write, held back)``: a judgment's recommended conditions, less
    those the answer rules hold back, which are never written and change
    nothing in the draft."""
    from . import held_sweep_conditions as held_mod
    sweep_directory = os.path.join(paths.runs_directory(root), sweep_run)
    usable: list = []
    held: list = []
    for condition in _conditions_from_recommendations(run_dir):
        (held if held_mod.projection_held(condition["selection"], sweep_directory)
         else usable).append(condition)
    return usable, held


def _record_judgment_replacements(manifest, run_dir, sweep_run, root) -> None:
    """Settle, before the judgment is sealed, which earlier sweeps'
    projections its own may replace: each one's name, source run, and content
    hash, from the draft the judgment's folder snapshots."""
    from . import held_sweep_conditions as held_mod
    if manifest.status != "draft":
        return
    usable, _ = _projectable_conditions(run_dir, sweep_run, root)
    standing = [held_mod.standing_condition(manifest.raw, c["name"]) for c in usable]
    held_mod.record_replaced(run_dir, sweep_run, [c for c in standing if c is not None])


def _project_judgment_conditions(name, manifest, run_dir, sweep_run, root, _log) -> None:
    """Apply a completed judgment run's recommended conditions to the DRAFT
    manifest. The first completion, its recovery after a crash, and any later
    repeat are this one step, and it changes the draft only where the draft
    still holds what the judgment found when it was sealed
    (``held_sweep_conditions.recorded_predecessors``): nothing under the name,
    or exactly the earlier projection it recorded. A draft that already holds
    the result is left alone, and so is one that holds anything newer or
    edited, which is said. The completed judgment's folder is only read; the
    payload comes from its verified recommendations, never from the marker."""
    from . import experiment_store
    from . import held_sweep_conditions as held_mod
    usable, held = _projectable_conditions(run_dir, sweep_run, root)
    if not usable and not held:
        # Nothing to write; what an earlier sweep left standing is still said.
        for note in judgment_draft_notes(name, run_dir, sweep_run, root):
            _log(note)
        return
    if manifest.status != "draft":
        _log(f"manifest is {manifest.status} — recommendations reported "
             "only (no conditions projected)")
        return
    # The judgment is sealed: a draft that cannot be written now is said, and
    # repeating completion writes it. It never fails the finished judgment.
    try:
        outcomes = experiment_store.project_sweep_conditions(
            name, usable, held_mod.recorded_predecessors(
                run_dir, sweep_run, [c["name"] for c in usable]), root)
    except Exception as exc:  # noqa: BLE001
        outcomes = {}
        _log(f"⚠︎ the draft could not be written: {exc}")
    for cname, outcome in outcomes.items():
        if outcome == experiment_store.PROJECTED:
            _log(f"recommended condition '{cname}' written into draft manifest")
    # Said of the draft as it now stands: a promotion is offered only where it
    # would be accepted.
    sweep_directory = os.path.join(paths.runs_directory(root), sweep_run)
    for condition in held:
        slot = condition["slots"][0]
        _log(held_mod.not_projected_line(
            name, slot["concept"], slot["layer"], slot["alpha"], sweep_run,
            held_mod.promotable(name, sweep_directory, root)))
    for note in judgment_draft_notes(name, run_dir, sweep_run, root):
        _log(note)


def read_recommendations(run_dir: str) -> dict:
    """A finished sweep's (or judgment's) ``recommendations.json``; empty where
    it is missing, as after a cancelled sweep, or cannot be read."""
    try:
        with open(os.path.join(run_dir, "recommendations.json"),
                  encoding="utf-8") as handle:
            found = json.load(handle)
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def judgment_draft_notes(name, run_dir, sweep_run, root) -> list[str]:
    """``held_sweep_conditions.draft_notes`` for a completed judgment."""
    from . import held_sweep_conditions as held_mod
    found = read_recommendations(run_dir)
    duplicates = judgment_evidence.duplicates_note(name, sweep_run, root)
    return held_mod.draft_notes(
        name, found, sweep_run, root, judged_in=run_dir,
        unwritten=held_mod.recorded_predecessors(
            run_dir, sweep_run, [f"{concept}-recommended" for concept in found])) + (
                [duplicates] if duplicates is not None else [])


def _context_counts(info: dict) -> dict:
    """A selection-context entry's answered counts as ``SweepCell`` /
    ``BaselineCell`` keywords; none when it carries none."""
    if info.get(ROW_ANSWERS_UNKNOWN_KEY) is True:
        return {"answers_unknown": True}
    if info.get("devGenerations") is None:
        return {}
    return {"answered": int(info["answeredDevGenerations"]),
            "generations": int(info["devGenerations"])}


class SweepCompletionConflict(lifecycle_gates.LifecycleValueError):
    """This completion cannot be accepted because of another one of the same
    sweep: a different judgment already stands, or one is still at work.
    ``accepted_run`` names the one that stands."""
    accepted_run: str | None = None


def _completion_command(name: str, sweep_run: str, judgments: str) -> str:
    return (f"steerlab-server experiment complete-sweep-judgment {name} "
            f"--awaiting-run {sweep_run} --judgments {judgments}")


def _accepted_at(run_directory: str) -> str:
    """When an accepted judgment was made: the time its folder is named for
    (a copy keeps it), else when its marker was written."""
    stamp = os.path.basename(run_directory).split("-", 1)[0]
    try:
        made = datetime.strptime(stamp[:15], "%Y%m%dT%H%M%S")
        return made.strftime("%Y-%m-%d %H:%M:%S UTC")
    except ValueError:
        return completion_claims.utc(os.path.getmtime(
            os.path.join(run_directory, "judgment-source.json")))


def _require_accepted_answers(name, sweep_run, run_directory, judgments, _log) -> None:
    """A sweep has one accepted judgment. ``judgments`` may repeat it: every
    winner given is the one it records. Any other answer is refused, never
    dropped behind a success."""
    accepted = {}
    with open(os.path.join(run_directory, "judgments.jsonl"), encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                accepted[(row.get("packetID"), row.get("judge"))] = row
    different, reworded = 0, False
    for row in judgments:
        row = row if isinstance(row, dict) else {}
        stands = accepted.get((str(row.get("packetID") or ""), str(row.get("judge") or "")))
        if stands is None or stands.get("winner") != row.get("winner"):
            different += 1
        elif any(row.get(key) is not None and row[key] != stands.get(key)
                 for key in ("confidence", "judgment")):
            reworded = True
    if not different:
        if reworded:
            _log("the winners are the accepted judgment's; the confidence or reasons "
                 "given with them differ, and were not recorded")
        return
    judged = os.path.basename(run_directory)
    file = shlex.quote(os.path.join(run_directory, "judgments.jsonl"))
    conflict = SweepCompletionConflict(
        f"sweep run '{sweep_run}' already has an accepted judgment, run '{judged}', "
        f"made {_accepted_at(run_directory)}, and {different} of the {len(judgments)} "
        "answers given here differ from it. A sweep has one accepted judgment: that one "
        "stands, and nothing was written from these answers",
        repair=f"Read the accepted result in {judged}/recommendations.json. If the draft "
               "does not hold it yet, write it by completing with the accepted answers: "
               f"{_completion_command(name, sweep_run, file)}. To judge again, sweep "
               f"again and judge the new run: steerlab-server experiment sweep {name}")
    conflict.accepted_run = judged
    raise conflict


def _judgments_disagree(name, sweep_run, conflict, root,
                        sealed: str | None = None) -> SweepCompletionConflict:
    """The refusal where a sweep's accepted judgments disagree. ``sealed`` is
    the folder this completion itself added, when it was the second."""
    from . import held_sweep_conditions as held_mod
    promoting = held_mod.promotable(
        name, os.path.join(paths.runs_directory(root), sweep_run), root)
    return SweepCompletionConflict(
        f"{conflict}. None of them is used automatically, and all are kept as they are. "
        + ("Nothing was written from the answers given here" if sealed is None else
           f"This completion was overtaken as it finished: its own judgment is '{sealed}', "
           "and nothing was written from it into the draft"),
        repair="Completing again cannot settle it. " + "; ".join(
            held_mod.conflict_choices(name, concept, conflict, root,
                                      sweep_run=sweep_run, promoting=promoting)
            for concept in conflict.concepts()))


def _completion_in_progress(name, sweep_run, held) -> SweepCompletionConflict:
    until = completion_claims.utc(held.since + completion_claims.STALE_SECONDS)
    return SweepCompletionConflict(
        f"another completion of sweep run '{sweep_run}' ({held.who()}, begun "
        f"{completion_claims.utc(held.since)}) had not finished after "
        f"{completion_claims.WAIT_SECONDS:g} seconds. Nothing was written from the "
        "answers given here",
        repair="Run the same command again when it has finished: "
               f"{_completion_command(name, sweep_run, '<reviewed-file>')}. If it was "
               f"stopped, there is nothing to clean up: its claim no longer counts after "
               f"{until}")


def complete_sweep_judgment(name: str, sweep_run: str, judgments: list,
                            root: str | None = None, log=None) -> str:
    """Phase 2 of a two-phase (deferred, Claude-judged) sweep: verify the
    judgment set against the sweep's pinned packets and the experiment
    EPOCH, replay the judgeScore selection exactly as the inline path
    computes it, write an immutable judgment run directory, and append
    ``<concept>-recommended`` to a DRAFT manifest.

    CPU-only by construction (no model, no credential) — it runs on the
    controller. Refusals are exhaustive because judgments arrive from
    outside the run's own process: unknown packets, unpinned judges,
    duplicate or missing (packet × judge) pairs, packet-file drift, and
    manifest-epoch drift each name themselves.

    One completion of a sweep runs at a time, across processes
    (``completion_claims``), from the look for an earlier accepted judgment
    to the draft write. One that waited finds what the other accepted."""
    _log = log or print
    if not sweep_run or "/" in sweep_run or os.sep in sweep_run \
            or sweep_run in (".", ".."):
        raise ValueError(f"bad sweep run name {sweep_run!r}")
    manifest_module.Manifest.load(name, root)  # a study that is not here claims nothing
    try:
        with completion_claims.hold(
                root or paths.project_root(), sweep_run,
                waiting=lambda held: _log(
                    f"another completion of sweep run '{sweep_run}' is in progress "
                    f"({held.who()}); waiting up to "
                    f"{completion_claims.WAIT_SECONDS:g} seconds for it")) as claim:
            return _complete_claimed(name, sweep_run, judgments, root, _log, claim)
    except completion_claims.StillHeld as held:
        raise _completion_in_progress(name, sweep_run, held) from None


def _complete_claimed(name, sweep_run, judgments, root, _log, claim) -> str:
    """:func:`complete_sweep_judgment`, holding the sweep's claim."""
    from . import sweep_handover
    from . import sweep_selection as sel
    manifest = manifest_module.Manifest.load(name, root)
    study_admission.verify_or_warn(manifest, root)
    # IDEMPOTENT: if this sweep's judgment run already exists, the judging
    # is done — re-running completion with its answers only heals the
    # manifest PROJECTION
    # (recovery from a crash between the marker and the appends). The epoch
    # gate below is deliberately skipped here: the appends themselves
    # change the manifest hash, and the epoch was proven before the first
    # write (stamped in the marker for audit).
    try:
        existing = judgment_evidence.find_judgment_run(name, sweep_run, root)
    except judgment_evidence.ConflictingJudgments as conflict:
        raise _judgments_disagree(name, sweep_run, conflict, root) from None
    if existing is not None:
        run_directory, _marker = existing
        _require_accepted_answers(name, sweep_run, run_directory, judgments, _log)
        _project_judgment_conditions(name, manifest, run_directory,
                                     sweep_run, root, _log)
        _log(f"sweep judgment already completed → {run_directory} "
             "(projection verified)")
        return run_directory
    runs_root = paths.runs_directory(root)
    sweep_dir = os.path.join(runs_root, sweep_run)
    jm_path = os.path.join(sweep_dir, "judging-manifest.json")
    if not os.path.exists(jm_path):
        raise ValueError(
            f"run '{sweep_run}' has no judging-manifest.json — not an "
            "awaiting-judgment sweep run")
    with open(jm_path, encoding="utf-8") as handle:
        jm = json.load(handle)
    if jm.get("experiment") != name:
        raise ValueError(
            f"run '{sweep_run}' belongs to experiment "
            f"'{jm.get('experiment')}', not '{name}'")
    # The manifest must name the run directory it lives in (engineer review
    # 2026-07-18, emission-pin pass) — a copied/renamed awaiting dir must
    # not complete under another run's identity.
    if jm.get("sweepRun") != sweep_run:
        raise ValueError(
            f"the judging manifest names sweep run '{jm.get('sweepRun')}' "
            f"but lives in '{sweep_run}' — refusing a relocated awaiting "
            "run")
    live_hash = manifest.content_hash()
    if jm.get("experimentHash") != live_hash:
        raise ValueError(
            f"experiment epoch mismatch: the sweep ran under manifest hash "
            f"{str(jm.get('experimentHash'))[:12]}… but '{name}' now hashes "
            f"{live_hash[:12]}… — judgments cannot complete a selection for "
            "a drifted manifest (duplicate the experiment and re-sweep)")
    def _verify_pinned_file(path: str, stamped: str | None,
                            what: str) -> bytes:
        if not stamped:
            raise ValueError(
                f"the judging manifest carries no hash for {what} — this "
                "awaiting run predates full artifact pinning; re-sweep")
        with open(path, "rb") as handle:
            data = handle.read()
        digest_ = hashlib.sha256(data).hexdigest()
        if digest_ != stamped:
            raise ValueError(
                f"{what} drifted since emission (sha256 mismatch) — the "
                "sweep run directory must be immutable; re-sweep")
        return data

    # EVERY interpretation artifact verifies against its emission pin
    # (engineer review 2026-07-18): packets alone were not enough — the map
    # decides orientation/cell identity and the selection context decides
    # constraints, so either could flip the selected agent silently.
    packets_path = os.path.join(
        sweep_dir, jm.get("packetsFile") or "judging-packets.jsonl")
    _verify_pinned_file(packets_path, jm.get("packetsSha256"),
                        "the judging packets file")
    with open(packets_path, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    map_bytes = _verify_pinned_file(
        os.path.join(sweep_dir, "judging-map.json"), jm.get("mapSha256"),
        "the judging map")
    packet_map = json.loads(map_bytes.decode("utf-8"))["packets"]
    ctx_bytes = _verify_pinned_file(
        os.path.join(sweep_dir, "deferred-selection.json"),
        jm.get("selectionContextSha256"), "the deferred selection context")
    ctx = json.loads(ctx_bytes.decode("utf-8"))

    # The rubric and the judge panel come from the LIVE manifest (the epoch
    # check above proved it identical to sweep time) — the judging
    # manifest's copies must agree, or something was edited in place.
    if jm.get("rubricHash") != manifest.judge_rubric_hash:
        raise ValueError(
            "the judging manifest's rubric hash does not match the "
            "manifest's pinned judgeRubricHash — re-sweep")
    rubric_inputs.resolve_rubric(manifest, root, lambda *_: None)  # file-drift check
    # The EMITTED panel is authoritative for models (engineer review
    # 2026-07-18, third pass): re-normalizing the live manifest here would
    # resolve empty models against the server's CURRENT env default
    # (STEERLAB_JUDGE_MODEL), refusing valid judgments if it changed
    # between sweep and completion. The epoch gate already proved the live
    # manifest byte-identical to sweep time, so only structure is compared;
    # an EXPLICIT live model must match the pin, an empty one accepts the
    # value emission resolved.
    live_raw = [dict(j or {}) for j in (manifest.raw.get("judges") or [])]
    jm_judges = [dict(j or {}) for j in (jm.get("judges") or [])]
    if len(live_raw) != len(jm_judges):
        raise ValueError(
            "the judging manifest's judge panel does not match the live "
            "manifest's pinned judges — re-sweep")
    pinned_model_by_judge: dict[str, str] = {}
    pinned_provider_by_judge: dict[str, str | None] = {}
    for raw_j, pinned in zip(live_raw, jm_judges):
        if (str(raw_j.get("name")) != str(pinned.get("name"))
                or (raw_j.get("kind") or "claude")
                != (pinned.get("kind") or "claude")):
            raise ValueError(
                "the judging manifest's judge panel does not match the "
                "live manifest's pinned judges — re-sweep")
        declared = str(raw_j.get("model") or "").strip()
        if declared and declared != str(pinned.get("model")):
            raise ValueError(
                f"judge '{raw_j.get('name')}' declares model '{declared}' "
                f"but the sweep pinned '{pinned.get('model')}' — re-sweep")
        declared_provider = str(raw_j.get("provider") or "").strip()
        if declared_provider and declared_provider != str(
                pinned.get("provider") or ""):
            raise ValueError(
                f"judge '{raw_j.get('name')}' declares provider "
                f"'{declared_provider}' but the sweep pinned "
                f"'{pinned.get('provider')}' — re-sweep")
        pinned_model_by_judge[str(pinned.get("name"))] = \
            str(pinned.get("model"))
        pinned_provider_by_judge[str(pinned.get("name"))] = (
            str(pinned.get("provider") or "").strip() or None
            if (pinned.get("kind") or "claude") == "openrouter" else None)

    spec = manifest.raw.get("sweep") or {}
    criterion = sel.resolve_selection(spec.get("selection"))
    if criterion.metric != "judgeScore":
        raise ValueError(
            f"live selection criterion is '{criterion.metric}', but the "
            "awaiting run judged 'judgeScore' — the manifest drifted")
    judge_names = set(pinned_model_by_judge)

    seen: dict[tuple[str, str], str] = {}
    for row in judgments:
        row = row or {}
        pid = str(row.get("packetID") or "")
        judge = str(row.get("judge") or "")
        winner = row.get("winner")
        if pid not in packet_map:
            raise ValueError(f"judgment for unknown packet '{pid[:16]}…'")
        if judge not in judge_names:
            raise ValueError(
                f"judgment by unpinned judge {judge!r} — the sweep pinned "
                f"{sorted(judge_names)}")
        if winner not in ("A", "B", "tie"):
            raise ValueError(
                f"judgment winner must be 'A', 'B', or 'tie', got {winner!r}")
        # The model is pinned at EMISSION; every judgment must carry it and
        # match it (engineer review 2026-07-18, second pass — a recorded
        # string is provenance only if it is verified).
        model = str(row.get("model") or "").strip()
        if not model:
            raise ValueError(
                f"judgment by {judge!r} carries no model — the judging "
                "client must stamp the pinned Claude model (update the app)")
        if model != pinned_model_by_judge.get(judge):
            raise ValueError(
                f"judge {judge!r} judged with model '{model}' but the sweep "
                f"pinned '{pinned_model_by_judge.get(judge)}' — refusing")
        provider = evaluation_evidence.verify_judgment_provider(
            row, judge, pinned_provider_by_judge.get(judge))
        confidence, verdict = evaluation_evidence.verified_judgment_payload(row, judge, winner)
        key = (pid, judge)
        if key in seen:
            raise ValueError(
                f"duplicate judgment for packet '{pid[:16]}…' by {judge!r}")
        seen[key] = (winner, row.get("model"), provider, confidence, verdict)
    expected = len(packet_map) * len(judge_names)
    if len(seen) != expected:
        raise ValueError(
            f"incomplete judgments: {len(seen)} of {expected} "
            "(packet × judge) pairs — every pinned judge must judge every "
            "packet")

    # Scores per (concept, kind, layer, alpha) — the inline mapping exactly:
    # tie 0.5; baseline wins 0.0; the steered/control text wins 1.0.
    buckets: dict[tuple, list[float]] = {}
    for (pid, judge), (winner, _model, _provider, _conf, _verdict) \
            in seen.items():
        meta = packet_map[pid]
        if winner == "tie":
            score = 0.5
        else:
            score = 0.0 if (winner == "A") == bool(meta["baselineIsA"]) else 1.0
        key = (meta["concept"], meta["kind"], int(meta["layer"]),
               float(meta["alpha"]))
        buckets.setdefault(key, []).append(score)

    objective_stub = sel.ResolvedObjective(
        metric="judgeScore", judge_rubric_file=jm.get("rubricFile"),
        judge_rubric_hash=jm.get("rubricHash"),
        judges=tuple(jm.get("judges") or ()))
    # PHASE A — compute every concept's outcome IN MEMORY (engineer review
    # 2026-07-18: completion must be transactional — a failure on the last
    # concept must not leave earlier conditions appended or a completion
    # marker hiding an unfinished run). No filesystem or manifest write
    # happens until every concept has an answer.
    recommendations: dict = {}
    for concept_name, cinfo in sorted((ctx.get("concepts") or {}).items()):
        base_info = cinfo["baseline"]
        baseline = sel.BaselineCell(
            metric=sel.baseline_metric("judgeScore",
                                       float(base_info["markerDensity"])),
            distinct2=float(base_info["distinct2"]),
            battery_accuracy=float(base_info["batteryAccuracy"]),
            **_context_counts(base_info))
        cells: list[sel.SweepCell] = []
        carried: list[dict] = []
        for c in cinfo["cells"]:
            scores = list(buckets.get(
                (concept_name, "cell", int(c["layer"]), float(c["alpha"]))) or [])
            # A reasoning sweep's pairs whose steered side wrote no answer
            # were never emitted: each scores 0.0 once per judge, as the
            # inline path scores it (``sweep_judging.no_answer_pair_score``).
            scores += [0.0] * (int(c.get("pairsSteeredNoAnswer") or 0)
                               * len(judge_names))
            # A cell judged inline before the sweep was resumed without its
            # judge credential has no packet; its recorded score counts.
            inline_score = sweep_handover.carried_score(c, concept_name, jm)
            if inline_score is not None:
                carried.append({"layer": int(c["layer"]), "alpha": float(c["alpha"])})
            elif not scores:
                raise ValueError(
                    f"no judgments for cell {concept_name} L{c['layer']} "
                    f"α{c['alpha']:g}")
            cells.append(sel.SweepCell(
                layer=int(c["layer"]), alpha=float(c["alpha"]),
                metric=(inline_score if inline_score is not None
                        else sum(scores) / len(scores)),
                distinct2=float(c["distinct2"]),
                battery_accuracy=float(c["batteryAccuracy"]),
                # A deferred context written before the words field leaves
                # the length unrecorded — the winner's lengthInflated stamp
                # is then absent rather than invented.
                words=(float(c["words"])
                       if c.get("words") is not None else None),
                # A reasoning sweep's answered counts; absent on a sweep that
                # does not reason, and on a context written before them.
                **_context_counts(c)))
        marks = cinfo.get(sweep_handover.MARKS_KEY) or {}
        best = sel.select_cell(cells, baseline, criterion)
        if best is None:
            # Say WHICH gate refused. "Capability/coherence" is one of two
            # possible reasons and often the wrong one — a grid whose cells
            # are all eligible but none of which beats the baseline objective
            # is a different result entirely, and reporting it as a gate
            # failure sends the researcher to loosen a tolerance that was
            # never binding.
            recommendations[concept_name] = sel.no_selection_reason(
                cells, baseline, criterion) + str(marks.get("reason") or "")
            # Phase A only validates and derives the result. The inline
            # sweep's progress writer is not in scope here, and its source
            # run is immutable. Phase B persists this refusal alongside
            # every other recommendation in the new judgment run.
            _log(f"{concept_name}: {recommendations[concept_name]}")
            continue
        control_info = None
        if criterion.matched_norm_random_margin is not None:
            cscores = list(buckets.get(
                (concept_name, "control", best.layer, best.alpha)) or [])
            for control in cinfo.get("controls") or []:
                if (int(control["layer"]), float(control["alpha"])) == \
                        (best.layer, best.alpha):
                    cscores += [0.0] * (int(control.get("pairsSteeredNoAnswer")
                                            or 0) * len(judge_names))
            if not cscores:
                raise ValueError(
                    f"missing control judgments for the winning cell "
                    f"{concept_name} L{best.layer} α{best.alpha:g}")
            control_metric = sum(cscores) / len(cscores)
            control_info = {"type": "randomMatchedNorm",
                            "metricValue": control_metric,
                            "margin": criterion.matched_norm_random_margin,
                            "randomVectorAlgorithm": condition_execution.RANDOM_VECTOR_ALGORITHM}
            if not sel.control_passes(best.metric, control_metric,
                                      criterion.matched_norm_random_margin):
                message = sel.control_failure_message(
                    best.metric, control_metric,
                    criterion.matched_norm_random_margin) + str(marks.get("reason") or "")
                recommendations[concept_name] = message
                _log(f"{concept_name}: {message}")
                continue
        selection_block: dict = {
            "sweepRun": sweep_run,
            "judgedOn": "client",
            "packetsSha256": digest,
            "criterion": criterion.to_dict(objective_stub),
            "devPromptsHash": ctx.get("devPromptsHash"),
            "winningCell": {"layer": best.layer, "alpha": best.alpha},
            "metrics": {"judgeScore": best.metric,
                        "baselineJudgeScore": baseline.metric,
                        "distinct2": best.distinct2,
                        "batteryAccuracy": best.battery_accuracy,
                        "baselineBatteryAccuracy": baseline.battery_accuracy,
                        # Same report pair the inline path stamps — the
                        # coherence gate's own evidence, in the metrics the
                        # promotion certificate copies.
                        **sel.selection_report_metrics(
                            best.distinct2, baseline.distinct2, best.words,
                            (float(base_info["words"])
                             if base_info.get("words") is not None
                             else None))},
        }
        selection_block.update(sel.answer_evidence(best, cells, baseline))
        if control_info is not None:
            selection_block["control"] = control_info
        if carried:
            selection_block[sweep_handover.CARRIED_CELLS_KEY] = carried
        selection_block.update(marks.get("block") or {})
        recommendations[concept_name] = selection_block
    # Concepts that needed no judging here, kept out of the draft until now
    # so the packets stayed bound to one study.
    finished = ctx.get(sweep_handover.FINISHED_KEY) or {}

    # PHASE B — writes, completion marker LAST: the awaiting-run scanner
    # keys on judgment-source.json, so it must exist only once everything
    # else (run artifacts + manifest appends) has landed. A crash anywhere
    # earlier leaves the run honestly "awaiting" and re-judgeable.
    run_directory = paths.make_unique_run_directory(
        f"exp-{name}-sweep-judgment", root)
    judgment_run = os.path.basename(run_directory)
    for block in recommendations.values():
        if isinstance(block, dict):
            block["judgmentRun"] = judgment_run
    recommendations.update(finished)
    run_artifacts.write_config_snapshot(manifest, run_directory, "sweep-judgment")
    with open(os.path.join(run_directory, "judgments.jsonl"), "w",
              encoding="utf-8") as handle:
        for (pid, judge), (winner, judge_model, judge_provider,
                           confidence, verdict) in sorted(seen.items()):
            meta = packet_map[pid]
            record = {"packetID": pid, "judge": judge, "winner": winner,
                      **{k: meta[k] for k in ("concept", "kind", "layer",
                                              "alpha", "item",
                                              "baselineIsA")}}
            if judge_model:
                # The RESOLVED Anthropic model the Mac judged with —
                # provenance, so a defaulted model is a recorded fact.
                record["judgeModel"] = str(judge_model)
            if judge_provider:
                # The VERIFIED serving provider (openrouter judges) — the
                # per-judgment stamp completion just checked against the
                # emission pin.
                record["judgeProvider"] = str(judge_provider)
            if confidence is not None:
                record["confidence"] = confidence
            if verdict is not None:
                # The judge's FULL verdict (winner-only closure 2026-07-20):
                # the same object the inline path records as "judgment",
                # winner-consistency-verified above. Absent on rows from
                # older judging clients — winner remains the selection input.
                record["judgment"] = verdict
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    with open(os.path.join(run_directory, "recommendations.json"), "w",
              encoding="utf-8") as handle:
        json.dump(recommendations, handle, indent=2, sort_keys=True)
    # What this judgment may replace in the draft is settled here, before the
    # marker seals the folder; nothing is written into it afterwards.
    _record_judgment_replacements(manifest, run_directory, sweep_run, root)
    # The marker lands BEFORE the draft changes: the judgment run is
    # canonical, and the draft's conditions are a recoverable projection of
    # it — a crash in between heals by repeating completion (above).
    def _artifact_sha(filename: str) -> str:
        with open(os.path.join(run_directory, filename), "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()

    marker = {"schema": judgment_evidence.JUDGMENT_MARKER_SCHEMA,
              "experiment": name,
              "sweepRun": sweep_run, "packetsSha256": digest,
              "experimentHashAtJudgment": live_hash,
              "judgmentsSha256": _artifact_sha("judgments.jsonl"),
              "recommendationsSha256": _artifact_sha("recommendations.json")}
    replaced = run_epoch.replaced_file_sha256(run_directory)
    if replaced is not None:
        marker[run_epoch.REPLACED_STAMP] = replaced
    marker_path = os.path.join(run_directory, "judgment-source.json")
    tmp_marker = marker_path + ".tmp"
    with open(tmp_marker, "w", encoding="utf-8") as handle:
        json.dump(marker, handle, indent=2, sort_keys=True)
    if not claim.held():
        # Stopped for so long that another completion took over: this folder
        # stays without its marker, which no reader takes for a judgment.
        os.remove(tmp_marker)
        raise SweepCompletionConflict(
            f"this completion of sweep run '{sweep_run}' was stopped for more than "
            f"{completion_claims.STALE_SECONDS / 60:g} minutes, and another one took "
            f"over. Nothing was accepted from it: its folder '{judgment_run}' has no "
            "judgment-source.json, so it is not read as a judgment",
            repair="Run the same command again; it finds what the other completion "
                   "accepted: "
                   + _completion_command(name, sweep_run, "<reviewed-file>"))
    os.replace(tmp_marker, marker_path)  # atomic: canonical or absent
    # A writer that was stopped between the check above and the rename can be
    # the second to seal. Nothing is written into the draft where the two
    # disagree; where they agree, the earliest is the one used.
    try:
        accepted, _ = judgment_evidence.find_judgment_run(name, sweep_run, root)
    except judgment_evidence.ConflictingJudgments as conflict:
        raise _judgments_disagree(name, sweep_run, conflict, root,
                                  sealed=judgment_run) from None
    if os.path.basename(accepted) != judgment_run:
        run_directory = accepted
    _project_judgment_conditions(name, manifest, run_directory, sweep_run,
                                 root, _log)
    _log(f"sweep judgment completed → {run_directory}")
    return run_directory


def sweep_progress_path(run_directory: str) -> str:
    return os.path.join(run_directory, "sweep-progress.jsonl")


#: The sweep's qualitative record: one JSON line per dev-prompt generation
#: ({kind, concept, layer, alpha, promptIndex, text}), appended durably as
#: each text is generated. Before this file existed the only prose evidence a
#: sweep left behind was the 160-char log previews — an entire dose ladder's
#: generations were unreadable after the fact. Swift twin:
#: ``SweepRunCatalog.devGenerationsFile``.
DEV_GENERATIONS_FILE = "dev-generations.jsonl"


#: Per-record bound on the persisted text. Dev generations are short by
#: construction (the sweep spec's maxTokens, default 80), so this is a
#: safety rail against a decohered cell looping forever, not a working
#: limit; a capped record carries ``truncated: true``.
DEV_GENERATION_TEXT_LIMIT = 20_000


def _dev_generations_path(run_directory: str) -> str:
    return os.path.join(run_directory, DEV_GENERATIONS_FILE)


def _dev_generation_key(record: dict) -> tuple:
    return (record.get("kind"), record.get("concept"),
            int(record["layer"]), float(record["alpha"]),
            int(record["promptIndex"]))


def load_dev_generation_keys(run_directory: str) -> set:
    """Keys already durable in ``dev-generations.jsonl`` — a resumed sweep
    regenerates some texts it already recorded (a judgeScore resume even
    regenerates the baseline), and the record must not duplicate them.
    Malformed lines (a kill mid-write) are skipped, never fatal: this file
    is a prose record, not a ledger anything resumes from."""
    keys: set = set()
    try:
        with open(_dev_generations_path(run_directory),
                  encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    keys.add(_dev_generation_key(entry))
                except (json.JSONDecodeError, TypeError, ValueError, KeyError):
                    continue
    except OSError:
        pass
    return keys


def append_dev_generation(run_directory: str, *, kind: str, concept,
                           layer: int, alpha: float, prompt_index: int,
                           text: str, seen: set | None = None,
                           answer_status: str | None = None) -> None:
    """Durably append one dev generation (flush + fsync, like the progress
    journal): the texts ARE the sweep's qualitative evidence, and a walltime
    kill must not reduce a dose ladder's prose record to log previews.

    ``answer_status`` (``answer_reading``'s status) is recorded as
    ``answerStatus`` on a sweep whose generations reason, and only there: a
    row of a sweep that does not reason keeps its keys."""
    record = {"kind": kind, "concept": concept, "layer": int(layer),
              "alpha": float(alpha), "promptIndex": int(prompt_index),
              "text": text}
    if answer_status is not None:
        record["answerStatus"] = answer_status
    if len(text) > DEV_GENERATION_TEXT_LIMIT:
        record["text"] = text[:DEV_GENERATION_TEXT_LIMIT]
        record["truncated"] = True
    if seen is not None:
        key = _dev_generation_key(record)
        if key in seen:
            return
        seen.add(key)
    with open(_dev_generations_path(run_directory), "a",
              encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_sweep_progress(run_directory: str) -> tuple[list[dict], dict]:
    """(completed grid rows, completed per-concept recommendation blocks)
    from a checkpointed sweep's durable progress log. Torn trailing lines
    (a kill mid-write) are dropped — every complete line was flushed before
    the work it records was counted."""
    rows: list[dict] = []
    recommendations: dict = {}
    try:
        with open(sweep_progress_path(run_directory), encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    break  # torn tail — everything after is unaccounted work
                if entry.get("kind") == "row":
                    rows.append(entry["row"])
                elif entry.get("kind") == "recommendation":
                    recommendations[entry["concept"]] = entry["block"]
    except OSError:
        pass
    return rows, recommendations


# --- answers of rows written before a sweep counted them ---------------------


#: The progress-journal row key (and ``sweep-answers.json`` cell key) that
#: marks answered counts read from the row's retained development texts at a
#: later continuation or promotion, because the engine that generated the row
#: did not count them.
ANSWERS_FROM_TEXT_KEY = "answersReadFromRetainedText"


def load_dev_generations(run_directory: str) -> dict:
    """Every retained development generation, by
    ``(kind, concept, layer, alpha, promptIndex)``. The first record of a key
    wins, as :func:`append_dev_generation` keeps only the first; malformed
    lines are skipped, as :func:`load_dev_generation_keys` skips them."""
    records: dict = {}
    try:
        with open(_dev_generations_path(run_directory),
                  encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    # A kind or concept that is a list or an object makes no
                    # key (unhashable): that line is skipped like any other.
                    records.setdefault(_dev_generation_key(entry), entry)
                except (json.JSONDecodeError, TypeError, ValueError, KeyError,
                        AttributeError):
                    continue
    except OSError:
        pass
    return records


def retained_reading_facts(run_directory: str):
    """What reading a reasoning sweep's retained texts needs to know
    (``answer_reading.RunFacts``): that the generations reasoned, and
    whether the template opened the reasoning block in the prompt, from the
    run's own capability stamp (``notes.modelCapabilities``), unknown when
    the run has none. A reply with no tag at all is then not settled by its
    text, and stays unknown (``answer_reading._unsettled``'s rule)."""
    from . import answer_reading, prompt_render
    opens = None
    try:
        with open(os.path.join(run_directory, "config.json"),
                  encoding="utf-8") as handle:
            notes = json.load(handle).get("notes")
        found = notes.get("modelCapabilities", {}).get("thinkOpenInPrompt")
        opens = found if isinstance(found, bool) else None
    except (OSError, ValueError, AttributeError):
        opens = None
    return answer_reading.RunFacts(effort=prompt_render.LEGACY_THINKING_EFFORT,
                                   opens_in_prompt=opens)


def retained_answer_counts(generations: dict, *, kind: str, concept,
                           layer: int, alpha: float, prompt_count: int,
                           facts) -> dict | None:
    """``{"answered", "generations"}`` for one cell (or the baseline: kind
    ``baseline``, no concept, layer -1) of a reasoning sweep whose engine did
    not count its answers, read from the cell's retained development texts
    by the shared answer reading (``answer_reading.of_record``, by text, with
    the record's own finish reason where it has one).

    None when the answers cannot be established: a prompt's text is not
    retained, was capped (``truncated``), or the shared reader calls its
    reading unsettled. Never a guess."""
    from . import answer_reading, truncation_gate
    if prompt_count < 1:
        return None
    answered = 0
    for index in range(prompt_count):
        try:
            record = generations.get((kind, concept, int(layer), float(alpha), index))
        except TypeError:  # a concept that makes no key: nothing retained
            return None
        if not isinstance(record, dict):
            return None
        status = record.get(answer_reading.STATUS_KEY)
        if isinstance(status, str) and status in answer_reading.STATUSES:
            # Read from the whole reply when it was generated: that reading
            # wins, whether or not the retained text was capped.
            answered += status == answer_reading.ANSWERED
            continue
        text = record.get("text")
        if record.get("truncated") is True or not isinstance(text, str):
            return None
        stored = {"output": text}
        if isinstance(record.get(truncation_gate.RECORD_KEY), str):
            stored[truncation_gate.RECORD_KEY] = record[truncation_gate.RECORD_KEY]
        reading = answer_reading.of_record(stored, facts)
        if reading.unsettled is not None or reading.status is None:
            return None
        answered += reading.has_answer
    return {"answered": answered, "generations": prompt_count}


#: The progress-journal row key (``true``) of a row of a reasoning sweep
#: whose answers could not be established (:func:`retained_answer_counts`
#: gave None). Its counts stay absent.
ROW_ANSWERS_UNKNOWN_KEY = "answersUnknown"


def settle_resumed_answers(run_directory: str, rows: list[dict],
                           prompt_count: int, log=None) -> set:
    """Give each completed row of a checkpointed REASONING sweep that carries
    no answered counts (written by an engine before the sweep counted them)
    the counts its retained development texts establish, marked
    :data:`ANSWERS_FROM_TEXT_KEY`, or mark it
    :data:`ROW_ANSWERS_UNKNOWN_KEY` when they cannot. The rows are changed in
    place (the in-memory grid; the journal is never rewritten). Returns the
    concepts that had such a row: their selection, if one was made before the
    checkpoint, is made again under the answer rules, from these rows, with
    no cell regenerated."""
    from . import sweep_workflow as sw
    legacy = [r for r in rows if r.get(sw.GENERATIONS_KEY) in (None, "")
              and r.get(ROW_ANSWERS_UNKNOWN_KEY) is not True]
    if not legacy:
        return set()
    generations = load_dev_generations(run_directory)
    facts = retained_reading_facts(run_directory)
    concepts: set = set()
    read = unknown = 0
    for row in legacy:
        try:
            layer, alpha = int(row["layer"]), float(row["alpha"])
        except (KeyError, TypeError, ValueError):
            continue
        concept = row.get("concept")
        if concept is not None and not isinstance(concept, str):
            # A damaged row names no concept: its answers are unknown, and
            # no selection is made again on its account.
            row[ROW_ANSWERS_UNKNOWN_KEY] = True
            unknown += 1
            continue
        concepts.add(concept)
        if layer == -1:
            key = {"kind": "baseline", "concept": None, "layer": -1, "alpha": 0.0}
        else:
            key = {"kind": "cell", "concept": concept, "layer": layer,
                   "alpha": alpha}
        counts = retained_answer_counts(generations, prompt_count=prompt_count,
                                        facts=facts, **key)
        if counts is None:
            row[ROW_ANSWERS_UNKNOWN_KEY] = True
            unknown += 1
            continue
        row[sw.ANSWERED_KEY] = counts["answered"]
        row[sw.GENERATIONS_KEY] = counts["generations"]
        row[ANSWERS_FROM_TEXT_KEY] = True
        read += 1
    if log is not None:
        log(f"⚠︎ SCORED BEFORE THE ANSWER RULES: {len(legacy)} completed row(s) "
            "of this reasoning sweep were written by an engine that did not "
            f"read their answers: {read} counted from their retained "
            f"development texts, {unknown} that cannot be established. Their "
            "judge scores and battery accuracies were earned on whole replies "
            "and are not comparable with the rows scored here; every "
            "recommendation of this sweep says so (scoredBeforeAnswerRules) "
            "and is not promoted by the criterion. A concept selected before "
            "the checkpoint is selected again under the answer rules, with no "
            "cell regenerated")
    return concepts


def rows_scored_before_rules(rows: list[dict]) -> int:
    """How many of a reasoning sweep's rows were written by an engine that
    did not count their answers at generation time: those
    :func:`settle_resumed_answers` read from retained texts or found unknown,
    and any it could not read at all."""
    from . import sweep_workflow as sw
    return sum(1 for r in rows
               if r.get(ANSWERS_FROM_TEXT_KEY) is True
               or r.get(ROW_ANSWERS_UNKNOWN_KEY) is True
               or r.get(sw.GENERATIONS_KEY) in (None, ""))
