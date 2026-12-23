"""Coordinate declared and legacy sweeps, preserving checkpoint and judge lifetimes.

This owner never imports the task compatibility facade.
"""
from __future__ import annotations
import csv
import json
import os
from contextlib import ExitStack
from dataclasses import dataclass, replace as dataclass_replace
from typing import Callable
from ..steering import vector_math as vm
from . import lifecycle_gates, paths
from . import resume as resume_mod
from . import agent_identity
from . import answer_reading
from . import cancellation
from . import choice_scoring
from . import condition_execution
from . import execution_reporting
from . import generate
from . import layer_resolution
from . import manifest as manifest_module
from . import model_resources
from . import prompt_reading
from . import prompt_render
from ..steering import stimulus_set
from . import rubric_inputs
from . import run_artifacts
from . import run_epoch
from . import run_status
from . import scoring
from . import study_admission
from . import truncation_gate
from . import sweep_baseline
from . import sweep_evidence
from . import sweep_handover
from . import sweep_inputs
from . import sweep_judging
from . import sweep_vectors
from . import vector_materialization

#: What a sweep's recommendation says while its packets wait for judgment.
AWAITING = ("awaiting judgment — blinded packets emitted; judge them on "
            "the Mac, then complete-judgment computes the selection")


def sweep(name: str, root: str | None = None, dtype: str = "auto",
          device: str | None = None, layer_fractions=(0.3, 0.4, 0.5, 0.6, 0.7),
          alphas=(-4.0, 2.0, 4.0, 8.0), prompt: str | None = None, *,
          model_provider=None, max_loaded: int | None = None,
          should_cancel: Callable[[], bool] | None = None,
          checkpoint=None, run_directory: str | None = None,
          on_run_directory=None,
          log=None) -> str:
    """Layer×alpha dose-response for picking per-concept settings on a dev split.

    When the manifest carries a ``sweep`` spec (the Swift-authored
    ``SweepSpec`` shape: grid, dev-prompts file, battery file, max tokens,
    optional ``selection`` criterion), the sweep converges with the Swift
    engine's: baseline cell + dev-prompt grid + capability battery per cell,
    then a selection step that appends ``<concept>-recommended`` (with full
    provenance) to a DRAFT manifest and writes ``recommendations.json``.
    Without a spec, the legacy single-prompt grid over the function arguments
    runs unchanged (backward compatibility for existing callers).

    ``max_loaded`` is the serving registry's resident-model capacity (the API
    route passes ``state.registry.max_loaded``); a judgeScore sweep whose
    local judge needs a SECOND resident model refuses at start on a one-slot
    server. ``None`` (the CLI/bundle path, which loads private in-process
    copies with no registry) skips that capacity check."""
    from . import sweep_selection
    manifest = manifest_module.Manifest.load(name, root)
    study_admission.verify_or_warn(manifest, root)
    condition_execution.advise_sweep_ignores_sae_latent(manifest, log or print)
    spec = manifest.raw.get("sweep")
    spec = spec if isinstance(spec, dict) else None
    # Resolve the selection criterion AND its objective's instrument config
    # BEFORE loading the model: an unknown metric, a missing/empty choice
    # file, missing judge pins, or a credential-less Claude judge must fail
    # at sweep start, never after minutes of generation.
    criterion = objective = None
    if spec is not None:
        selection = spec.get("selection")
        criterion = sweep_selection.resolve_selection(selection)
        sel_objective = (selection or {}).get("objective") or {}
        declared_choice = sel_objective.get("choicePromptsFile")
        declared_choice_map = sel_objective.get("choicePromptsFiles")
        objective = sweep_selection.resolve_objective(
            criterion, selection,
            choice_path=(paths.resolve(declared_choice, root)
                         if declared_choice else None),
            choice_paths=({c: paths.resolve(p, root)
                           for c, p in declared_choice_map.items()
                           if isinstance(p, str)}
                          if isinstance(declared_choice_map, dict) else None),
            concepts=tuple(c.name for c in manifest.concepts),
            judge_rubric_file=manifest.judge_rubric_file,
            judge_rubric_hash=manifest.judge_rubric_hash,
            judge_refs=manifest.judges,
            judges_raw=(manifest.raw.get("judges") or []))
        if criterion.metric == "judgeScore":
            sweep_judging.judge_preflight(manifest, max_loaded, log or print)
    # The judge stack spans the WHOLE sweep, so a foreign local judge loads
    # once rather than once per comparison (external review round 4, finding
    # 4 — the same fix evaluate got in 10adf47d8). Nested INSIDE the study
    # model's acquire so the judge's slot is released first: it is the
    # second resident model, and it should not outlive the work it serves.
    with model_resources.acquire_model(manifest, dtype, device, model_provider) as model, \
            ExitStack() as judge_stack:
        manifest = model_resources.pin_model_revision(name, manifest, model, root, log or print)
        # A sweep reads its prompts by the study's rule too (its declaration,
        # else the submission's plan, the environment, or the device default),
        # so a declared reading governs every generation of the study. The
        # rule rides the sweep's config.json notes; sweep prompts are short,
        # and a resumed sweep does not compare readings, but continues with
        # the parked sweep's own reading when nothing outranks it.
        try:
            reading = prompt_reading.for_manifest(
                manifest, generate._model_device(model), log=log or print,
                resumed_from=run_directory)
        except prompt_reading.PromptReadingError as exc:
            raise lifecycle_gates.refusing(
                lifecycle_gates.STUDY_DECLARATION,
                f"the study's promptReading declaration cannot be read: {exc}",
                repair=exc.repair_action) from exc
        judge_stack.enter_context(prompt_reading.reading_scope(reading))
        if spec is not None:
            return _sweep_with_spec(name, manifest, model, root, spec,
                                    criterion, objective, model_provider,
                                    should_cancel, log or print,
                                    judge_stack=judge_stack,
                                    checkpoint=checkpoint,
                                    resume_directory=run_directory,
                                    on_run_directory=on_run_directory)
        return _sweep_impl(name, manifest, model, root, layer_fractions, alphas,
                           prompt, should_cancel, log or print)


def _sweep_with_spec(name, manifest, model, root, spec, criterion, objective,
                     model_provider, should_cancel, _log, *,
                     judge_stack=None, checkpoint=None,
                     resume_directory: str | None = None,
                     on_run_directory=None) -> str:
    """Manifest-spec'd sweep (Swift parity): per concept, a baseline cell over
    the dev prompts (marker density, distinct-2, battery accuracy), the
    layer×alpha grid in RESIDUAL-NORM units, then the data-declared selection
    criterion; the winner is appended to a draft manifest as
    ``<concept>-recommended`` with a ``selection`` provenance block, and
    ``recommendations.json`` carries the same provenance (or the reason no
    recommendation was made). Greedy single-sample throughout.

    The OBJECTIVE is data too: markerDensity reads the dev texts' marker
    rubric; logprobShift reads the answer-token instrument on the criterion's
    pinned choice rows; judgeScore reads paired-judge preference of each
    cell's dev texts against the baseline's (reusing the texts generated for
    the constraints — never generating twice). Whatever the objective, the
    capability/coherence constraints are computed from the generated dev
    texts and are never bypassed.

    Cancellation is observed between individual generations (dev prompts,
    battery items, choice rows, judge calls), not only at concept/layer
    boundaries, so cancel latency is at most one generation; the outcome is
    the same partial CSV + recommendations a boundary cancel writes. Every
    dev generation logs a one-line preview so decoherence is visible live."""
    from . import battery as battery_mod, experiment_store, sweep_selection as sel
    from .manifest import Condition, Slot

    # Fallback grid alphas are gentle by design (residual-norm units): hot
    # defaults decohere long generations before the researcher sees a single
    # dev text. See DEFAULT_SWEEP_* for the recalibration rationale; an
    # explicit grid in the spec always wins.
    layer_fractions = [float(f) for f in (spec.get("layerFractions")
                                          or layer_resolution.DEFAULT_SWEEP_LAYER_FRACTIONS)]
    alphas = [float(a) for a in (spec.get("alphas") or layer_resolution.DEFAULT_SWEEP_ALPHAS)]
    dev_prompts_file = spec.get("devPromptsFile") or "prompts/dev/dev-prompts.jsonl"
    battery_file = spec.get("batteryFile") or battery_mod.DEFAULT_BATTERY_FILE
    max_tokens = int(spec.get("maxTokens") or 80)

    dev = stimulus_set.load_texts(paths.resolve(dev_prompts_file, root))
    if not dev.texts:
        raise RuntimeError(f"dev prompts '{dev_prompts_file}' has no rows")
    battery_spec = battery_mod.load_spec(battery_file, root)
    battery_items, battery_hash = battery_spec.items, battery_spec.digest
    # The reasoning protocol a run of this study generates its own arms
    # under: the study's effort and, when it reasons, the reasoning budget
    # beside the answer budget. The baseline and every steered and control
    # generation take it, so a cell is measured at the level and with the
    # budgets the study runs at (and an agent promoted from it thinks at the
    # level its cells ran at). Empty when the study does not reason, or
    # spells only the legacy boolean with no budget: those calls are
    # unchanged.
    study_reasoning = agent_identity.study_arm_reasoning_kwargs(manifest)

    def _armed(reasoning: dict):
        """The battery arming and the recorded generation settings the sweep
        has under ``reasoning``. The sweep's capability constraint is armed by
        the battery's FORMAT, not by the study's prompt config (2026-08-13
        repair); a legacy battery is still armed from the manifest."""
        arming = battery_mod.resolve_arming(
            battery_spec, prompt_mode=manifest.prompt_mode,
            system_prompt=manifest.system_prompt,
            qwen_thinking_enabled=manifest.qwen_thinking_enabled,
            reasoning_kwargs=reasoning)
        return arming, {
            "devPrompts": _generation_settings(
                manifest, model, reasoning,
                prompt_mode=manifest.prompt_mode,
                thinking=manifest.qwen_thinking_enabled,
                max_tokens=max_tokens),
            "battery": {
                "isolated": arming.isolated,
                **_generation_settings(
                    manifest, model, arming.reasoning_kwargs(),
                    prompt_mode=arming.prompt_mode,
                    thinking=arming.qwen_thinking_enabled,
                    max_tokens=arming.max_tokens)}}

    battery_arming, generation_settings = _armed(study_reasoning)
    # A checkpointed sweep continues under the settings its completed cells
    # ran under wherever those can be reproduced, so the grid stays one
    # comparable grid; it is never refused for them after compute was spent.
    # What it continued under, and why, is stamped (``continuation``).
    continuation = None
    if resume_directory is not None:
        continuation = _continuation(resume_directory, generation_settings,
                                     manifest, _armed)
        if continuation.reasoning is not None:
            study_reasoning = continuation.reasoning
            battery_arming, generation_settings = (
                continuation.arming, continuation.settings)
    # How each development generation's answer is told from its reasoning,
    # or None for a sweep whose generations do not reason (its calls, rows,
    # and selection are then exactly what they always were).
    answers = sweep_answers(model, manifest, study_reasoning)
    # A legacy battery armed from the manifest is exactly how a cell can win
    # by writing in the study's format rather than by keeping capability — so
    # it says so out loud.
    _battery_advisory = battery_mod.contamination_advisory(
        battery_spec, battery_arming)
    if _battery_advisory:
        _log(f"WARNING: {_battery_advisory}")
    # C4: say what the declared tolerance can actually gate on, BEFORE the
    # grid runs. Battery accuracy moves in steps of 1/N, so a tolerance
    # between steps is not the tolerance that operates — and a sweep that
    # reports "tolerance 0.15" while gating at 0.2 is reporting a number that
    # did not decide anything.
    _resolution = sel.battery_resolution(
        len(battery_items), criterion.capability_tolerance)
    if _resolution is not None:
        _log(("⚠︎ " if _resolution.is_coarse else "") + _resolution.summary)
    # Coherence-length guard (c18 lesson): the distinct-2 floor is only as
    # good as the generation length it is measured at. Advisory, before the
    # grid spends anything; the length is stamped in selection provenance.
    _coherence_advisory = sel.coherence_length_advisory(
        max_tokens, manifest.max_tokens,
        declared=bool(spec.get("maxTokens")))
    if _coherence_advisory:
        _log(f"WARNING: {_coherence_advisory}")
    # Sweep-input pin enforcement at the moment of use (firewall closure
    # 2026-07-20, Swift twin: ExperimentTasks.sweep): a pinned dev-prompts /
    # battery hash must match the bytes the sweep is ABOUT to select on.
    # The refusal is what keeps the ex-post provenance stamp
    # (selection.devPromptsHash = dev.hash) and the manifest pin in
    # agreement — a mismatch refuses, never silently overwrites either.
    from .manifest import sweep_choice_pin_entries
    # Choice-instrument pins are enforced when the objective READS them —
    # a markerDensity/judgeScore sweep leaves a declared choice file inert,
    # so its pin has nothing live to disagree with.
    choice_pin_checks = []
    if objective is not None and objective.metric == "logprobShift":
        for concept, rel, pinned, label in sweep_choice_pin_entries(spec):
            if pinned:
                live = (objective.choice_set_for(concept).hash
                        if concept is not None
                        else (objective.choice_prompts_hash or ""))
                choice_pin_checks.append((live, pinned, rel, label))
    for live_hash, pinned, rel, label in (
            (dev.hash, spec.get("devPromptsHash"), dev_prompts_file,
             "sweep dev prompts"),
            (battery_hash, spec.get("batteryHash"), battery_file,
             "sweep capability battery"),
            *choice_pin_checks):
        if pinned and live_hash != pinned:
            # WP0 step 8: typed `sweepInputDrift` (same prose, same code).
            raise lifecycle_gates.refusing(
                lifecycle_gates.SWEEP_INPUT_DRIFT,
                f"{label} '{rel}' do not match the manifest's pinned hash "
                f"(have {live_hash[:12]}…, pinned {str(pinned)[:12]}…) — the "
                "sweep would select on data the study did not pin; restore "
                "the pinned file, or duplicate the study and re-declare the "
                "sweep",
                repair=(f"restore {rel} to its pinned bytes ; then "
                        "steerlab-server experiment sweep <name>  (a frozen "
                        "pin is never re-pinned: duplicate the study on the "
                        "Mac to change it)"))

    # Objective instruments arm BEFORE any grid work: the choice baseline
    # pass (and its option-length guard) and the judge panel resolve here,
    # so an instrument problem aborts the sweep at start, never mid-grid.
    # A cancel during arming lets TaskCancelled propagate: no run directory
    # exists yet, so aborting the whole sweep IS the consistent outcome (the
    # job runner stamps the cancel).
    # Per-concept instruments (choicePromptsFiles, 2026-08-02): each
    # concept's cells are scored on ITS OWN rows, so the baseline pass runs
    # once per DISTINCT file (keyed by content hash — the singular
    # declaration therefore keeps its single shared baseline pass).
    # The sweep's answer-token readouts (the logprobShift objective's choice
    # rows and the battery's choice items) read their prompts by the sweep's
    # own prompt reading, as a study run's do: a long choice prompt is read in
    # the chunks the sweep's generation would read it in, for the baseline,
    # every cell, and every matched control alike. A new sweep records that
    # it does (``prompt_reading.READOUTS_KEY``). A resumed sweep continues as
    # it began, by its own record and not by this job's reading (nothing
    # compares a resumed sweep's readings, so a plan could differ): the rule
    # the record states when it carries the mark, and a single pass when it
    # does not, so every cell of one sweep is scored the same way. Handed on
    # only when the reading chunks at all, so every other sweep's calls are
    # unchanged.
    sweep_reading = prompt_reading.active_reading.get()
    readout_reading = sweep_reading
    if resume_directory is not None:
        _then, parked_entry, _note = prompt_reading.run_directory_reading(
            resume_directory)
        readout_reading = (prompt_reading.recorded_readout_reading(
            resume_directory) or sweep_reading)
        if not prompt_reading.readouts_follow_rule(parked_entry):
            if prompt_reading.chunks_any_prompt(sweep_reading):
                _log("note: this sweep was started before a sweep's "
                     "answer-token readouts (its choice rows and its "
                     "battery's choice items) read prompts by the sweep's "
                     "prompt reading, so they continue in a single pass at "
                     "every length, as its finished cells were scored. Start "
                     "a new sweep to read them in chunks.")
        elif (sweep_reading is not None and readout_reading is not None
              and not readout_reading.reads_like(sweep_reading)):
            _log("note: this sweep's answer-token readouts keep the prompt "
                 "reading it was started with ("
                 f"{prompt_reading.describe(readout_reading.rule())}), not "
                 "this job's, so every cell is scored the same way.")
    readout_kwargs = ({"reading": readout_reading}
                      if prompt_reading.chunks_any_prompt(readout_reading)
                      else {})
    choice_baseline_by_hash: dict[str, dict[str, float]] = {}
    if objective.metric == "logprobShift":
        for concept_ref in manifest.concepts:
            chosen = objective.choice_set_for(concept_ref.name)
            if chosen.hash in choice_baseline_by_hash:
                continue
            _log(f"choice baseline ('{chosen.file}', "
                 f"{len(chosen.rows)} rows)…")
            choice_baseline_by_hash[chosen.hash] = choice_scoring.choice_target_logprobs(
                model, manifest, chosen.rows, [],
                should_cancel=should_cancel, log=_log, **readout_kwargs)
    judge_rubric, judge_panel = "", []
    judge_rubric_hash = None
    deferred_judging = (objective.metric == "judgeScore"
                        and objective.defer_judging)
    if deferred_judging and criterion.control_apply_to == "topK":
        raise RuntimeError(
            "topK control selection is not supported with deferred judging — "
            "the completion verb applies the winner-only control; use "
            "controls.applyTo 'winner', or push a judge key so judging runs "
            "inline")
    if objective.metric == "judgeScore" and not deferred_judging:
        judge_rubric, judge_panel = sweep_judging.sweep_judge_panel(
            manifest, model, model_provider, root, _log,
            judge_stack=judge_stack)
    elif deferred_judging:
        # Two-phase Claude-judged sweep (key-custody design 2026-07-18):
        # this server has no Anthropic credential BY POLICY. The sweep still
        # resolves the pinned rubric — its TEXT rides in the judging packets
        # to the Mac verbatim, its hash pins them.
        judge_rubric, judge_rubric_hash, _rubric_file = rubric_inputs.resolve_rubric(
            manifest, root, _log)
        from . import response_coding
        response_coding.refuse_if_coding(
            judge_rubric, context="the sweep's judgeScore objective",
            rubric_file=_rubric_file)
        _log("judgeScore panel is claude-only and this server holds no "
             "credential (by design): generating everything and emitting "
             "blinded judging packets — judge them on the Mac, then "
             "complete-judgment computes the selection")

    # What each concept's cells are scored with, read once, so that the bytes
    # recorded are the bytes used.
    markers = {c.name: sweep_inputs.read_markers(c.name, root) for c in manifest.concepts}

    def _scoring(concept) -> dict:
        chosen = (objective.choice_set_for(concept)
                  if objective.metric == "logprobShift" else None)
        return sweep_inputs.scoring(
            concept, root, markers[concept],
            None if chosen is None else (chosen.file, chosen.hash))

    # What every row of this sweep is scored on (``sweep_inputs``): a draft
    # pins neither file, and may name its model by a branch, so a resume
    # compares them with what was recorded.
    def _live_inputs(directions=None) -> dict:
        return sweep_inputs.record(dev_prompts_file, dev.hash, battery_file,
                                   battery_hash, model, directions=directions,
                                   scoring={c: _scoring(c) for c in markers})
    inputs: sweep_inputs.History | None = None
    resumed_rows: list[dict] = []
    resumed_recommendations: dict = {}
    # Rows of this grid scored before the answer rules (by an engine that did
    # not read each reply's answer): every recommendation then says so.
    scored_before_rules = 0
    # The baseline replies every judged cell is compared with
    # (``sweep_baseline``): on a resume, the recorded ones wherever they can
    # be recovered, so one grid is scored against one reference.
    judged = objective.metric == "judgeScore"
    reference: sweep_baseline.Reference | None = None
    reference_journaled = False
    if resume_directory is not None:
        # Resuming a walltime-checkpointed sweep (2026-08-03): the same gate
        # every resumable verb passes — refuses complete directories
        # (recommendations.json is the sweep's marker), never-checkpointed
        # directories, and checkpoints from a different verb.
        from . import resume as resume_mod
        resume_mod.require_resumable(resume_directory, verb="sweep")
        # And the manifest must be the SAME manifest — a checkpoint from one
        # epoch must not silently continue under edited data.
        hash_file = os.path.join(resume_directory, "experiment-hash.txt")
        try:
            with open(hash_file, encoding="utf-8") as handle:
                checkpointed_hash = handle.read().strip()
        except OSError:
            checkpointed_hash = ""
        if checkpointed_hash and checkpointed_hash != manifest.content_hash():
            raise RuntimeError(
                f"cannot resume sweep in {resume_directory}: the manifest "
                "changed since the checkpoint (content hash "
                f"{checkpointed_hash[:12]}… → "
                f"{manifest.content_hash()[:12]}…) — re-run the sweep fresh")
        run_directory = resume_directory
        resumed_rows, resumed_recommendations = sweep_evidence.load_sweep_progress(
            run_directory)
        if judged:
            try:
                reference, reference_journaled = sweep_baseline.recover(
                    run_directory, resumed_rows, dev_hash=dev.hash,
                    prompt_count=len(dev.texts), reasons=answers is not None)
                _log("resume: the remaining cells are scored against the "
                     + ("baseline replies in this run's generation log "
                        f"({sweep_evidence.DEV_GENERATIONS_FILE}); cells an "
                        "earlier build scored after a resume of its own, if "
                        "any, may have used another baseline"
                        if reference.from_log else
                        "baseline replies recorded before the checkpoint"))
                if reference.unrecorded:
                    _log("⚠︎ resume: this run shows an earlier resume that did "
                         "not record the baseline it used; the recommendation "
                         "of each concept whose cells may not share one "
                         "baseline says so")
            except sweep_baseline.NotRecoverable as exc:
                if resumed_rows:
                    _log("⚠︎ resume: the baseline recorded before the checkpoint "
                         f"cannot be reused ({exc}); where a concept still "
                         "needs one it is generated again, and its "
                         "recommendation says so")
        if continuation is not None and continuation.entry is not None:
            _log(continuation.log_line)
            _stamp_continuation(run_directory, continuation, resumed_rows,
                                regenerates_baseline=(
                                    judged and reference is None))
        if answers is not None:
            # Rows written before a reasoning sweep counted its answers are
            # read from their retained texts, or marked unknown; a concept
            # selected from such rows is selected again under the answer
            # rules (``sweep_evidence.settle_resumed_answers``).
            for concept in sweep_evidence.settle_resumed_answers(
                    run_directory, resumed_rows, len(dev.texts), _log):
                resumed_recommendations.pop(concept, None)
            scored_before_rules = sweep_evidence.rows_scored_before_rules(
                resumed_rows)
        # The remaining cells are steered with the vectors this run kept.
        bundles, directions = sweep_vectors.for_resume(
            model, manifest, root, run_directory, resumed_rows,
            resumed_recommendations, _log)
        live_inputs = _live_inputs(directions)
        inputs = sweep_inputs.history(
            run_directory, spec, live_inputs, len(resumed_rows),
            model_id=manifest.model_id, revision=manifest.model_revision,
            concepts=list(bundles), precision=manifest.dtype,
            row_concepts=[r.get("concept") for r in resumed_rows],
            metric=objective.metric, markers_pinned=bool(manifest.markers_hash),
            finished=resumed_recommendations)
        if inputs.every_change():
            _log("⚠︎ INPUTS CHANGED SINCE THE CHECKPOINT: "
                 + ", ".join(sweep_inputs.change_words(c) for c in inputs.every_change())
                 + ". The remaining cells are scored and every row is kept, but "
                 + ("the sweep will choose no winner" if inputs.changed else
                    "no winner is chosen for " + ", ".join(inputs.own))
                 + ", since its cells were not all scored on one version; the run is "
                 f"marked {sweep_inputs.CHANGED_KEY}")
        elif (unrecorded := sweep_inputs.not_recorded_note(inputs)) is not None:
            _log(f"⚠︎ resume: {unrecorded}")
        _log(f"resuming checkpointed sweep: {len(resumed_rows)} completed "
             f"cell row(s), {len(resumed_recommendations)} concept(s) "
             "already selected")
    else:
        bundles = vector_materialization.extract_all(model, manifest, root)
        live_inputs = _live_inputs()
        run_directory = paths.make_unique_run_directory(
            f"exp-{name}-sweep", root)
        run_artifacts.write_config_snapshot(
            manifest, run_directory, "sweep", model=model, root=root, log=_log,
            notes={**_sweep_notes(model, generation_settings,
                                  readouts_follow_rule=True),
                   sweep_inputs.RECORD_KEY: live_inputs})
        # Persist the sweep's re-derived vectors as first-class extraction
        # artifacts (same helper as extract/validate — never a parallel
        # writer): the sweep run itself then carries recipe-matching
        # sidecars, so "sweep then promote" needs no separate extract run
        # for promote's artifact matcher to find.
        vector_materialization.persist_vectors(bundles, manifest, model, run_directory)
    if on_run_directory is not None:
        on_run_directory(run_directory)
    # Dev generations already recorded (resume dedupe) — fresh runs start
    # empty, a resumed directory seeds from its own durable record.
    dev_generation_keys = sweep_evidence.load_dev_generation_keys(run_directory)

    def _append_progress(entry: dict) -> None:
        """Durably append one progress line (flush + fsync): a checkpoint
        may only count work whose record is already on disk."""
        with open(sweep_evidence.sweep_progress_path(run_directory), "a",
                  encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _keep_reference() -> None:
        """Journal the baseline replies, once, on a judge-scored sweep that
        parks or was resumed (one that never parks writes nothing more)."""
        nonlocal reference_journaled
        if judged and reference is not None and not reference_journaled:
            _append_progress(sweep_baseline.reference_entry(reference, dev.hash))
            reference_journaled = True

    if resume_directory is not None:
        # One read from an earlier engine's log is kept before any cell is
        # scored against it, so later rows can say which baseline they used.
        _keep_reference()
        if inputs.record_now:
            _append_progress({"kind": sweep_inputs.RECORD_KEY, **live_inputs})

    def _keep_panel() -> None:
        """Journal who judged the rows this attempt scored, when it parks or
        is cancelled: a resume without a judge credential then counts them
        (``sweep_handover``)."""
        if judged and not deferred_judging and len(rows) > len(resumed_rows):
            _append_progress(sweep_handover.panel_entry(
                objective, len(resumed_rows), len(rows)))

    def _checkpoint_if_requested(where: str) -> None:
        """Exit-85 checkpoint between units of work (deferred-judging sweeps
        excluded: their packets live in memory until the end, so parking
        mid-grid would lose them — they run to completion or fail)."""
        if checkpoint is None or not getattr(checkpoint, "requested", False):
            return
        if deferred_judging:
            return
        from . import resume as resume_mod
        completed = len(rows)
        _keep_reference()
        _keep_panel()
        resume_mod.write_state(
            run_directory, run_id=os.path.basename(run_directory),
            verb="sweep", completed_records=completed, reason="signal")
        _log(f"sweep checkpoint at {where}: {completed} cell row(s) durable "
             f"→ exit {resume_mod.CHECKPOINT_EXIT_CODE}")
        raise resume_mod.CheckpointRequested(
            run_directory, "sweep", completed)

    def _gen(prompt_text: str, injections, tokens: int):
        """One development generation and, on a sweep whose generations
        reason, its answer reading (else None, and the call is the call it
        always was)."""
        if answers is None:
            return generate.generate(
                model, prompt_text, model_id=manifest.model_id,
                max_tokens=tokens, temperature=0.0, injections=injections,
                prompt_mode=manifest.prompt_mode,
                system_prompt=manifest.system_prompt,
                qwen_thinking_enabled=manifest.qwen_thinking_enabled,
                **study_reasoning), None
        ids: list = []
        text = generate.generate(
            model, prompt_text, model_id=manifest.model_id,
            max_tokens=tokens, temperature=0.0, injections=injections,
            prompt_mode=manifest.prompt_mode,
            system_prompt=manifest.system_prompt,
            qwen_thinking_enabled=manifest.qwen_thinking_enabled,
            token_ids_out=ids, **study_reasoning)
        return text, answers.read(text, ids, tokens, prompt_text)

    def _battery_accuracy(injections, label: str) -> float:
        """Battery accuracy under the given injections, armed by the battery
        (format 2) or by the study manifest (legacy). A cancel is observed
        between items (``TaskCancelled``); item texts are NOT previewed —
        volume would drown the dev previews that matter."""
        total = len(battery_items)
        correct = 0
        generate_fn, choice_fn = choice_scoring.battery_backends(
            model, manifest.model_id, injections, **readout_kwargs)
        for i, item in enumerate(battery_items, start=1):
            cancellation.cancel_checkpoint(should_cancel, _log,
                               f"{label} battery {i}/{total}")
            if battery_mod.score_item(battery_spec, item, battery_arming,
                                      generate_fn=generate_fn,
                                      choice_fn=choice_fn)["correct"]:
                correct += 1
        return correct / total

    def _dev_texts(injections, label: str, record=None) -> "DevTexts":
        """Dev-prompt generations under the given injections. A cancel is
        observed between prompts (``TaskCancelled``), every generation logs
        a one-line preview so decoherence is visible live, and ``record``
        — ``(kind, concept, layer, alpha)`` — names the cell each text is
        durably appended to ``dev-generations.jsonl`` under, AS GENERATED,
        so the prose evidence survives a later kill. On a sweep whose
        generations reason, each text's answer reading rides with it, and
        its row records the ``answerStatus``."""
        texts = DevTexts()
        total = len(dev.texts)
        for i, prompt_text in enumerate(dev.texts, start=1):
            cancellation.cancel_checkpoint(should_cancel, _log, f"{label} dev {i}/{total}")
            text, reading = _gen(prompt_text, injections, max_tokens)
            _log(f'{label} dev {i}/{total}: "{execution_reporting.preview_line(text)}"')
            if record is not None:
                kind, concept, layer, alpha = record
                sweep_evidence.append_dev_generation(
                    run_directory, kind=kind, concept=concept, layer=layer,
                    alpha=alpha, prompt_index=i - 1, text=text,
                    seen=dev_generation_keys,
                    answer_status=None if reading is None else reading.status)
            texts.add(text, reading)
        return texts

    def _text_stats(texts, rubric) -> tuple[float, float, float]:
        """(mean marker density, mean distinct-2, mean word count) over
        already-generated dev texts."""
        n = len(texts)
        return (sum(rubric.density(t) if rubric else 0.0 for t in texts) / n,
                sum(scoring.distinct_bigram_ratio(t) for t in texts) / n,
                sum(scoring.word_count(t) for t in texts) / n)

    def _cell_objective(concept_name, condition_tag, injections, density,
                        texts, baseline_texts) -> float:
        """The declared objective's value for one cell — the dev texts are
        the SAME ones the constraints were computed from, and the choice
        rows are the CONCEPT's own instrument."""
        if objective.metric == "logprobShift":
            chosen = objective.choice_set_for(concept_name)
            return choice_scoring.mean_logprob_shift(
                choice_scoring.choice_target_logprobs(model, manifest, chosen.rows,
                                        injections,
                                        should_cancel=should_cancel, log=_log,
                                        **readout_kwargs),
                choice_baseline_by_hash[chosen.hash])
        if objective.metric == "judgeScore":
            if deferred_judging:
                return None  # judged on the Mac; complete-judgment selects
            return sweep_judging.judge_preference(judge_panel, judge_rubric, condition_tag,
                                     answer_texts(texts),
                                     answer_texts(baseline_texts), prompts=dev.texts,
                                     should_cancel=should_cancel, log=_log,
                                     answered=answer_pairs(texts, baseline_texts))
        return density

    extra_metric = objective.metric != "markerDensity"
    # Column order is now IDENTICAL on both engines (the Swift twin's
    # `SweepRunCatalog.csvHeader`). `distinct2Ratio` is written for every cell
    # whichever coherence rule is in force — it is the number the
    # baseline-relative floor gates on — and `lengthInflated` flags a cell whose
    # mean output ran more than 1.5× the baseline's. The flag is REPORTED, never
    # gated on.
    fieldnames = ["concept", "layer", "alpha", "markerDensity", "distinct2",
                  "distinct2Ratio", "words", "lengthInflated",
                  "batteryAccuracy"]
    if extra_metric:
        fieldnames.append("objective")

    rows: list[dict] = list(resumed_rows)
    recommendations: dict = dict(resumed_recommendations)
    deferred_packets: list[dict] = []
    deferred_map: dict[str, dict] = {}
    deferred_selection: dict = {}
    cancelled = False
    if deferred_judging:
        # Only the no-answer rules score here; a judge is never asked.
        judge_panel = [(str(j.get("name")), None, None) for j in objective.judges]
    # (baseline texts, baseline battery accuracy) — generated once, shared
    # by every concept (see the baseline comment inside the loop).
    shared_baseline: tuple[list[str], float] | None = None
    if reference is not None:
        recorded_texts = DevTexts()
        for text, reading in reference.replies:
            recorded_texts.add(text, reading)
        shared_baseline = (recorded_texts, reference.battery_accuracy)

    finished_earlier = frozenset(recommendations)
    # Resumed without the judge credential the earlier attempt had: which of
    # its scores count as they are, and the replies the rest are judged from
    # again (``sweep_handover``).
    carried = (sweep_handover.carried_cells(run_directory, resumed_rows, objective)
               if deferred_judging else set())
    generations = (sweep_evidence.load_dev_generations(run_directory)
                   if judged and resumed_rows else {})
    reading_facts = (sweep_evidence.retained_reading_facts(run_directory)
                     if generations and answers is not None else None)

    def _regenerated_mark(concept):
        return sweep_baseline.regenerated_mark(
            reference, rows, concept,
            controlled=(criterion.matched_norm_random_margin is not None
                        and concept not in finished_earlier))

    def _no_winner(concept):
        """The mark and the reason of a concept whose sweep changed files."""
        mark = sweep_inputs.changed_mark(inputs, rows, concept)
        return mark, sweep_inputs.reason(mark, packets_withheld=deferred_judging)

    for concept_name, bundle in bundles.items():
        if concept_name in recommendations:
            _log(f"{concept_name}: already selected before the checkpoint — "
                 "skipping")
            continue
        # Completed work from a checkpointed run, keyed exactly as the grid
        # iterates (baseline is layer -1, alpha 0).
        resumed_cells = {
            (int(r["layer"]), float(r["alpha"])): r
            for r in resumed_rows if r.get("concept") == concept_name}
        _checkpoint_if_requested(f"concept={concept_name}")
        if cancellation.observe_cancel(should_cancel, _log, f"concept={concept_name}"):
            cancelled = True
            break
        rubric = (None if markers[concept_name] is None else
                  scoring.MarkerRubric.from_bytes(markers[concept_name]))
        if rubric is None:
            _log(f"{concept_name}: no markers.json — expression scores will be 0")
        layer_count = bundle.vectors.layer_count
        layers = layer_resolution.concept_sweep_layers(
            next(c for c in manifest.concepts if c.name == concept_name),
            bundle.vectors,
            layer_resolution.resolve_sweep_layers(layer_count, layer_fractions), _log)
        residual_norms = bundle.residual_norm_per_layer or []
        if not residual_norms:
            raise RuntimeError(
                f"sweep spec alphas are in residual-norm units but concept "
                f"'{concept_name}' has no residual norms — pin a neutral corpus "
                "and re-extract")

        # Baseline cell: no injection (layer -1, alpha 0 — Swift parity).
        # Baseline texts are kept: judgeScore pairs every cell against them.
        # The GENERATIONS are concept-independent (no injection, same dev
        # prompts, same battery) and are generated ONCE for the whole sweep
        # (review 2026-08-02, P2 — a multi-concept sweep regenerated them
        # per concept); only the marker DENSITY is per-concept, rescored
        # from the cached texts with this concept's rubric.
        baseline_prev = resumed_cells.get((-1, 0.0))
        if baseline_prev is not None and objective.metric != "judgeScore":
            # Resume: this concept's baseline row is already durable, and a
            # non-judge objective never reads the baseline TEXTS — reuse the
            # recorded stats instead of regenerating (judgeScore pairs cells
            # against baseline texts, so it reuses the recorded replies).
            baseline_texts = []
            baseline_counts = resumed_answer_counts(baseline_prev)
            baseline_accuracy = float(baseline_prev["batteryAccuracy"])
            baseline_density = float(baseline_prev["markerDensity"])
            baseline_distinct = float(baseline_prev["distinct2"])
            baseline_words = float(baseline_prev["words"])
        else:
            try:
                if shared_baseline is None:
                    shared_baseline = (
                        _dev_texts([], "baseline",
                                   record=("baseline", None, -1, 0.0)),
                        _battery_accuracy([], "baseline"))
                    if judged:
                        texts, accuracy = shared_baseline
                        reference = sweep_baseline.Reference(
                            list(zip(texts, texts.readings or [None] * len(texts))),
                            accuracy,
                            # Unfinished concepts already under way at this
                            # resume, by their cells scored against the
                            # baseline this one replaces.
                            {c: sweep_baseline.scored_cells(resumed_rows, c)
                             for c in bundles if c not in recommendations
                             and any(r.get("concept") == c for r in resumed_rows)},
                            battery_hash=battery_hash)
                        if resume_directory is not None:
                            _keep_reference()
            except cancellation.TaskCancelled:
                cancelled = True
                break
            baseline_texts, baseline_accuracy = shared_baseline
            baseline_counts = baseline_texts.counts()
            baseline_density, baseline_distinct, baseline_words = _text_stats(
                baseline_texts, rubric)
        baseline_objective = sel.baseline_metric(objective.metric, baseline_density)
        baseline = sel.BaselineCell(metric=baseline_objective,
                                    distinct2=baseline_distinct,
                                    battery_accuracy=baseline_accuracy,
                                    **baseline_counts)
        if baseline_prev is None:
            # The baseline is its own reference, so its ratio is 1 and it is
            # never length-inflated.
            baseline_row = {"concept": concept_name, "layer": -1, "alpha": 0,
                            "markerDensity": baseline_density,
                            "distinct2": baseline_distinct,
                            "distinct2Ratio": 1.0,
                            "words": baseline_words,
                            "lengthInflated": False,
                            "batteryAccuracy": baseline_accuracy}
            if extra_metric:
                baseline_row["objective"] = baseline_objective
            baseline_row.update(answer_count_fields(baseline_texts))
            rows.append(baseline_row)
            _append_progress({"kind": "row", "row": baseline_row})
        _log(f"{concept_name} baseline: density {baseline_density:.4g}, "
             f"distinct2 {baseline_distinct:.4g}, battery {baseline_accuracy:.4g}")
        if baseline.unanswered:
            _log(f"⚠︎ {concept_name} baseline: none of its "
                 f"{baseline.generations} development generation(s) wrote an "
                 "answer — the comparison has no reference, so this concept "
                 "selects nothing")
        elif baseline.partly_answered:
            _log(f"{concept_name} baseline: "
                 f"{baseline.generations - baseline.answered} of "
                 f"{baseline.generations} development generations wrote no "
                 "answer; those items are left out of every cell's judged "
                 "comparison, and its counts travel with the selection")

        cells: list[sel.SweepCell] = []
        packets_before = len(deferred_packets)
        # A deferred reasoning sweep's pairs left away from the judge, per
        # (layer, alpha) (``sweep_judging.emit_judging_packets``).
        cell_unjudged: dict = {}
        control_unjudged: dict = {}
        # This concept's cells judged before the pause whose scores count,
        # and those that can be neither counted nor judged again.
        kept: list[sel.SweepCell] = []
        unjudgeable: list[tuple] = []

        def _withdraw_packets() -> None:
            """Take back this concept's packets before anyone is asked to
            answer them."""
            for packet in deferred_packets[packets_before:]:
                deferred_map.pop(packet["packetID"], None)
            del deferred_packets[packets_before:]

        def _emit_control(layer, alpha) -> None:
            """Generate one cell's matched-norm control and emit its packets."""
            control_injections = condition_execution.condition_injections(
                Condition(name=f"{concept_name}-recommended",
                          slots=[Slot(concept=concept_name, layer=layer, alpha=alpha)],
                          band_width=1, alpha_in_norm_units=True,
                          control_type="randomMatchedNorm"), bundles)
            control_texts = _dev_texts(
                control_injections, f"control L{layer} α{alpha:g}",
                record=("control", concept_name, layer, alpha))
            counts = sweep_judging.emit_judging_packets(
                deferred_packets, deferred_map, concept_name, "control", layer,
                alpha, dev.texts, answer_texts(control_texts),
                answer_texts(baseline_texts), judge_rubric_hash,
                answered=answer_pairs(control_texts, baseline_texts))
            if counts is not None:
                control_unjudged[(layer, alpha)] = counts

        def _emit_cell(layer, alpha, texts) -> None:
            """One cell's packets and, with a margin, its control's."""
            counts = sweep_judging.emit_judging_packets(
                deferred_packets, deferred_map, concept_name, "cell", layer,
                alpha, dev.texts, answer_texts(texts),
                answer_texts(baseline_texts), judge_rubric_hash,
                answered=answer_pairs(texts, baseline_texts))
            # Only a sweep whose generations reason counts pairs; a sweep
            # that does not keeps its context's exact bytes.
            if counts is not None:
                cell_unjudged[(layer, alpha)] = counts
            if (criterion.matched_norm_random_margin is not None
                    and not baseline.unanswered and not unjudgeable):
                # (A baseline that wrote no answer leaves nothing to judge a
                # control against: none is generated.)
                # The control belongs to the WINNER — unknown until the Mac
                # judges — so a deferred sweep with a margin generates the
                # control for EVERY cell now, while the GPU is still
                # allocated (bounded, known cost); completion consumes only
                # the winning cell's.
                _emit_control(layer, alpha)

        for layer in layers:
            if cancellation.observe_cancel(should_cancel, _log,
                               f"concept={concept_name} layer={layer}"):
                cancelled = True
                break
            vector = bundle.vectors.per_layer[layer]
            vector_norm = vm.l2_norm(vector)
            # Same rule as the condition and variant paths (2026-08-28 audit,
            # F7/F13): a layer the denominator table does not reach refuses,
            # where this site used to clamp to the last entry and dose the
            # deepest sweep cells with a shallower layer's number.
            residual = condition_execution.residual_norm_at(
                residual_norms, layer, artifact=concept_name,
                where=f"concept '{concept_name}'")
            for alpha in alphas:
                done = resumed_cells.get((int(layer), float(alpha)))
                if done is not None:
                    # Completed before the checkpoint: rebuild the selection
                    # cell from the durable row — no regeneration.
                    resumed_metric = (_resumed_objective(done) if extra_metric
                                      else float(done["markerDensity"]))
                    if judged and not baseline.unanswered and (
                            (concept_name, int(layer), float(alpha)) not in carried
                            if deferred_judging else
                            resumed_metric is None
                            and done.get(JUDGE_SCORED_PAIRS_KEY) != 0):
                        # No score that counts here: another panel's, one with
                        # no record of its panel, or none (an attempt that
                        # emits packets scores nothing). Judged from the
                        # replies the cell was measured on.
                        resumed_metric = None
                        again = sweep_handover.retained_texts(
                            generations, done, len(dev.texts), reading_facts)
                        try:
                            if again is None:
                                unjudgeable.append((layer, alpha))
                            elif deferred_judging:
                                _emit_cell(layer, alpha, again)
                            else:
                                resumed_metric = done["objective"] = _cell_objective(
                                    concept_name,
                                    f"sweep:{concept_name}:L{layer}:a{alpha:g}",
                                    None, None, again, baseline_texts)
                        except cancellation.TaskCancelled:
                            cancelled = True
                            break
                        _log(f"resume: {concept_name} L{layer} α{alpha:g} "
                             + ("can be neither counted nor judged again"
                                if again is None else
                                "is judged from its retained replies"))
                    cells.append(sel.SweepCell(
                        layer=layer, alpha=alpha,
                        metric=resumed_metric,
                        distinct2=float(done["distinct2"]),
                        battery_accuracy=float(done["batteryAccuracy"]),
                        # A journal row from before the words column leaves
                        # the length unrecorded — the winner's lengthInflated
                        # stamp is then absent rather than invented.
                        words=(float(done["words"])
                               if done.get("words") not in (None, "")
                               else None),
                        **resumed_answer_counts(done)))
                    if deferred_judging and resumed_metric is not None:
                        kept.append(cells[-1])
                    continue
                _checkpoint_if_requested(
                    f"concept={concept_name} L{layer} α{alpha:g}")
                if cancellation.observe_cancel(should_cancel, _log,
                                   f"concept={concept_name} layer={layer} "
                                   f"alpha={alpha:g}"):
                    cancelled = True
                    break
                raw_alpha = vm.norm_unit_scale(alpha, residual, vector_norm)
                cell = [generate.CellInjection(layer=layer, vector=vector, alpha=raw_alpha)]
                try:
                    texts = _dev_texts(cell, f"L{layer} α{alpha:g}",
                                       record=("cell", concept_name, layer,
                                               alpha))
                    density, distinct, words = _text_stats(texts, rubric)
                    accuracy = _battery_accuracy(cell, f"L{layer} α{alpha:g}")
                    metric_value = _cell_objective(
                        concept_name,
                        f"sweep:{concept_name}:L{layer}:a{alpha:g}", cell,
                        density, texts, baseline_texts)
                except cancellation.TaskCancelled:
                    # Mid-cell cancel: the incomplete cell is dropped; rows
                    # for completed cells keep today's partial-CSV behavior.
                    cancelled = True
                    break
                ratio = sel.distinct2_ratio(distinct, baseline_distinct)
                inflated = sel.length_inflated(words, baseline_words)
                row = {"concept": concept_name, "layer": layer,
                       "alpha": alpha, "markerDensity": density,
                       "distinct2": distinct,
                       "distinct2Ratio": "" if ratio is None else ratio,
                       "words": words, "lengthInflated": inflated,
                       "batteryAccuracy": accuracy}
                if extra_metric:
                    row["objective"] = metric_value
                row.update(answer_count_fields(texts))
                scored_pairs = judged_pair_count(
                    objective.metric, deferred_judging, texts, baseline_texts)
                if scored_pairs is not None:
                    # How many development items this cell's judged
                    # preference rests on; with none, its objective is
                    # empty (never a 0.5 that reads as a judged tie).
                    row[JUDGE_SCORED_PAIRS_KEY] = scored_pairs
                if judged and resume_directory is not None:
                    row[sweep_baseline.ROW_KEY] = True
                rows.append(row)
                _append_progress({"kind": "row", "row": row})
                new_cell = sel.SweepCell(layer=layer, alpha=alpha,
                                         metric=metric_value, distinct2=distinct,
                                         battery_accuracy=accuracy,
                                         words=words, **texts.counts())
                cells.append(new_cell)
                if new_cell.unanswered:
                    _log(f"{concept_name} L{layer} α{alpha:g}: none of its "
                         f"{new_cell.generations} development generation(s) "
                         "wrote an answer — it cannot be selected")
                elif new_cell.partly_answered:
                    _log(f"{concept_name} L{layer} α{alpha:g}: "
                         f"{new_cell.generations - new_cell.answered} of "
                         f"{new_cell.generations} development generations "
                         "wrote no answer; it stays eligible")
                if deferred_judging:
                    try:
                        _emit_cell(layer, alpha, texts)
                    except cancellation.TaskCancelled:
                        cancelled = True
                        break
                _log(f"{concept_name} L{layer} α{alpha:g}: density {density:.4g}, "
                     f"distinct2 {distinct:.4g}"
                     + ("" if ratio is None else f" ({ratio:.4g}× baseline)")
                     + f", battery {accuracy:.4g}"
                     + (f", ⚠︎ output {words:.4g} words vs baseline "
                        f"{baseline_words:.4g}" if inflated else "")
                     + (f", {objective.metric} {metric_value:.4g}"
                        if extra_metric and metric_value is not None else "")
                     + (f", {objective.metric} not computed: judged on no pairs "
                        "(the baseline answered no development prompt)"
                        if scored_pairs == 0 else ""))
            if cancelled:
                break
        if cancelled:
            break  # partial grid — never select from incomplete evidence

        if inputs is not None and inputs.of(concept_name)[0]:
            # No ranking across the change, so no control and no packet: they
            # would only spend judging on a comparison nobody can use. The
            # same is said again below, for concepts already selected too.
            _withdraw_packets()
            recommendations[concept_name] = _no_winner(concept_name)[1]
            continue

        if deferred_judging and baseline.unanswered:
            # No reference to judge against: no packet was emitted for this
            # concept, and it selects nothing, saying why.
            recommendations[concept_name] = sel.unanswered_baseline_reason(baseline)
            continue
        if unjudgeable:
            # Judging the rest could not complete it.
            _withdraw_packets()
            reason = sweep_handover.unjudgeable_reason(unjudgeable)
            recommendations[concept_name] = reason
            _log(f"⚠︎ {concept_name}: {reason}")
            continue
        if deferred_judging and resumed_cells and not kept and reference is not None:
            # Every earlier cell is judged again, against the baseline used here.
            reference.unrecorded.pop(concept_name, None)
            if concept_name in reference.scored_before:
                reference.scored_before[concept_name] = 0
        awaits = len(deferred_packets) > packets_before
        if deferred_judging and not awaits and not kept and cell_unjudged:
            settled = sweep_judging.settled_without_judge(
                cells, cell_unjudged, baseline, criterion)
            if settled is not None:
                # No pair of this concept needed a judge: it is final here, and
                # never sends anyone to complete a judging job that does not
                # exist.
                recommendations[concept_name] = settled
                _log(f"{concept_name}: {settled}")
                continue
        if deferred_judging and kept:
            if not awaits:
                # Every other cell was settled by the no-answer rules.
                cells = [c if c in kept else dataclass_replace(
                    c, metric=sweep_judging.settled_score(
                        cell_unjudged.get((c.layer, c.alpha)))) for c in cells]
            # Among the counted cells only their best can win the grid, so
            # only its control may be needed.
            candidate = sel.select_cell(kept if awaits else cells, baseline, criterion)
            if candidate is not None and criterion.matched_norm_random_margin is not None:
                try:
                    _emit_control(candidate.layer, candidate.alpha)
                except cancellation.TaskCancelled:
                    cancelled = True
                    break
                awaits = len(deferred_packets) > packets_before
        # With nothing left to judge, a concept whose cells were judged before
        # the pause is selected here, as the attempt that scored them would.
        if deferred_judging and (awaits or not kept):
            deferred_selection[concept_name] = {
                "baseline": {"markerDensity": baseline_density,
                             "distinct2": baseline_distinct,
                             "words": baseline_words,
                             "batteryAccuracy": baseline_accuracy,
                             **cell_count_fields(baseline)},
                "cells": [{"layer": c.layer, "alpha": c.alpha,
                           "distinct2": c.distinct2,
                           "words": c.words,
                           "batteryAccuracy": c.battery_accuracy,
                           **cell_count_fields(c),
                           **unjudged_fields(cell_unjudged.get((c.layer, c.alpha))),
                           **(sweep_handover.carried_entry(c.metric, objective)
                              if c in kept else {})}
                          for c in cells],
            }
            if control_unjudged:
                deferred_selection[concept_name]["controls"] = [
                    {"layer": layer_, "alpha": alpha_, **unjudged_fields(counts)}
                    for (layer_, alpha_), counts in control_unjudged.items()]
            recommendations[concept_name] = AWAITING
            continue

        best = sel.select_cell(cells, baseline, criterion)
        if best is None:
            # Say WHICH gate refused. "Capability/coherence" is one of two
            # possible reasons and often the wrong one — a grid whose cells
            # are all eligible but none of which beats the baseline objective
            # is a different result entirely, and reporting it as a gate
            # failure sends the researcher to loosen a tolerance that was
            # never binding.
            recommendations[concept_name] = sel.no_selection_reason(
                cells, baseline, criterion) + (
                    " — nothing was left for a judge: every cell was judged before the "
                    "sweep was resumed or settled by the no-answer rules, so no judging "
                    "packet was emitted and nothing awaits judgment"
                    if deferred_judging else "")
            continue

        control_info = None
        controls_evaluated: list[dict] = []
        if criterion.matched_norm_random_margin is not None:
            # Control cells: a deterministic random direction norm-matched
            # to the concept vector at the candidate's layer, same alpha,
            # same dev prompts. Built through _condition_injections with the
            # SAME condition shape a `controlType: randomMatchedNorm` study
            # cell uses, so seeding/norm-matching are identical and
            # reproducible. The control evaluates the SAME declared
            # objective as the grid.
            #
            # applyTo "winner" (historical): the argmax cell alone. "topK"
            # (2026-08-03): walk the top K promotable cells and promote the
            # FIRST that beats its own control — one disruption-artifact
            # corner can no longer veto a grid containing a legitimate
            # winner (observed live in the first stances sweep).
            _checkpoint_if_requested(f"concept={concept_name} controls")
            margin = criterion.matched_norm_random_margin
            candidates = (
                sel.ranked_candidates(cells, baseline, criterion,
                                      criterion.control_top_k)
                if criterion.control_apply_to == "topK" else [best])
            promoted = None
            for candidate in candidates:
                control_condition = Condition(
                    name=f"{concept_name}-recommended",
                    slots=[Slot(concept=concept_name, layer=candidate.layer,
                                alpha=candidate.alpha)],
                    band_width=1, alpha_in_norm_units=True,
                    control_type="randomMatchedNorm")
                control_injections = condition_execution.condition_injections(
                    control_condition, bundles)
                control_pairs = None
                try:
                    if objective.metric == "logprobShift":
                        chosen = objective.choice_set_for(concept_name)
                        control_metric = choice_scoring.mean_logprob_shift(
                            choice_scoring.choice_target_logprobs(
                                model, manifest, chosen.rows,
                                control_injections,
                                should_cancel=should_cancel, log=_log,
                                **readout_kwargs),
                            choice_baseline_by_hash[chosen.hash])
                    else:
                        control_texts = _dev_texts(
                            control_injections,
                            f"control L{candidate.layer} α{candidate.alpha:g}",
                            record=("control", concept_name, candidate.layer,
                                    candidate.alpha))
                        control_density, _, _ = _text_stats(
                            control_texts, rubric)
                        control_metric = control_density
                        if objective.metric == "judgeScore":
                            control_metric = sweep_judging.judge_preference(
                                judge_panel, judge_rubric,
                                f"sweep-control:{concept_name}:"
                                f"L{candidate.layer}:a{candidate.alpha:g}",
                                answer_texts(control_texts),
                                answer_texts(baseline_texts),
                                prompts=dev.texts,
                                should_cancel=should_cancel, log=_log,
                                answered=answer_pairs(control_texts,
                                                      baseline_texts))
                            control_pairs = judged_pair_count(
                                objective.metric, False, control_texts,
                                baseline_texts)
                except cancellation.TaskCancelled:
                    # A winner without its verified control is incomplete
                    # evidence — no recommendation for this concept.
                    cancelled = True
                    break
                # A control judged on no pairs has no value, and passes
                # no margin (``sel.control_passes``).
                passed = sel.control_passes(
                    candidate.metric, control_metric, margin)
                evaluated = {
                    "layer": candidate.layer, "alpha": candidate.alpha,
                    "metricValue": candidate.metric,
                    "controlMetricValue": control_metric,
                    "passed": passed}
                if control_pairs is not None:
                    evaluated[JUDGE_SCORED_PAIRS_KEY] = control_pairs
                controls_evaluated.append(evaluated)
                _log(f"{concept_name} control L{candidate.layer} "
                     f"α{candidate.alpha:g}: cell {candidate.metric:g} vs "
                     f"control {sel.metric_text(control_metric)} → "
                     + ("passes" if passed else "fails"))
                if passed:
                    promoted = candidate
                    control_info = {
                        "type": "randomMatchedNorm",
                        "metricValue": control_metric,
                        "margin": margin,
                        # Recipe stamp (cross-engine contract string);
                        # unstamped = legacy (see RANDOM_VECTOR_ALGORITHM).
                        "randomVectorAlgorithm": condition_execution.RANDOM_VECTOR_ALGORITHM}
                    break
            if cancelled:
                break
            if promoted is None:
                if criterion.control_apply_to == "topK":
                    message = sel.top_k_control_failure_message(
                        controls_evaluated, margin)
                else:
                    message = sel.control_failure_message(
                        best.metric,
                        controls_evaluated[0]["controlMetricValue"], margin)
                message = sweep_baseline.with_mark(
                    message, _regenerated_mark(concept_name))
                recommendations[concept_name] = message
                _append_progress({"kind": "recommendation",
                                  "concept": concept_name, "block": message})
                _log(f"{concept_name}: {message}")
                continue
            # The PROMOTED cell may not be the argmax under topK — every
            # downstream stamp (metrics, winningCell, the minted condition)
            # describes the cell that actually passed its control.
            best = promoted

        if objective.metric == "markerDensity":
            metrics_block = {"markerDensity": best.metric,
                             "baselineDensity": baseline_density}
        else:
            baseline_key = ("baselineJudgeScore"
                            if objective.metric == "judgeScore"
                            else "baselineLogprobShift")
            metrics_block = {objective.metric: best.metric,
                             baseline_key: baseline_objective}
        metrics_block.update({"distinct2": best.distinct2,
                              "batteryAccuracy": best.battery_accuracy,
                              "baselineBatteryAccuracy": baseline_accuracy})
        # The coherence gate's own evidence travels WITH the metrics it
        # adjudicated — previously the ratio and the length flag lived only
        # in sweep.csv, so a promotion certificate inheriting this block
        # could not show what its own floor gated on.
        metrics_block.update(sel.selection_report_metrics(
            best.distinct2, baseline_distinct, best.words, baseline_words))
        selection_block: dict = {
            "sweepRun": os.path.basename(run_directory),
            # Per-concept instruments: the provenance block pins the choice
            # file THIS concept's cells were scored on.
            "criterion": criterion.to_dict(objective, concept=concept_name),
            "devPromptsHash": dev.hash,
            # The length the coherence floor was measured at (c18 lesson):
            # a reader comparing this against the manifest's maxTokens can
            # tell whether the winning cell's distinct-2 is study-relevant
            # evidence or short-generation evidence.
            "devMaxTokens": max_tokens,
            "winningCell": {"layer": best.layer, "alpha": best.alpha},
            "metrics": metrics_block,
        }
        if objective is not None and objective.metric == "judgeScore":
            # Where the judging ran and through which credential is
            # RECORDED provenance, not ambient fact (mirrors the deferred
            # path's "judgedOn": "client"). External judges on this branch
            # judged inline on the server.
            selection_block["judgedOn"] = "server"
            if any(ref.kind != "local" for ref in manifest.judges):
                from . import judge_credentials
                try:
                    credential = judge_credentials.resolve()
                except ValueError:
                    credential = None
                if credential is not None:
                    selection_block["judgeCredential"] = {
                        "kind": credential.kind, "source": credential.source}
        selection_block.update(sel.answer_evidence(best, cells, baseline))
        selection_block.update(sel.scored_before_rules_evidence(scored_before_rules))
        if control_info is not None:
            selection_block["control"] = control_info
        if criterion.control_apply_to == "topK":
            # Which cells were controlled and how each fared — the argmax
            # being rejected by its own control is provenance, not trivia.
            selection_block["controlsEvaluated"] = controls_evaluated
        selection_block = sweep_baseline.with_mark(
            selection_block, _regenerated_mark(concept_name))
        recommendations[concept_name] = selection_block
        _append_progress({"kind": "recommendation", "concept": concept_name,
                          "block": selection_block})

    # A baseline that had to be generated again under a judged grid is said on
    # every recommendation that rests on it.
    regenerated = {c: block[sweep_baseline.REGENERATED_KEY]
                   for c, block in recommendations.items() if isinstance(block, dict)
                   and sweep_baseline.REGENERATED_KEY in block}
    regenerated.update({c: mark for c in recommendations if c not in regenerated
                        and (mark := _regenerated_mark(c)) is not None})
    # Where an input changed at a resume, no concept that uses it has a winner:
    # one chosen before the pause was chosen on files a freeze would no longer
    # pin.
    inputs_changed: dict = {}
    if inputs is not None and not cancelled:
        for concept_name in bundles:
            if not inputs.of(concept_name)[0]:
                continue
            mark, said = _no_winner(concept_name)
            inputs_changed[concept_name] = {**mark, "note": said}
            recommendations[concept_name] = said
            _log(f"{concept_name}: {said}")
    # What each awaiting concept's recommendation must carry once it is judged.
    awaiting_blocks: dict = {
        c: sel.scored_before_rules_evidence(scored_before_rules)
        for c in deferred_selection} if deferred_packets else {}
    for stamped in (recommendations, awaiting_blocks):
        for concept_name, block in stamped.items():
            stamped[concept_name] = sweep_inputs.with_note(
                block, sweep_inputs.not_recorded_note(inputs, concept_name))
    sweep_inputs.stamp_notes(run_directory, inputs_changed,
                             sweep_inputs.not_recorded_note(inputs))
    # A continuation's drift record reaches every recommendation (a selection
    # block and a reason string alike), so a reader of the recommendation
    # sees what the cells actually ran under.
    for stamped in (recommendations, awaiting_blocks):
        _stamp_recommendations(stamped,
                               _read_notes(run_directory).get(GENERATION_DRIFT_KEY))
        for concept_name, mark in regenerated.items():
            if concept_name in stamped:
                stamped[concept_name] = sweep_baseline.with_mark(
                    stamped[concept_name], mark)
    sweep_baseline.stamp_notes(run_directory, regenerated)
    csv_path = os.path.join(run_directory, "sweep.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        # A reasoning sweep's rows also carry their answered counts, which
        # live in the progress journal and the selection evidence, never in
        # the CSV: its columns are the ones both engines share.
        writer = csv.DictWriter(handle, fieldnames=fieldnames,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    from . import resume as resume_mod
    if cancelled:
        # A cancelled sweep is an explicit PARTIAL, never "complete"
        # (review 2026-08-03 round 2, P1): recommendations.json is the
        # sweep's completion marker, so writing it here would freeze a
        # partial grid as done. A non-deferred sweep parks exactly like a
        # cancelled study run — the progress journal already holds every
        # completed row and recommendation, so the ordinary resume path
        # finishes the grid (its partial recommendations live only in the
        # journal until then, which is correct: a partial screen must not
        # feed promote's newest-sweep fallback). Deferred sweeps are
        # outside the checkpoint system by design; a cancel leaves them a
        # plain partial to rerun fresh.
        if not deferred_judging:
            _keep_reference()
            _keep_panel()
            resume_mod.write_state(
                run_directory, run_id=os.path.basename(run_directory),
                verb="sweep", completed_records=len(rows), reason="cancel")
        _log(f"sweep cancelled after {len(rows)} cell row(s) — partial, "
             + ("resumable" if not deferred_judging else "rerun it fresh")
             + f" → {run_directory}")
        return run_directory
    # A reasoning sweep's per-cell answered counts, beside sweep.csv and
    # before the completion marker.
    write_answers_summary(run_directory, rows)
    if deferred_judging and deferred_packets:
        for concept_name, block in awaiting_blocks.items():
            if block or recommendations[concept_name] != AWAITING:
                deferred_selection[concept_name][sweep_handover.MARKS_KEY] = {
                    "block": block,
                    "reason": recommendations[concept_name][len(AWAITING):]}
        sweep_judging.write_deferred_judging(
            run_directory, name, manifest, criterion, objective,
            deferred_packets, deferred_map, deferred_selection, dev.hash,
            judge_rubric, judge_rubric_hash, _log,
            finished={c: b for c, b in recommendations.items() if isinstance(b, dict)})
    # Clear the resume pointer BEFORE projection: projection mutates the
    # manifest, so a crash after it would leave a "resumable" directory the
    # epoch guard must refuse — cleared first, that crash reads as an honest
    # partial instead (fresh rerun; add_condition is idempotent).
    resume_mod.clear_state(run_directory)
    # Draft-condition projection happens ONLY here, after the sweep's whole
    # checkpointable life (review 2026-08-03, P1): projecting per concept
    # mid-sweep mutated the manifest between checkpoints, so a multi-concept
    # draft sweep's own recommendations changed content_hash() and the
    # resume epoch guard refused its checkpoint. Resumed concepts
    # (journal-recovered blocks) project here too, over this run's own
    # earlier projection where there is one, so re-projection is idempotent.
    finished = [c for c, b in recommendations.items() if isinstance(b, dict)]
    if manifest.status == "draft" and deferred_packets and finished:
        # The packets are bound to the study as it is now, so nothing is
        # written into it until they are judged: completion writes these too.
        _log("selected without further judging: " + ", ".join(finished)
             + "; written into the draft when the awaiting packets are judged "
               "and the sweep is completed")
    elif manifest.status == "draft":
        from . import held_sweep_conditions as held_mod
        winners = [
            (rec_concept, block) for rec_concept, block in recommendations.items()
            if isinstance(block, dict)
            and isinstance(block.get("winningCell"), dict)
        ]  # failure/awaiting strings project nothing
        # A sweep removes nothing it did not write. A recommendation the
        # answer rules hold back (its grid was scored, in whole or in part,
        # before them) is not used automatically and changes nothing in the
        # draft: the decision is the one promotion makes
        # (`held_sweep_conditions.projection_held`). A condition a person
        # declared under the projected name stays; only an earlier sweep's own
        # projection is replaced.
        sweep_name = os.path.basename(run_directory)
        held = {c for c, b in winners if held_mod.projection_held(b, run_directory)}
        projected = [held_mod.projected_condition(rec_concept, block)
                     for rec_concept, block in winners if rec_concept not in held]
        draft = experiment_store.load_raw(name, root) if projected else {}
        predecessors: dict = {}
        for entry in projected:
            standing = held_mod.standing_condition(draft, entry["name"])
            if standing is None:
                predecessors[entry["name"]] = None
            elif isinstance(standing.get("selection"), dict):
                predecessors[entry["name"]] = run_epoch.condition_sha256(standing)
        # Recorded in this run's own folder first (it is still being written):
        # the epoch guard reads it, so promoting from this run is not refused
        # for the replacement the run itself makes here.
        held_mod.record_replaced(run_directory, sweep_name, [
            held_mod.standing_condition(draft, cname)
            for cname, digest in predecessors.items() if digest is not None])
        # One load, one save — a partial projection cannot exist
        # (review 2026-08-03 round 3, P2).
        outcomes = experiment_store.project_sweep_conditions(
            name, projected, predecessors, root) if projected else {}
        for rec_concept, block in winners:
            condition = f"{rec_concept}-recommended"
            if rec_concept in held:
                cell = block["winningCell"]
                _log(held_mod.not_projected_line(
                    name, rec_concept, cell.get("layer"), cell.get("alpha"),
                    sweep_name, held_mod.promotable(name, run_directory, root)))
            elif outcomes.get(condition) != experiment_store.LEFT:
                _log(f"recommended condition '{condition}' written "
                     "into draft manifest")
        for note in held_mod.draft_notes(name, recommendations, sweep_name, root):
            _log(note)
    elif any(isinstance(b, dict) for b in recommendations.values()):
        _log(f"manifest is {manifest.status} — recommendations reported only")
    # recommendations.json is the sweep's COMPLETION MARKER
    # (resume.completion_file_for): written atomically LAST, so its presence
    # guarantees every required artifact — csv, deferred packets, draft
    # projections — already exists, and the complete-pointer path can trust
    # it without reconciliation (review 2026-08-03 round 2, P1).
    marker_tmp = os.path.join(run_directory, "recommendations.json.tmp")
    with open(marker_tmp, "w", encoding="utf-8") as handle:
        json.dump(recommendations, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(marker_tmp,
               os.path.join(run_directory, "recommendations.json"))
    # Only now, with the marker written, may an earlier attempt's
    # `checkpointed` run-status.json say completed.
    if run_status.settle_after_resumed_completion(
            run_directory,
            completion_file=resume_mod.completion_file_for("sweep"),
            items_written=len(rows)):
        _log("resume: the sweep is complete; its run-status.json, left "
             "checkpointed by an earlier attempt, now says completed")
    _log(f"sweep ({len(rows)} cells) → {run_directory}")
    return run_directory


class SweepAnswers:
    """How a reasoning sweep reads each development generation's answer, by
    the rule a run's arm reads its own (``answer_reading.live_reader``, from
    the sampled ids, with the finish reason read against the same two
    budgets and whether the rendered prompt opens the reasoning block, once
    per prompt)."""

    def __init__(self, reader, model, manifest, reasoning: dict):
        self.reader = reader
        self.stop_ids = truncation_gate.stop_token_ids(model)
        # The reasoning budget these generations actually run under (None
        # when reasoning and answer share ``maxTokens``, as under the legacy
        # switch a checkpointed sweep may continue under).
        self.reasoning_max_tokens = reasoning.get("reasoning_max_tokens")
        self.think_close_id = None
        self.boundary = None
        if self.reasoning_max_tokens:
            from . import reasoning_channel
            self.think_close_id = truncation_gate.think_close_token_id(
                getattr(model, "tokenizer", None))
            self.boundary = reasoning_channel.boundary_factory(
                model, manifest.prompt_mode)
        self.system_prompt = manifest.system_prompt
        self.effort = reasoning.get("reasoning_effort")
        self._opens: dict = {}

    def read(self, text: str, token_ids: list, max_tokens: int,
             prompt: str) -> answer_reading.AnswerReading:
        finish = truncation_gate.finish_reason(
            token_ids, max_tokens=max_tokens, stop_ids=self.stop_ids,
            reasoning_max_tokens=self.reasoning_max_tokens,
            think_close_id=self.think_close_id,
            reasoning_boundary=self.boundary)
        if prompt not in self._opens:
            self._opens[prompt] = self.reader.opens_in_prompt(
                prompt, system_prompt=self.system_prompt,
                reasoning_effort=self.effort)
        return self.reader.read(text, token_ids=token_ids, finish_reason=finish,
                                opens_in_prompt=self._opens[prompt])


def sweep_answers(model, manifest, reasoning: dict) -> SweepAnswers | None:
    """The answer reader for a sweep's study generations, or None when they
    do not reason: the study declares no reasoning and its template does not
    reason anyway (``answer_reading.live_reader``'s own rule)."""
    reader = answer_reading.live_reader(
        model, prompt_mode=manifest.prompt_mode,
        thinking=manifest.qwen_thinking_enabled)
    return None if reader is None else SweepAnswers(reader, model, manifest, reasoning)


class DevTexts(list):
    """A cell's development texts as generated (the whole output, which the
    text metrics read), with each one's answer reading on a sweep whose
    generations reason (None otherwise)."""

    def __init__(self):
        super().__init__()
        self.readings: list | None = None

    def add(self, text: str, reading) -> None:
        self.append(text)
        if reading is not None:
            if self.readings is None:
                self.readings = []
            self.readings.append(reading)

    def counts(self) -> dict:
        """``SweepCell`` keywords: answered out of generated, or nothing."""
        if self.readings is None:
            return {}
        return {"answered": sum(1 for r in self.readings if r.has_answer),
                "generations": len(self.readings)}


def answer_texts(texts) -> list:
    """What a reader that scores answers (the judge, inline or deferred)
    reads: each text's answer (empty when it wrote none) on a sweep whose
    generations reason, else the texts themselves."""
    readings = getattr(texts, "readings", None)
    if readings is None:
        return texts
    return [r.text() for r in readings]


#: The progress-journal row (and ``sweep-answers.json`` cell, and
#: ``controlsEvaluated`` entry) key for how many development items a
#: reasoning sweep's judged preference rests on: items whose baseline wrote
#: an answer. 0 means judged on no pairs, and the objective is then empty.
#: Absent on a sweep that does not reason and on other objectives.
JUDGE_SCORED_PAIRS_KEY = "judgeScoredPairs"


def judged_pair_count(metric: str, deferred: bool, texts, baseline_texts):
    """:data:`JUDGE_SCORED_PAIRS_KEY`'s value for an inline judgeScore cell
    or control on a reasoning sweep, else None."""
    if metric != "judgeScore" or deferred:
        return None
    pairs = answer_pairs(texts, baseline_texts)
    if pairs is None:
        return None
    return sum(1 for _cell, base in pairs if base)


def _resumed_objective(row: dict):
    """A journal row's objective; None for one judged on no pairs."""
    value = row.get("objective")
    return None if value in (None, "") else float(value)


def answer_pairs(texts, baseline_texts) -> list | None:
    """Per item, whether the steered (or control) text and the baseline text
    each wrote an answer, on a sweep whose generations reason; None
    elsewhere, so every pair is judged as it always was."""
    cell = getattr(texts, "readings", None)
    base = getattr(baseline_texts, "readings", None)
    if cell is None or base is None:
        return None
    return [(c.has_answer, b.has_answer) for c, b in zip(cell, base)]


#: The selection-context keys a deferred reasoning sweep's pairs left away
#: from the judge are counted under (``sweep_judging.emit_judging_packets``).
STEERED_NO_ANSWER_KEY = "pairsSteeredNoAnswer"
BASELINE_NO_ANSWER_KEY = "pairsBaselineNoAnswer"


def unjudged_fields(counts) -> dict:
    if not counts:
        return {}
    return {STEERED_NO_ANSWER_KEY: counts["steeredNoAnswer"],
            BASELINE_NO_ANSWER_KEY: counts["baselineNoAnswer"]}


#: The progress-journal row keys a reasoning sweep's counts are kept under
#: (never ``sweep.csv`` columns).
ANSWERED_KEY = "answeredDevGenerations"
GENERATIONS_KEY = "devGenerations"


def answer_count_fields(texts) -> dict:
    counts = texts.counts() if isinstance(texts, DevTexts) else {}
    if not counts:
        return {}
    return {ANSWERED_KEY: counts["answered"], GENERATIONS_KEY: counts["generations"]}


def cell_count_fields(cell) -> dict:
    if cell.answers_unknown:
        return {sweep_evidence.ROW_ANSWERS_UNKNOWN_KEY: True}
    if cell.generations is None:
        return {}
    return {ANSWERED_KEY: cell.answered, GENERATIONS_KEY: cell.generations}


def resumed_answer_counts(row: dict) -> dict:
    """A journal row's counts as ``SweepCell`` keywords; none for a row of a
    sweep that does not reason, or written before the counts existed, and
    ``answers_unknown`` for one whose answers could not be established
    (``sweep_evidence.settle_resumed_answers``)."""
    if row.get(sweep_evidence.ROW_ANSWERS_UNKNOWN_KEY) is True:
        return {"answers_unknown": True}
    if row.get(GENERATIONS_KEY) in (None, ""):
        return {}
    return {"answered": int(row[ANSWERED_KEY]),
            "generations": int(row[GENERATIONS_KEY])}


#: The ``config.json`` notes key a sweep records the settings its
#: generations ran under in. Every cell of a sweep runs under the same ones.
GENERATION_NOTES_KEY = "sweepGeneration"


def _generation_settings(manifest, model, reasoning: dict, *, prompt_mode: str,
                         thinking: bool, max_tokens: int) -> dict:
    """What one kind of sweep generation ran under, as its evidence says it:
    the effort the renderer applied (the declared one, or the legacy
    boolean's meaning), the effort the model's input actually carried by the
    pinned template's rule (``agent_identity.rendered_effort``), the
    reasoning budget (None: ``maxTokens`` counts reasoning and answer
    together, as it always did), and the answer budget."""
    effort = prompt_render.resolve_reasoning_effort(
        reasoning.get("reasoning_effort"), thinking)
    capabilities = prompt_render.capabilities_for(
        manifest.model_id, tokenizer=getattr(model, "tokenizer", None),
        revision=manifest.model_revision)
    return {"promptMode": prompt_mode,
            "reasoningEffort": effort,
            "renderedReasoningEffort": agent_identity.rendered_effort(
                effort, manifest.model_id, capabilities, prompt_mode=prompt_mode),
            "reasoningMaxTokens": reasoning.get("reasoning_max_tokens"),
            "maxTokens": max_tokens}


#: The ``config.json`` notes key (and selection-block key) a sweep continued
#: from a checkpoint under settings other than the ones it resolves for its
#: study now records why in: a list, one entry per continuation that found a
#: difference, in the style of a pipeline's ``epochDriftAtContinuation``. A
#: submitted sweep is never refused for such a difference after compute was
#: spent: it continues, loudly, and is stamped so the comparison can be
#: judged later.
GENERATION_DRIFT_KEY = "generationDriftAtContinuation"
#: The selection-block key carrying the same facts as one sentence.
GENERATION_DRIFT_NOTE_KEY = "generationDriftNote"

#: The continuation kinds an entry names.
DRIFT_PREDATES_RECORD = "checkpointPredatesRecord"
DRIFT_RECORDED_KEPT = "recordedSettingsKept"
DRIFT_MIXED = "mixedGrid"
#: Not written into a run: what promotion reads for a sweep of a reasoning
#: study that COMPLETED without a :data:`GENERATION_NOTES_KEY` record
#: (``promote._completed_before_record_entry``). Its ``ranUnder`` is the
#: legacy thinking switch alone where the run's engine establishes it, else
#: empty with :data:`RAN_UNDER_UNKNOWN_KEY` true.
DRIFT_COMPLETED_BEFORE_RECORD = "completedBeforeRecord"
RAN_UNDER_UNKNOWN_KEY = "ranUnderUnknown"
#: Where a ``completedBeforeRecord`` entry's rendered level was read from:
#: the run's own capability stamp, or the model's name alone (the id
#: heuristic), which is an inference and is said to be one.
RENDERING_READ_FROM_KEY = "renderingReadFrom"
RENDERING_FROM_STAMP = "runCapabilityStamp"
RENDERING_FROM_MODEL_NAME = "modelName"


@dataclass
class Continuation:
    """How a checkpointed sweep continues: ``reasoning`` (None: under the
    settings it resolves now) with its ``arming`` and ``settings``, and the
    drift ``entry`` to stamp, None when nothing differs."""
    reasoning: dict | None
    arming: object
    settings: dict
    entry: dict | None
    record_settings: bool
    log_line: str | None


def _read_notes(run_directory: str) -> dict:
    notes = _read_notes_checked(run_directory)
    return notes if isinstance(notes, dict) else {}


#: What :func:`_read_notes_checked` answers for a ``config.json`` that cannot
#: be read, or whose notes are not an object.
_UNREADABLE = object()


def _read_notes_checked(run_directory: str):
    """``config.json``'s notes: a dict (empty when the file has no notes, as
    an old run's may not), or :data:`_UNREADABLE`."""
    try:
        with open(os.path.join(run_directory, "config.json"),
                  encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, ValueError):
        return _UNREADABLE
    if not isinstance(config, dict):
        return _UNREADABLE
    notes = config.get("notes", {})
    return notes if isinstance(notes, dict) else _UNREADABLE


def _positive_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _reproducible_reasoning(recorded) -> dict | None:
    """The reasoning keywords a recorded generation-settings record names,
    or None when the record is not one this engine can read: not an object,
    no ``devPrompts`` object, an effort it does not know, a reasoning budget
    that is not a positive integer, or an answer budget that is not one."""
    if not isinstance(recorded, dict):
        return None
    dev = recorded.get("devPrompts")
    if not isinstance(dev, dict):
        return None
    effort = dev.get("reasoningEffort")
    budget = dev.get("reasoningMaxTokens")
    if not isinstance(effort, str) or effort not in prompt_render.REASONING_EFFORTS:
        return None
    if budget is not None and not _positive_int(budget):
        return None
    if not _positive_int(dev.get("maxTokens")):
        return None
    return agent_identity.generation_reasoning_kwargs(effort, budget,
                                                      agent_backed=False)


def _continuation(run_directory: str, current: dict, manifest,
                  armed) -> Continuation:
    """What a checkpointed sweep continues under (the review's E2 follow-up).

    The settings its completed cells ran under are its ``config.json``
    record, or, for a checkpoint written before the record existed, the
    legacy thinking switch alone (the highest effort, one budget shared by
    reasoning and answer). The study's declared protocol cannot differ (the
    manifest hash is pinned), so a difference comes from the engine resolving
    the same study differently: before the record, a different resolver, or
    a tokenizer or template that renders differently.

    - Nothing differs: continue, nothing stamped.
    - The recorded settings can be reproduced (re-resolving their effort and
      budget gives exactly the record): continue under them, for every
      remaining cell, a regenerated baseline, the controls, and the battery,
      so the grid stays one comparable grid; stamped.
    - They cannot, or the record cannot be read at all (damaged, of a shape
      or a level this engine does not know): continue under the current ones
      and stamp the grid as mixed, naming the cells that ran under the
      record. An unreadable record is kept verbatim in the entry.

    Total by design: a checkpointed sweep is never refused or killed for its
    generation settings after compute was spent.
    """
    notes = _read_notes_checked(run_directory)
    if notes is _UNREADABLE:
        return _mixed_continuation(current, _NO_RECORD, readable=False,
                                   why="its config.json could not be read")
    predates = GENERATION_NOTES_KEY not in notes
    if predates:
        try:
            _arming, recorded = armed({})
        except Exception as exc:  # never kill a continuation over its record
            return _mixed_continuation(
                current, _NO_RECORD, readable=False,
                why=("the legacy settings a checkpoint from before the record "
                     f"ran under cannot be rendered ({type(exc).__name__}: {exc})"))
    else:
        recorded = notes[GENERATION_NOTES_KEY]
    if recorded == current:
        return Continuation(None, None, current, None, False, None)
    candidate = _reproducible_reasoning(recorded)
    if candidate is None:
        return _mixed_continuation(
            current, recorded, readable=False,
            why=f"its {GENERATION_NOTES_KEY} record is not one this engine "
                "can read")
    try:
        arming, reproduced = armed(candidate)
    except Exception as exc:  # a record the renderer cannot take: unreadable
        return _mixed_continuation(
            current, recorded, readable=False,
            why=(f"its {GENERATION_NOTES_KEY} record cannot be rendered by "
                 f"this engine ({type(exc).__name__}: {exc})"))
    if reproduced == recorded:
        entry = {"kind": (DRIFT_PREDATES_RECORD if predates
                          else DRIFT_RECORDED_KEPT),
                 "ranUnder": recorded, "studySettings": current}
        why = ("was checkpointed before the engine recorded its generation "
               "settings" if predates else
               "recorded generation settings this engine no longer resolves "
               "for its study")
        line = (f"⚠︎ CONTINUING UNDER THE CHECKPOINT'S SETTINGS: this sweep {why}; "
                "its completed cells ran under "
                + _settings_phrase(recorded["devPrompts"])
                + ", not the study's "
                + _settings_phrase(current["devPrompts"])
                + ", so every remaining cell, the baseline, the controls, and "
                "the battery continue under them, and the run is stamped "
                f"{GENERATION_DRIFT_KEY}")
        return Continuation(candidate, arming, recorded, entry,
                            predates, line)
    return _mixed_continuation(current, recorded, readable=True)


#: The mixed-grid entry key that marks an earlier record this engine could
#: not read, and the key its verbatim value is kept under.
PREVIOUS_UNREADABLE_KEY = "previousUnreadable"
PREVIOUS_RECORD_KEY = "previousRecord"


#: No record at all to keep (the config.json itself could not be read).
_NO_RECORD = object()


def _mixed_continuation(current: dict, recorded, *, readable: bool,
                        why: str | None = None) -> Continuation:
    """Continue under the current settings and stamp a mixed grid. For an
    unreadable record the entry's ``previous`` is ``{"devPrompts": {}}``
    (the shape every reader of a mixed entry needs), with
    :data:`PREVIOUS_UNREADABLE_KEY` true and the record kept verbatim under
    :data:`PREVIOUS_RECORD_KEY` (absent when there was none to keep)."""
    if readable:
        entry = {"kind": DRIFT_MIXED, "previous": recorded,
                 "continuedUnder": current}
        line = ("⚠︎ MIXED GRID: the settings this sweep's completed cells ran "
                "under (" + _settings_phrase(recorded.get("devPrompts"))
                + ") cannot be reproduced by this engine, so the remaining "
                "cells continue under " + _settings_phrase(current["devPrompts"])
                + f"; the run is stamped {GENERATION_DRIFT_KEY}, naming which "
                "cells ran under which")
    else:
        entry = {"kind": DRIFT_MIXED, "previous": {"devPrompts": {}},
                 "continuedUnder": current, PREVIOUS_UNREADABLE_KEY: True}
        if recorded is not _NO_RECORD:
            entry[PREVIOUS_RECORD_KEY] = recorded
        line = ("⚠︎ MIXED GRID: the record of the settings this sweep's "
                f"completed cells ran under cannot be read ({why}), so the "
                "remaining cells continue under "
                + _settings_phrase(current["devPrompts"])
                + f"; the run is stamped {GENERATION_DRIFT_KEY}, naming the "
                "cells that ran under the unread settings")
    return Continuation(None, None, current, entry, True, line)


def _settings_phrase(dev) -> str:
    """One generation-settings record in words (any value: a field that is
    missing reads as None)."""
    if not isinstance(dev, dict):
        dev = {}
    effort = dev.get("reasoningEffort")
    rendered = dev.get("renderedReasoningEffort")
    budget = dev.get("reasoningMaxTokens")
    words = f"reasoning effort {effort}"
    if rendered is not None and rendered != effort:
        words += f" (rendered as {rendered})"
    if budget:
        words += (f" with a reasoning budget of {budget} tokens beside an "
                  f"answer budget of {dev.get('maxTokens')}")
    else:
        words += (f" under one budget of {dev.get('maxTokens')} tokens shared "
                  "by reasoning and answer")
    return words


def _cell_names(rows) -> list[dict]:
    return [{"concept": r.get("concept"), "layer": int(r["layer"]),
             "alpha": float(r["alpha"])} for r in rows]


def _named_cell_key(cell):
    """A named cell as a set key, or None for one that is not of the shape
    the engine writes (a value that is a list or an object names no cell, and
    is never inserted into a set)."""
    if not isinstance(cell, dict):
        return None
    key = (cell.get("concept"), cell.get("layer"), cell.get("alpha"))
    if not all(v is None or isinstance(v, (str, int, float)) for v in key):
        return None
    return key


def _stamp_continuation(run_directory: str, continuation: Continuation,
                        resumed_rows: list, *, regenerates_baseline: bool) -> None:
    """Record a continuation's drift entry in ``config.json``'s notes, and
    the settings the sweep now generates under as its
    :data:`GENERATION_NOTES_KEY`. An entry already recorded by an earlier
    continuation is not repeated. A mixed grid names the cells that ran
    under the earlier settings (every completed row not already named by an
    earlier entry; the baseline is layer -1), and whether a judgeScore
    sweep's baseline texts were regenerated under the later ones.

    The stamp is evidence, not a gate: a config.json that cannot be read or
    written, or a drift list that is not a list (kept aside verbatim), never
    kills the continuation it records."""
    path = os.path.join(run_directory, "config.json")
    try:
        with open(path, encoding="utf-8") as handle:
            raw = handle.read()
    except (OSError, ValueError):
        raw = None
    try:
        config = json.loads(raw) if raw is not None else None
    except ValueError:
        config = None
    if not isinstance(config, dict):
        # The stamp must still land: what was there is kept verbatim.
        config = {"configUnreadable": raw}
    notes = config.get("notes")
    if not isinstance(notes, dict):
        if "notes" in config:
            config["notesUnreadable"] = config["notes"]
        notes = config["notes"] = {}
    entries = notes.get(GENERATION_DRIFT_KEY)
    if not isinstance(entries, list):
        if GENERATION_DRIFT_KEY in notes:
            notes[GENERATION_DRIFT_KEY + "Unreadable"] = entries
        entries = notes[GENERATION_DRIFT_KEY] = []
    entry = dict(continuation.entry)
    if entry["kind"] == DRIFT_MIXED:
        named = set()
        for e in entries:
            cells = e.get("cellsUnderPrevious") if isinstance(e, dict) else None
            for c in cells if isinstance(cells, list) else []:
                named.add(_named_cell_key(c))
        entry["cellsUnderPrevious"] = [
            c for c in _cell_names(resumed_rows)
            if _named_cell_key(c) not in named]
        entry["baselineRegenerated"] = regenerates_baseline
        entries.append(entry)
    elif not any(isinstance(e, dict)
                 and e.get("ranUnder") == entry["ranUnder"]
                 and e.get("studySettings") == entry["studySettings"]
                 for e in entries):
        entries.append(entry)
    if continuation.record_settings:
        notes[GENERATION_NOTES_KEY] = continuation.settings
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError) as exc:
        print(f"warning: could not stamp {GENERATION_DRIFT_KEY}: {exc}")


def generation_drift_note(entries: list) -> str | None:
    """The drift entries of :data:`GENERATION_DRIFT_KEY` as sentences a
    reader of a recommendation sees, or None when there are none."""
    sentences = []
    for e in entries if isinstance(entries, list) else []:
        # An entry that is not what the engine writes (a damaged or
        # hand-edited record) is passed over, never an error: reading a
        # stamp must not stop a promotion. The Mac reads it the same way.
        if not readable_drift_entry(e):
            continue
        kind = e.get("kind")
        if kind == DRIFT_COMPLETED_BEFORE_RECORD:
            study = _settings_phrase(e["studySettings"]["devPrompts"])
            sentences.append(
                "The settings this sweep's cells ran under are not recorded: "
                "it completed without a record of its generation settings, "
                "and nothing in the run establishes them; the study declares "
                + study + "."
                if e.get(RAN_UNDER_UNKNOWN_KEY) is True else
                "This sweep's cells ran under "
                + _settings_phrase(e["ranUnder"]["devPrompts"])
                + ", not the study's declared " + study
                + ": it completed under an engine that did not record its "
                "generation settings, and an engine of that version gave every "
                "generation the thinking switch alone."
                + (" How the model's template rendered that switch is inferred "
                   "from the model's name alone: the run records no reading of "
                   "its template."
                   if e.get(RENDERING_READ_FROM_KEY) == RENDERING_FROM_MODEL_NAME
                   else ""))
        elif kind in (DRIFT_PREDATES_RECORD, DRIFT_RECORDED_KEPT):
            sentences.append(
                "This sweep's cells ran under "
                + _settings_phrase(e["ranUnder"]["devPrompts"])
                + ", not the study's declared "
                + _settings_phrase(e["studySettings"]["devPrompts"])
                + (": it was checkpointed before the engine recorded its "
                   "generation settings, and continued under the settings its "
                   "completed cells ran under."
                   if kind == DRIFT_PREDATES_RECORD else
                   ": it continued under the settings recorded at its "
                   "checkpoint."))
        elif kind == DRIFT_MIXED:
            cells = e.get("cellsUnderPrevious")
            count = len(cells) if isinstance(cells, list) else 0
            earlier = ("settings whose record could not be read"
                       if e.get(PREVIOUS_UNREADABLE_KEY) is True else
                       _settings_phrase(e["previous"]["devPrompts"]))
            sentences.append(
                f"This grid is mixed: {count} row(s) completed before a "
                "checkpoint ran under "
                + earlier
                + ", and the rest under "
                + _settings_phrase(e["continuedUnder"]["devPrompts"])
                + f" (the earlier settings could not be reproduced; "
                f"{GENERATION_DRIFT_KEY} names the cells).")
    return " ".join(sentences) or None


def readable_drift_entry(entry) -> bool:
    """Whether a drift entry has the settings its kind's sentence reads."""
    if not isinstance(entry, dict):
        return False
    kind = entry.get("kind")
    # A kind of another shape (a list, an object) is no kind this engine
    # writes: passed over, never an unhashable lookup.
    if not isinstance(kind, str):
        return False
    needed = {DRIFT_PREDATES_RECORD: ("ranUnder", "studySettings"),
              DRIFT_RECORDED_KEPT: ("ranUnder", "studySettings"),
              DRIFT_COMPLETED_BEFORE_RECORD: ("ranUnder", "studySettings"),
              DRIFT_MIXED: ("previous", "continuedUnder")}.get(kind)
    if needed is None:
        return False
    return all(isinstance(entry.get(key), dict)
               and isinstance(entry[key].get("devPrompts"), dict)
               for key in needed)


def _stamp_recommendations(recommendations: dict, entries: list) -> None:
    """Carry the run's drift record into every recommendation: a selection
    block gains :data:`GENERATION_DRIFT_KEY` and its note, and a reason
    string ends with the note."""
    note = generation_drift_note(entries)
    if note is None:
        return
    for concept, block in list(recommendations.items()):
        if isinstance(block, dict):
            block[GENERATION_DRIFT_KEY] = entries
            block[GENERATION_DRIFT_NOTE_KEY] = note
        elif isinstance(block, str) and note not in block:
            recommendations[concept] = f"{block} — note: {note}"


#: The file a reasoning sweep's per-cell answered counts are written to,
#: beside ``sweep.csv`` (whose columns both engines share and the Mac app
#: parses) and before ``recommendations.json``, the completion marker.
ANSWERS_FILE = "sweep-answers.json"
ANSWERS_SCHEMA = 1


def answers_summary(rows: list[dict]) -> dict | None:
    """Every concept's baseline and cell answered counts from the grid's
    rows, with the cells no development generation answered
    (``excludedUnanswered``): what a grid needs to mark a cell. A row of a
    continued sweep whose answers were read from its retained texts says so
    (``sweep_evidence.ANSWERS_FROM_TEXT_KEY``), and one whose answers could
    not be established is listed under ``answersUnknown`` with no counts.
    None on a sweep that does not reason (no row carries counts)."""
    unknown_key = sweep_evidence.ROW_ANSWERS_UNKNOWN_KEY
    if not any(r.get(GENERATIONS_KEY) not in (None, "")
               or r.get(unknown_key) is True for r in rows):
        return None
    concepts: dict = {}
    for r in rows:
        unknown = r.get(unknown_key) is True
        if r.get(GENERATIONS_KEY) in (None, "") and not unknown:
            continue
        if r.get("concept") is not None and not isinstance(r.get("concept"), str):
            continue  # a damaged journal row names no concept to list it under
        entry = concepts.setdefault(r["concept"], {"baseline": None,
                                                   "cells": [],
                                                   "excludedUnanswered": []})
        if unknown:
            entry.setdefault(unknown_key, []).append(
                {"layer": int(r["layer"]), "alpha": float(r["alpha"])})
            continue
        answered = int(r[ANSWERED_KEY])
        generations = int(r[GENERATIONS_KEY])
        counts = {ANSWERED_KEY: answered, GENERATIONS_KEY: generations}
        if r.get(sweep_evidence.ANSWERS_FROM_TEXT_KEY) is True:
            counts[sweep_evidence.ANSWERS_FROM_TEXT_KEY] = True
        if int(r["layer"]) == -1:
            entry["baseline"] = counts
            continue
        cell = {"layer": int(r["layer"]), "alpha": float(r["alpha"]), **counts}
        if r.get(JUDGE_SCORED_PAIRS_KEY) is not None:
            cell[JUDGE_SCORED_PAIRS_KEY] = int(r[JUDGE_SCORED_PAIRS_KEY])
        entry["cells"].append(cell)
        if generations > 0 and answered == 0:
            entry["excludedUnanswered"].append(
                {"layer": cell["layer"], "alpha": cell["alpha"]})
    return {"schema": ANSWERS_SCHEMA, "concepts": concepts}


def write_answers_summary(run_directory: str, rows: list[dict]) -> None:
    summary = answers_summary(rows)
    if summary is None:
        return
    path = os.path.join(run_directory, ANSWERS_FILE)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _sweep_notes(model, generation: dict, *,
                 readouts_follow_rule: bool = False) -> dict:
    """The sweep's ``config.json`` notes: its prompt reading, and the
    settings its generations ran under (:data:`GENERATION_NOTES_KEY`)."""
    return {**(_prompt_reading_notes(
                model, readouts_follow_rule=readouts_follow_rule) or {}),
            GENERATION_NOTES_KEY: generation}


def _prompt_reading_notes(model, *,
                          readouts_follow_rule: bool = False) -> dict | None:
    """The sweep's prompt reading for its config.json notes: the rule the
    sweep resolved (``sweep`` sets it), with the counts left empty, since a
    sweep's prompts are not measured for it.

    ``readouts_follow_rule`` (a sweep with a selection criterion, from the
    release that made its choice objective and its battery's choice items
    read by this rule) adds ``prompt_reading.READOUTS_KEY``, the mark a
    resumed sweep reads to continue as it began."""
    reading = prompt_reading.active_reading.get()
    if reading is None:
        return None
    return {prompt_reading.RECORD_KEY: prompt_reading.record(
        reading, device=generate._model_device(model), counts=None,
        readouts_follow_rule=readouts_follow_rule)}


def _sweep_impl(name, manifest, model, root, layer_fractions, alphas, prompt,
                should_cancel, _log) -> str:
    bundles = vector_materialization.extract_all(model, manifest, root)
    run_directory = paths.make_unique_run_directory(f"exp-{name}-sweep", root)
    # The run's own arms' reasoning protocol (see ``_sweep_with_spec``).
    study_reasoning = agent_identity.study_arm_reasoning_kwargs(manifest)
    answers = sweep_answers(model, manifest, study_reasoning)
    run_artifacts.write_config_snapshot(
        manifest, run_directory, "sweep", model=model, root=root, log=_log,
        notes=_sweep_notes(model, {
            "devPrompts": _generation_settings(
                manifest, model, study_reasoning,
                prompt_mode=manifest.prompt_mode,
                thinking=manifest.qwen_thinking_enabled,
                max_tokens=manifest.max_tokens)}))
    sweep_prompt = prompt or (manifest.task_description or "Write a short paragraph.")

    rows = []
    cancelled = False
    for concept_name, bundle in bundles.items():
        if cancellation.observe_cancel(should_cancel, _log, f"concept={concept_name}"):
            cancelled = True
            break
        rubric = scoring.MarkerRubric.from_directory(paths.concept_directory(concept_name, root))
        layer_count = bundle.vectors.layer_count
        # The legacy grid carries the same zero-injection hazard as the spec'd
        # one, so it asks the same question (see concept_sweep_layers). Its own
        # fraction→layer resolution is kept verbatim (declared order, duplicates
        # and all) so a non-SAE concept sweeps exactly the cells it always did.
        legacy_layers = [min(layer_count - 1, int(layer_count * fraction))
                         for fraction in layer_fractions]
        for layer in layer_resolution.concept_sweep_layers(
                next(c for c in manifest.concepts if c.name == concept_name),
                bundle.vectors, legacy_layers, _log):
            for alpha in alphas:
                cell = generate.CellInjection(layer=layer, vector=bundle.vectors.per_layer[layer], alpha=alpha)
                # On a sweep whose generations reason, the sampled ids are
                # kept so the text's answer can be read from them; every
                # other call is the call it always was.
                ids_kwargs = {"token_ids_out": []} if answers is not None else {}
                text = generate.generate(model, sweep_prompt, model_id=manifest.model_id,
                                max_tokens=manifest.max_tokens, temperature=0.0,
                                injections=[cell], prompt_mode=manifest.prompt_mode,
                                system_prompt=manifest.system_prompt,
                                qwen_thinking_enabled=manifest.qwen_thinking_enabled,
                                **ids_kwargs, **study_reasoning)
                reading = (answers.read(text, ids_kwargs["token_ids_out"],
                                        manifest.max_tokens, sweep_prompt)
                           if answers is not None else None)
                # Same qualitative-record rule as the spec'd sweep: the text
                # this row was scored on is evidence, not disposable.
                sweep_evidence.append_dev_generation(
                    run_directory, kind="cell", concept=concept_name,
                    layer=layer, alpha=alpha, prompt_index=0, text=text,
                    answer_status=None if reading is None else reading.status)
                rows.append({
                    "concept": concept_name, "layer": layer, "alpha": alpha,
                    "markerDensity": rubric.density(text) if rubric else "",
                    "distinct2": scoring.distinct_bigram_ratio(text), "words": scoring.word_count(text),
                })
    csv_path = os.path.join(run_directory, "sweep.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["concept", "layer", "alpha",
                                                    "markerDensity", "distinct2", "words"])
        writer.writeheader()
        writer.writerows(rows)
    _log(f"sweep ({len(rows)} cells{', cancelled early' if cancelled else ''}) → {run_directory}")
    return run_directory
