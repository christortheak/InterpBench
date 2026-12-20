"""Resolve effective interventions and execute one condition with scoped adapter cleanup.

This owner never imports the task compatibility facade.
"""
from __future__ import annotations
import contextlib
import os
import random
from contextlib import contextmanager
from dataclasses import dataclass, field
from .. import memory_diagnostic
from ..steering import vector_math as vm
from ..steering import residual_norm_convention as norm_convention
from . import command_vocabulary as vocabulary
from . import agent_identity, judicial, lifecycle_gates, paths, prompt_reading, prompt_render
from . import response_format
from . import resume as resume_mod
from . import system_prompt as system_prompt_mod
from . import truncation_gate
from . import cancellation
from . import execution_reporting
from . import generate
from . import manifest as manifest_module
from . import sampling as sampling_module
from . import scoring
from . import steering_layers
from . import task_inputs
from . import vector_materialization


def residual_norm_at(norms, layer: int, *, artifact: str, where: str) -> float:
    """The α denominator at ``layer``, or the ONE typed refusal every verb
    shares (2026-08-28 audit, F7/F13).

    ``where`` is the caller's own subject ("condition 'x'", "concept 'y'",
    "variant 'z'") and is the only thing that differs between the sites; the
    sentence after it is byte-identical here, in ``model_variant`` and on the
    Swift engine. Before this existed the condition path substituted 0.0 and
    refused as ``degenerateData`` while the sweep and variant paths clamped to
    the last entry — one artifact, three answers, two of them silent.
    """
    problem = norm_convention.residual_norm_problem(
        norms, layer, artifact=artifact)
    if problem is not None:
        raise RuntimeError(f"{where}: {problem}")
    return float(norms[layer])


def condition_injections(condition, bundles: dict[str, vector_materialization.ConceptVectorBundle],
                          *, preflight: bool = True) -> list[generate.CellInjection]:
    """Resolve a condition's slots to per-layer injection cells, applying the
    layer band and norm-unit alpha conversion (parallel to
    ChatService.currentInjections).

    ``preflight=False`` resolves the same cells without the ablation
    mean-alignment advisory. The ONE caller that passes it is the run-start
    intervention-scope stamp (:mod:`.intervention_scope`), which resolves the
    whole matrix a second time purely to describe it: the advisory belongs to
    the condition loop that executes the arm, and a provenance stamp must
    neither duplicate it nor pre-empt the log line it belongs next to."""
    injections: list[generate.CellInjection] = []
    for slot in condition.slots:
        bundle = bundles.get(slot.concept)
        if bundle is None:
            # 2026-08-28 audit, F8. This used to `continue`, silently dropping
            # the slot: the condition then executed weaker — or, for a
            # single-slot condition, as an unlabelled baseline — under a
            # steered arm's name, and nothing in the run record said so. The
            # Swift twin (`ExperimentTasks.injections(for:extractions:)`) has
            # always thrown here; the sentence is byte-identical to its
            # `reason`, and `Manifest.verify` now catches the same state at
            # verify time so a run rarely has to.
            raise RuntimeError(
                f"condition '{condition.name}' references unextracted concept "
                f"'{slot.concept}'")
        layer_count = bundle.vectors.layer_count
        # A steering slot at a layer the vector does not have refuses. It
        # used to be moved to the nearest end here, while the Swift engine
        # steered a different band or ended the process (see
        # steering_layers). An ablating slot covers every layer, so its layer
        # is not where it acts and is not read.
        center = 0 if slot.is_ablation else steering_layers.slot_center(
            condition.name, slot.concept, slot.layer, layer_count)
        half = max(0, condition.band_width // 2)  # Swift uses width / 2
        # Ablation covers the whole network: removing a direction at one layer
        # is usually undone by the layers above it. Steering keeps its declared
        # layer widened by the condition's band.
        is_ablation = slot.is_ablation
        first = 0 if is_ablation else max(0, center - half)
        last = layer_count - 1 if is_ablation else min(layer_count - 1, center + half)
        if (preflight and is_ablation
                and condition.control_type != "randomDirectionAblation"):
            # Ablation mean-alignment preflight (2026-08-06 collapse study):
            # a direction sharing a large component with the neutral residual
            # mean collapses generation into single-token repetition at λ=1.
            # Diagnostic only here — a frozen manifest's semantics are never
            # changed under it (post-submit drift policy: continue loudly).
            _warn_on_mean_aligned_ablation(
                concept=slot.concept,
                vectors=bundle.vectors.per_layer[first:last + 1],
                first_layer=first,
                neutral_mean=(bundle.neutral_mean_per_layer[first:last + 1]
                              if bundle.neutral_mean_per_layer else None),
                where=f"condition '{condition.name}'")
        for layer in range(first, last + 1):
            vector = bundle.vectors.per_layer[layer]
            vector_norm = vm.l2_norm(vector)
            if vector_norm <= 0:
                continue
            if is_ablation and condition.control_type == "randomDirectionAblation":
                # The ablation analogue of the matched-norm control. Norm
                # matching is meaningless for a projection — the removal is
                # scaled by what the residual stream contains, not by the
                # direction's length — so the control removes a random
                # DIRECTION instead: is the effect specific to this direction,
                # or does removing any rank-1 subspace do it?
                vector = _matched_norm_random(
                    seed_text=f"{condition.name}|{slot.concept}|{layer}",
                    dimension=len(vector), norm=vector_norm)
            elif condition.control_type == "randomMatchedNorm":
                # Magnitude/noise control: a deterministic random direction with
                # the SAME L2 norm as the concept vector at this layer. Seeded
                # from stable identifiers only, so the cell is reproducible and
                # identical across re-runs of the frozen study.
                vector = _matched_norm_random(
                    seed_text=f"{condition.name}|{slot.concept}|{layer}",
                    dimension=len(vector), norm=vector_norm)
            alpha = slot.alpha
            # λ is never scaled by the residual norm: that denominator makes α
            # comparable across concepts and layers, while ablation removes
            # exactly what is present and so already scales itself.
            if condition.alpha_in_norm_units and not is_ablation:
                # ONE out-of-range rule, every verb, both engines (2026-08-28
                # audit, F7/F13). This site used to substitute 0.0 for a layer
                # the table did not reach and refuse as `degenerateData` — a
                # typed refusal, but one that named the wrong defect — while
                # the sweep and variant paths clamped silently.
                residual = residual_norm_at(
                    bundle.residual_norm_per_layer, layer,
                    artifact=slot.concept,
                    where=f"condition '{condition.name}'")
                alpha = vm.norm_unit_scale(slot.alpha, residual, vector_norm)
            injections.append(generate.CellInjection(
                layer=layer, vector=vector, alpha=alpha,
                mode=slot.effective_mode, concept=slot.concept))
    return injections


def _warn_on_mean_aligned_ablation(*, concept: str, vectors: list[list[float]],
                                   first_layer: int,
                                   neutral_mean: list[list[float]] | None,
                                   where: str) -> None:
    """Loud, non-fatal ablation preflight (parallel to the Swift
    ``ChatService`` ablation advisory; same threshold constant).

    With a mean available, names the worst-aligned layer when it crosses
    :data:`vm.ABLATION_MEAN_ALIGNMENT_WARN_THRESHOLD`; with no mean, says the
    check is impossible — unknown alignment is never reported as safe."""
    import warnings as _warnings
    if neutral_mean is None:
        _warnings.warn(
            f"{where}: ablating '{concept}' with no stored neutral mean — "
            f"mean-alignment preflight impossible (artifact/extraction "
            f"predates the neutral-mean stamp or no neutral corpus was "
            f"pinned). λ=1 ablation of a mean-aligned direction collapses "
            f"generation; re-extract with a neutral corpus to enable the "
            f"check and neutral-mean centering", UserWarning, stacklevel=3)
        return
    worst_layer, worst = -1, 0.0
    for offset, (vector, mean_row) in enumerate(zip(vectors, neutral_mean)):
        alignment = vm.mean_alignment(vector, mean_row)
        if alignment > worst:
            worst_layer, worst = first_layer + offset, alignment
    if worst > vm.ABLATION_MEAN_ALIGNMENT_WARN_THRESHOLD:
        _warnings.warn(
            f"{where}: ablation direction for '{concept}' is strongly aligned "
            f"with the neutral residual mean (|cos| {worst:.2f} at layer "
            f"{worst_layer}; warn threshold "
            f"{vm.ABLATION_MEAN_ALIGNMENT_WARN_THRESHOLD}). Full ablation of "
            f"mean-aligned directions collapses generation into single-token "
            f"repetition — center the direction against the neutral mean "
            f"(variant injections: \"centering\": \"neutralMean\") or expect "
            f"incoherent output", UserWarning, stacklevel=3)


# Canonical identifier for the matched-norm random-control recipe, stamped
# wherever a random control is recorded (both engines emit the same string):
# i.i.d. standard-normal components (an isotropic Gaussian direction), then a
# single rescale to the target L2 norm. Swift twin:
# `SteeringVectorMath.randomVector` (`Sources/SteeringKit/Extraction/
# SeededRandom.swift`). Byte-identical vectors across engines are NOT the
# contract (the RNGs differ per substrate); the distribution and this stamp
# are. Provenance rule for readers: an unstamped random control is legacy —
# on this engine it was already Gaussian; on Swift it was cube-uniform-then-
# rescale (not isotropic).
RANDOM_VECTOR_ALGORITHM = "gaussian-isotropic-v1"


def _matched_norm_random(seed_text: str, dimension: int, norm: float) -> list[float]:
    """Gaussian random direction rescaled to a target L2 norm
    (``RANDOM_VECTOR_ALGORITHM``). Seeded by string (CPython hashes str seeds
    with SHA-512 internally), so deterministic across processes and platforms
    — no torch RNG state involved."""
    rng = random.Random(seed_text)
    direction = [rng.gauss(0.0, 1.0) for _ in range(dimension)]
    scale = norm / vm.l2_norm(direction)
    return [value * scale for value in direction]


def check_option_lengths(choice, manifest: manifest_module.Manifest, prompt_id: str) -> None:
    """Study-path guard: joint logprobs favor shorter options, so unequal
    scored-option token counts silently bias `selected`. Refuse unless the
    manifest explicitly acknowledges the imbalance. Best practice is short
    canonical labels (A/B) with descriptions outside the scored tokens."""
    counts = {len(score.token_ids) for score in choice.options}
    if len(counts) > 1 and not manifest.acknowledge_unequal_option_lengths:
        detail = ", ".join(f"{s.option!r}={len(s.token_ids)}" for s in choice.options)
        raise RuntimeError(
            f"item '{prompt_id}': scored options have unequal token counts "
            f"({detail}) — joint logprobs favor shorter options. Use canonical "
            "labels of equal length, or set acknowledgeUnequalOptionLengths "
            "in the manifest to accept the bias knowingly")


def sae_latent_preflight(manifest: manifest_module.Manifest, log) -> list[dict]:
    """Validate declared SAE latent conditions, and refuse the paths that
    cannot execute them. Returns the raw entries (possibly empty).

    Called at run START, before the model loads: a malformed declaration, or a
    study kind whose loop has no place to put a latent arm, costs nothing to
    catch here and a queue wait plus a 27B load to catch later.

    The multi-agent refusal is the load-bearing one. That path's condition
    matrix is ``configured``/``baseline`` per seat, with no slot for a
    residual-stream edit declared at study level — so a panel study carrying
    ``saeLatentConditions`` would run to completion with the declared
    mechanism never armed, and nothing in the transcripts would say so. That
    is exactly the silent-inert failure the separate manifest key exists to
    prevent, arriving one layer lower, so it refuses.
    """
    from . import sae_latent as _sae_latent

    entries = manifest.sae_latent_conditions
    if not entries:
        return []
    # Validate first, so a malformed declaration reports as malformed rather
    # than as anything else.
    violations = _sae_latent.condition_violations(manifest.raw)
    if violations:
        raise RuntimeError(
            "manifest declares invalid SAE latent conditions: "
            + "; ".join(violations))
    names = ", ".join(str(e.get("name") or "?") for e in entries)
    if manifest.study_kind == "multiAgent":
        log(f"refusing run: {len(entries)} SAE latent condition(s) declared "
            f"({names}) on a multi-agent study")
        raise RuntimeError(
            f"experiment '{manifest.name}' is a multi-agent study and declares "
            f"{len(entries)} SAE latent condition(s) ({names}) — the panel loop "
            "runs the scenario's configured/baseline conditions per seat and "
            "has nowhere to arm a study-level residual-stream edit, so those "
            "arms would never execute while the run completed normally. Move "
            "the latent condition to a modelOutput study, or seat the "
            "intervention on an agent variant.")
    return list(entries)


def advise_sweep_ignores_sae_latent(manifest: manifest_module.Manifest, log) -> None:
    """Say out loud that a sweep does not cover SAE latent conditions.

    Deliberately an ADVISORY, not a refusal — and the distinction is the point.
    A sweep's matrix is derived from the study's CONCEPTS and its own
    layer×alpha grid; it never reads ``conditions``, so it drops nothing that
    was declared and its ``recommendations.json`` makes no claim about a latent
    arm. Refusing would block a legitimate concept sweep on a manifest that
    also declares latent conditions.

    What WOULD be wrong is silence — a researcher assuming the ladder they just
    swept covered the β of their latent arm. There is no dose ladder for a
    latent β today (dose calibration is future work: β is in the feature's own
    activation scale, so a grid over it is not comparable across features), and
    this says so at sweep start.
    """
    entries = manifest.sae_latent_conditions
    if not entries:
        return
    names = ", ".join(str(e.get("name") or "?") for e in entries)
    log(f"note: {len(entries)} SAE latent condition(s) ({names}) are NOT part "
        "of this sweep — a sweep selects a layer×alpha cell per CONCEPT, and a "
        "latent condition declares its own layer and its β in latent units, "
        "which no alpha ladder is comparable to. They execute in `run`; "
        "nothing here selects, tunes or qualifies them.")


def materialize_sae_latent_conditions(manifest: manifest_module.Manifest, log):
    """Load every declared latent condition's SAE tensors through the loader
    seam. Returns ``[(spec, edit, provenance)]``.

    This is the latent analogue of ``_extract_all``: the manifest pins the
    RECIPE (release, saeID, feature, mode, beta), never the bytes, and the run
    re-derives the intervention from the pinned source — here by reading the
    published dictionary and stamping the exact repository commit it read.
    A failure refuses the run rather than dropping the arm.
    """
    from . import sae_latent as _sae_latent

    specs = _sae_latent.parse(manifest.raw)
    resolved = []
    for spec in specs:
        edit, provenance = _sae_latent.materialize(spec)
        resolved.append((spec, edit, provenance))
        log(f"SAE latent condition '{spec.name}': {spec.release}/{spec.sae_id} "
            f"feature {spec.feature} at layer {provenance['layer']}, "
            f"mode {spec.mode}, beta {spec.beta} (latent units); "
            f"repository {provenance['repository']}@"
            f"{str(provenance['repositoryRevision'])[:12]}")
    return resolved


def study_arm_budget(manifest) -> int | None:
    """The reasoning budget a study's own arms (baseline, concept, and SAE
    latent arms) generate under: the declared budget when the study itself
    thinks, else none. A study whose effort is off may declare a budget for
    its agent arms that think (ruling 2026-11-08); it never reaches an arm
    that does not think. Swift twin: the condition loops' budget rule."""
    return manifest.reasoning_max_tokens if manifest.qwen_thinking_enabled else None


def effective_sae_latent_condition(spec, edit, provenance,
                                    manifest) -> EffectiveCondition:
    """A latent condition's resolved execution configuration.

    Executes under the manifest's own prompt/sampling configuration exactly
    like an ordinary condition — the ONE measurement pipeline applies here
    too. What differs is only the model configuration: no vector injections at
    all, and the latent edit carried in its own field.

    A latent arm carries no agent identity, so the system-prompt composition
    degrades to the study frame itself (:func:`effective_ordinary_condition`
    twin) — byte-identical to what it always rendered.
    """
    from . import sae_latent as _sae_latent

    return EffectiveCondition(
        name=spec.name,
        injections=[],
        latent_edits=[edit],
        intervention_state=_sae_latent.intervention_state(spec, provenance),
        prompt_mode=manifest.prompt_mode,
        system_prompt=system_prompt_mod.compose(None, manifest.system_prompt),
        qwen_thinking_enabled=manifest.qwen_thinking_enabled,
        temperature=manifest.temperature,
        reasoning_effort=manifest.reasoning_effort,
        reasoning_max_tokens=study_arm_budget(manifest),
        agent_system_prompt=None,
        study_system_prompt=manifest.system_prompt)


def intervention_state(condition) -> dict:
    """JSON-safe provenance for what was injected under this condition —
    stamped on every record so a reader never reconstructs it from the name."""
    # `mode` is stamped only on an ablating slot (absent means add, the
    # manifest's own spelling): a record whose slot says α=1.0 with no mode
    # is a steering record, and an ablation record must not read as one
    # (2026-09-05 — the stamp dropped the mode like `_condition_entry` did).
    state = {
        "slots": [({"concept": s.concept, "layer": s.layer, "alpha": s.alpha,
                    "mode": "ablate"} if s.is_ablation else
                   {"concept": s.concept, "layer": s.layer, "alpha": s.alpha})
                  for s in condition.slots],
        "bandWidth": condition.band_width,
        "alphaInNormUnits": condition.alpha_in_norm_units,
        "controlType": getattr(condition, "control_type", None),
    }
    if state["controlType"] == "randomMatchedNorm":
        # Which random-control recipe generated the injected direction.
        # Records without this key are legacy: Gaussian on this engine,
        # cube-uniform on Swift (see RANDOM_VECTOR_ALGORITHM).
        state["randomVectorAlgorithm"] = RANDOM_VECTOR_ALGORITHM
    return state


def reader_scorers(manifest: manifest_module.Manifest, root: str | None) -> list[tuple[str, object]]:
    """Load the manifest's pinned RepE reader artifacts for the
    ``repeReaderScore`` outcome instrument: ``[(concept, ReaderArtifact)]``.
    The FULL binding is enforced here as well as in verify() — substrate,
    model, revision, and concept (review 2026-08-02: a draft manifest only
    warns on verification, and a FORCED freeze skips gates by design but
    must never corrupt semantics; without the runtime recheck a forced
    freeze could score one reader while calling it another concept)."""
    from ..steering import repe_reader
    scorers: list[tuple[str, object]] = []
    for ref in manifest.reader_refs:
        path = ref.path if os.path.isabs(ref.path) else os.path.join(
            paths.project_root() if root is None else root, ref.path)
        reader = repe_reader.load_reader(path)
        # The SAME binding helper verify uses — the runtime can never
        # accept a reader verify would flag (review 2026-08-02; a reader
        # with no revision now refuses here too).
        problems = repe_reader.binding_problems(
            reader, ref_concept=ref.concept, model_id=manifest.model_id,
            model_revision=manifest.model_revision)
        if problems:
            raise RuntimeError(
                f"({ref.path}) " + "; ".join(problems))
        scorers.append((ref.concept, reader))
    return scorers


def marker_rubrics(manifest: manifest_module.Manifest,
                   root: str | None) -> dict[str, "scoring.MarkerRubric | None"]:
    """Each declared concept's ``markers.json`` rubric, or None for a concept
    that ships none — read once per condition, from the workspace's concept
    folders (the Mac engine reads the same folders)."""
    return {ref.name: scoring.MarkerRubric.from_directory(
                paths.concept_directory(ref.name, root))
            for ref in manifest.concepts}


def marker_density(rubrics: dict, text: str) -> dict[str, float]:
    """A sampled response's ``markerDensity`` record field: markers per word
    for every declared concept, measured as the response is generated (the
    Mac engine's field and rule, recorded by this engine since 2026-10-05).
    A concept with no ``markers.json`` reads 0, as on the Mac; a study that
    declares no concept records an empty object, which says the run measured
    and there was nothing to measure."""
    return {concept: (rubric.density(text) if rubric is not None else 0.0)
            for concept, rubric in rubrics.items()}


def _reader_scores(model, scorers: list[tuple[str, object]], text: str) -> dict[str, float]:
    """Per-record reader readout: each pinned reader scores the sampled output
    text through its own template + LAT position + training normalization.
    Runs unsteered (the recorder session carries no injectors): the instrument
    measures the *text*, not the steered residual stream that produced it."""
    from ..steering import repe_reader
    return {concept: repe_reader.score_text(model, reader, text)
            for concept, reader in scorers}


# Item metadata copied verbatim onto every record the item produces —
# sampled generations AND deterministic instrument readouts (Swift twin:
# the science-layer fields of GenerationRecord/ChoiceRecord). ``factors``
# (2026-07-20) is the factorial generator's cell metadata: factor name →
# level name, present only on items that declare it.
_PROMPT_META_KEYS = ("target", "anchorMonths", "severity", "arm", "caseID",
                     "factors")


# Declared instrument ids that dispatch the answer-token choice scoring path
# (one deterministic readout per condition × prompt). ``ordinalScale`` rides
# the same machinery — it only adds the ordinal aggregation fields to the
# record. Swift twin: ``ExperimentTasks.choiceInstruments``.
CHOICE_INSTRUMENTS = frozenset(
    {"answerTokenLogprob", "choiceProbability", "ordinalScale"})


@dataclass
class EffectiveCondition:
    """The resolved execution configuration of ONE study condition.

    Every condition of the run matrix — implicit baseline, steered/control
    concept conditions, and ModelVariant-backed variant conditions — reduces
    to this shape, and ONE shared per-item executor
    (:func:`execute_condition`) performs the same requested measurements for
    all of them. Condition-specific code (the resolvers below) configures the
    model; it never redefines how outcomes are measured. This closes the
    2026-07-13 measurement-asymmetry finding: variant conditions previously
    ran a separate, poorer pipeline (no prompt-metadata copy, no parsedChoice,
    no answer-token instrument, no intervention/seed-policy metadata), so
    summaries carried blank choice-rate fields for a no-intervention variant
    whose raw outputs were identical to baseline."""

    name: str
    injections: list[generate.CellInjection]
    intervention_state: dict
    prompt_mode: str
    #: The EFFECTIVE system prompt this arm generates under — the composition
    #: of ``agent_system_prompt`` and ``study_system_prompt``
    #: (:func:`system_prompt.compose`), never one of them alone. This is what
    #: reaches the renderer and what ``systemPromptHash`` stamps.
    system_prompt: str | None
    qwen_thinking_enabled: bool
    temperature: float
    #: The declared reasoning protocol this arm generates under
    #: (``reasoningEffort`` / ``reasoningMaxTokens``). ``qwen_thinking_enabled``
    #: above is its boolean shadow (effort != off), kept because every
    #: renderer and battery arming still asks the boolean question. A None
    #: budget means the single-budget decode every study ran before the
    #: budget existed — which is what a legacy thinking-on manifest still
    #: declares.
    reasoning_effort: str = prompt_render.REASONING_OFF
    reasoning_max_tokens: int | None = None
    #: The two LEVELS the effective prompt was composed from, kept beside it so
    #: every record can stamp which level contributed what
    #: (``systemPromptComposition``) and so the run-start comparability
    #: advisory can name the arms. ``agent_system_prompt`` is None for every
    #: arm that is not agent-backed — which is baseline, every steering
    #: condition, and every SAE latent condition.
    agent_system_prompt: str | None = None
    study_system_prompt: str | None = None
    # Extra provenance keys stamped on EVERY record of this condition
    # (variantArtifactPath/variantArtifactHash/agentPlaygroundTemperature
    # for variant conditions — the last is the artifact's stored Playground
    # temperature, provenance only; "temperature" remains the single source
    # of what governed generation).
    # Empty for ordinary conditions — their record bytes are unchanged.
    provenance: dict = field(default_factory=dict)
    # The loaded ModelVariant for variant conditions (the run loop applies /
    # removes its PEFT adapter around the condition); None otherwise.
    variant: object | None = None
    # TRUE SAE latent edits (steering.sae_latent.SAELatentEdit) for
    # saeLatentConditions arms. A SEPARATE field from `injections`, never
    # folded into it: a latent edit is state-dependent and dosed in latent
    # units, so one list holding both mechanisms would make every downstream
    # len(injections) and every provenance stamp misdescribe what ran. Empty
    # for every other condition type, so their record bytes are unchanged.
    latent_edits: list = field(default_factory=list)
    # The VERIFIED adapter identity of this condition, attached immediately
    # before its adapter is loaded. Carried on the object that actually runs
    # rather than looked up by display name: names are not guaranteed unique,
    # and a name-keyed cache would stamp one agent's rows with another's
    # identity (external review round 10).
    verified_identity: dict | None = None

    def reasoning_kwargs(self) -> dict:
        """The reasoning keywords this arm's generations hand to ``generate``
        beside the thinking boolean
        (:func:`agent_identity.generation_reasoning_kwargs`): the effort and
        the budget under a reasoning budget, the effort alone for an agent
        whose level the legacy boolean cannot say, and otherwise nothing.

        :func:`execute_condition` passes exactly this, and
        ``policy_spans.render_inputs`` reads its ``reasoning_effort``, so the
        prompt a span is resolved on before anything is generated is the
        prompt generation reads."""
        return agent_identity.generation_reasoning_kwargs(
            self.reasoning_effort, self.reasoning_max_tokens,
            agent_backed=self.variant is not None)


def effective_ordinary_condition(condition, bundles, manifest) -> EffectiveCondition:
    """Baseline and concept conditions execute under the manifest's own
    prompt/sampling configuration; injections and intervention provenance
    resolve from the condition's slots exactly as before (matched-norm random
    controls included).

    These arms carry no agent identity, so the composition
    (:func:`system_prompt.compose`) degrades to the study frame itself — the
    same object, byte for byte what these conditions have always rendered and
    stamped."""
    return EffectiveCondition(
        name=condition.name,
        injections=condition_injections(condition, bundles),
        intervention_state=intervention_state(condition),
        prompt_mode=manifest.prompt_mode,
        system_prompt=system_prompt_mod.compose(None, manifest.system_prompt),
        qwen_thinking_enabled=manifest.qwen_thinking_enabled,
        temperature=manifest.temperature,
        reasoning_effort=manifest.reasoning_effort,
        reasoning_max_tokens=study_arm_budget(manifest),
        agent_system_prompt=None,
        study_system_prompt=manifest.system_prompt)


def _variant_intervention_state(vc, variant) -> dict:
    """The variant twin of :func:`intervention_state`: the SAME cross-engine
    keys (slots/bandWidth/alphaInNormUnits/controlType) so readers parse one
    shape for every condition, plus the variant identity and its non-injection
    components — a reader never reconstructs what a variant condition applied
    from its artifact path."""
    return {
        "slots": [({"concept": inj.get("concept"), "layer": inj.get("layer"),
                    "alpha": inj.get("alpha"), "mode": "ablate"}
                   if str(inj.get("mode") or "add") == "ablate" else
                   {"concept": inj.get("concept"), "layer": inj.get("layer"),
                    "alpha": inj.get("alpha")})
                  for inj in variant.injections],
        "bandWidth": variant.band_width,
        "alphaInNormUnits": variant.alpha_in_norm_units,
        "controlType": None,
        "variant": vc.name,
        "adapters": [{"adapterDirectory": a.get("adapterDirectory"),
                      "adapterHash": a.get("adapterHash")}
                     for a in variant.adapters],
    }


def effective_variant_condition(vc, manifest, model, root, *,
                                 wants_choice: bool) -> EffectiveCondition:
    """Resolve a variant condition to its effective configuration: the stored
    artifact's injections + prompt settings, plus provenance stamped on every
    record. Raises on an invalid variant (the run loop turns that into the
    historical error record and continues).

    System-prompt COMPOSITION (maintainer ruling, 2026-08-24): an agent arm
    generates under its own persona AND the study's frame — persona first
    (:func:`system_prompt.compose`) — not under the persona with the frame
    silently dropped, which is what replacement semantics did and what made
    an agent arm incomparable to the baseline it is contrasted with. An agent
    with no persona (every agent artifact in the workspace today, and every
    newborn agent since `promote` stopped inheriting) composes to the frame
    alone, byte-identically to the historical behaviour."""
    from . import model_variant
    variant = (model_variant.ModelVariant.from_dict(vc.artifact) if vc.artifact
               else model_variant.ModelVariant.from_file(
                   paths.resolve_artifact(vc.artifact_path, root)))
    # The variant must run the study's model (else prompt-family detection and
    # the generation would silently use the wrong model).
    if variant.base_model_id and variant.base_model_id != manifest.model_id:
        raise ValueError(
            f"variant '{vc.name}' base model {variant.base_model_id} != study "
            f"model {manifest.model_id}")
    if variant.base_model_id and variant.base_model_id != model.model_id:
        raise ValueError(
            f"variant '{vc.name}' needs {variant.base_model_id} but {model.model_id} "
            f"is loaded")
    # How hard the agent thinks is the agent's (public issue #16): its own
    # declared level, else the legacy boolean's meaning. The one reading both
    # ordinary studies and panel seats use.
    effort = agent_identity.variant_reasoning_effort(variant)
    thinking = effort != prompt_render.REASONING_OFF
    if wants_choice and thinking:
        # Same rule the manifest enforces for its own arms: thinking-mode
        # answers are marginals over sampled reasoning paths, so the
        # answer-token instrument (conditional on NO reasoning prefix) is
        # invalid under a thinking-enabled variant.
        #
        # WP0 step 8: typed `thinkingModeConflict`. This per-variant refusal is
        # PYTHON-ONLY (audit §2.4's divergence 5) — the manifest-level rule
        # exists on both engines, this one does not, and the shared gate id
        # must not be read as implying it does.
        raise lifecycle_gates.refusing_value(
            lifecycle_gates.THINKING_MODE_CONFLICT,
            f"variant '{vc.name}' enables thinking mode but the study declares "
            "an answer-token instrument — disable thinking on the variant or "
            "drop the instrument",
            repair=(vocabulary.authoring(
                        vocabulary.set_instruments("<name>", "sampledText"))
                    + "; or re-promote the agent with thinking disabled"))
    # The mode this arm renders every prompt with: the agent's own. Read once,
    # so the effort stamp below reads the renderer the arm's prompts go
    # through and no other.
    prompt_mode = variant.prompt_mode
    return EffectiveCondition(
        name=vc.name,
        # The run's root, as every other artifact of this arm resolves:
        # without it the vectors were read from the process default, which
        # is another directory when a submission names a target root.
        injections=model_variant.variant_injections(variant, root=root, **({'allow_policies': True} if variant.intervention_policies else {})),
        intervention_state=_variant_intervention_state(vc, variant),
        prompt_mode=prompt_mode,
        system_prompt=system_prompt_mod.compose(
            variant.system_prompt, manifest.system_prompt),
        qwen_thinking_enabled=thinking,
        # The agent owns its effort (its declared level, else the legacy
        # boolean's meaning: off, or the template default). The reasoning
        # BUDGET is study-owned like the temperature below — the manifest's,
        # applied only when the arm actually reasons.
        reasoning_effort=effort,
        reasoning_max_tokens=(manifest.reasoning_max_tokens
                              if thinking else None),
        # Study-owned sampling (2026-07-21): the MANIFEST owns the measured-
        # run sampling policy for EVERY condition; an agent artifact's stored
        # temperature is a Playground convenience, never a measured-run
        # setting. The effective temperature therefore comes from the
        # manifest — matching _effective_ordinary_condition — so a
        # stochastic study gives its saved agents the same samplesPerItem
        # draws as baseline. (The historical bug: variants required and ran
        # artifact temperature 0, one greedy path against a 20-30-draw
        # baseline — an unbalanced design.) The artifact temperature
        # survives as provenance only: "agentPlaygroundTemperature" below,
        # stamped on every record of the condition; the record's
        # "temperature" field remains the single source of what governed
        # generation.
        temperature=manifest.temperature,
        agent_system_prompt=variant.system_prompt,
        study_system_prompt=manifest.system_prompt,
        # `agentReasoningEffort` (additive, 2026-11-08): the effort this
        # agent ran at, stamped on every record of the arm. Absent on records
        # from an engine that predates it and on every non-agent arm, whose
        # bytes are unchanged.
        # The stamp is the level that REACHES the model's input, read through
        # the record the renderer itself uses (the loaded tokenizer's
        # template) and by the rule of the renderer this arm's mode selects:
        # a level the template ignores renders as plain `on`, and so does
        # every level of an arm in raw completion, which bypasses the
        # template and can only switch thinking on or off. The record says
        # so rather than repeating the agent's declaration, which stays in
        # the agent file the two keys above name.
        provenance={"variantArtifactPath": vc.artifact_path,
                    "variantArtifactHash": vc.artifact_hash,
                    "agentPlaygroundTemperature": variant.temperature,
                    "agentReasoningEffort": agent_identity.rendered_effort(
                        effort, manifest.model_id,
                        prompt_render.capabilities_for(
                            manifest.model_id,
                            tokenizer=getattr(model, "tokenizer", None),
                            revision=manifest.model_revision),
                        prompt_mode=prompt_mode)},
        variant=variant)


def run_arm_system_prompts(manifest, conditions, latent_conditions,
                            root) -> list:
    """``(arm name, effective system prompt)`` for every arm of the run
    matrix, in the executor's own emission order (ordinary, then variants,
    then latent).

    Built from the same :func:`system_prompt.compose` rule the three
    ``_effective_*_condition`` resolvers apply, so the advisory can never
    describe an arming the run does not execute. It deliberately does NOT go
    through those resolvers: they also build injection cells (loading every
    vector from disk), and a run-start advisory must not pay for a third
    resolution of the whole matrix. Only the agent artifact's persona is
    read here — the one input the composition takes that this function does
    not already have.

    A variant whose artifact will not load is skipped rather than raised on:
    the condition loop owns that failure (it becomes the historical error
    record), and an advisory must never be the thing that sinks a run.
    """
    from . import model_variant
    frame = manifest.system_prompt
    ordinary = system_prompt_mod.compose(None, frame)
    arms = [(c.name, ordinary) for c in conditions]
    for vc in manifest.variant_conditions:
        try:
            variant = (model_variant.ModelVariant.from_dict(vc.artifact)
                       if vc.artifact
                       else model_variant.ModelVariant.from_file(
                           paths.resolve_artifact(vc.artifact_path, root)))
        except (OSError, KeyError, ValueError, RuntimeError):
            continue  # surfaces as the loop's per-condition error record
        arms.append((vc.name,
                     system_prompt_mod.compose(variant.system_prompt, frame)))
    arms.extend((spec.name, ordinary) for spec, _edit, _p in latent_conditions)
    return arms


def run_arm_render_settings(manifest, root) -> list[dict]:
    """The :func:`prompt_render.render` keywords each arm of the run matrix
    renders its task prompts with, distinct, in emission order: the study's
    own (baseline, concept, and SAE latent arms), then each agent arm's.

    Spelled as ``execute_condition`` hands them to ``generate``, by the rule
    it reads (:func:`agent_identity.generation_reasoning_kwargs`: the effort
    under a reasoning budget, or for an agent whose level the legacy boolean
    cannot say), so the prompt lengths the run's prompt-reading record states
    are the lengths generation reads.
    Like :func:`run_arm_system_prompts` it reads only each agent artifact's
    prompt settings, never its vectors; an agent that will not load is
    skipped, since the condition loop owns that failure."""
    from . import model_variant

    def render(prompt_mode, system_prompt, thinking, effort, budget, *,
               agent_backed) -> dict:
        return {"prompt_mode": prompt_mode, "system_prompt": system_prompt,
                "qwen_thinking_enabled": thinking,
                "reasoning_effort": agent_identity.generation_reasoning_kwargs(
                    effort, budget, agent_backed=agent_backed).get("reasoning_effort")}

    frame = manifest.system_prompt
    settings = [render(manifest.prompt_mode, system_prompt_mod.compose(None, frame),
                       manifest.qwen_thinking_enabled, manifest.reasoning_effort,
                       study_arm_budget(manifest), agent_backed=False)]
    for vc in manifest.variant_conditions:
        try:
            variant = (model_variant.ModelVariant.from_dict(vc.artifact)
                       if vc.artifact
                       else model_variant.ModelVariant.from_file(
                           paths.resolve_artifact(vc.artifact_path, root)))
        except (OSError, KeyError, ValueError, RuntimeError):
            continue  # surfaces as the loop's per-condition error record
        effort = agent_identity.variant_reasoning_effort(variant)
        thinking = effort != prompt_render.REASONING_OFF
        setting = render(
            variant.prompt_mode,
            system_prompt_mod.compose(variant.system_prompt, frame),
            thinking, effort,
            manifest.reasoning_max_tokens if thinking else None,
            agent_backed=True)
        if setting not in settings:
            settings.append(setting)
    return settings


def require_manifest_sampling_policy(manifest, model, root, *,
                                      wants_choice: bool) -> None:
    """Defense in depth for study-owned sampling (2026-07-21): every
    condition of the run matrix must execute under the MANIFEST's sampling
    policy. Ordinary conditions take the manifest temperature structurally
    (:func:`effective_ordinary_condition` copies it), so the check resolves
    the variant conditions — the resolver that historically diverged (agent
    artifact temperature, forced to 0) and produced an unbalanced design:
    one greedy path per agent against a samplesPerItem-draw baseline.

    Runs BEFORE the condition loop, so a divergent resolver refuses the run
    before any generation compute. A variant that fails to resolve at all is
    skipped here — the condition loop turns it into the historical error
    record and keeps measuring the other conditions."""
    for vc in manifest.variant_conditions:
        try:
            eff = effective_variant_condition(vc, manifest, model, root,
                                               wants_choice=wants_choice)
        except (OSError, KeyError, ValueError, RuntimeError):
            continue  # surfaces as the loop's per-condition error record
        if eff.temperature != manifest.temperature:
            raise RuntimeError(
                f"condition '{eff.name}' would generate at temperature "
                f"{eff.temperature}, but the study manifest declares "
                f"{manifest.temperature}. The study manifest owns the "
                "sampling policy for EVERY condition — baseline and saved "
                "agents alike — anything else is an unbalanced design; "
                "refusing before any generation runs")


@contextmanager
def _adapters_suspended(model, active: bool):
    """Readers measure TEXT through the base model: suspend an applied PEFT
    adapter for the duration of a reader readout so the instrument is the same
    model under every condition (reading through the condition's own adapter
    would fold the intervention into the instrument)."""
    if not active:
        yield
        return
    lm = model.model
    if hasattr(lm, "disable_adapters"):
        lm.disable_adapters()
    try:
        yield
    finally:
        if hasattr(lm, "enable_adapters"):
            lm.enable_adapters()


def effective_sample_count(manifest) -> int:
    """Generations per (condition, prompt) — the ONE resolver.

    Not ``samplesPerItem`` alone: under the fixed seed list the run loop emits
    one generation per declared SEED, so a temperature study with three seeds
    and no derived policy produces three. Sharding has always computed it this
    way; the J-lens budget briefly used ``max(1, samplesPerItem)`` and
    therefore priced such a study at a third of its real size (external review
    round 2). The rule itself is ``sampling.sample_count``, the same one the
    executor's seed choice below reads, so the count and the records cannot
    disagree again.
    """
    return sampling_module.sample_count(manifest)


def execute_condition(model, eff: EffectiveCondition, prompts, writer, *,
                       name, manifest, experiment_hash, wants_choice,
                       wants_sampled, reader_scorers, should_cancel, log,
                       numeric_parser=None, adapter_active: bool = False,
                       jlens_trace=None, root=None, span_resolutions=None,
                       device_memory=None, readout_reading=None) -> bool:
    """The shared per-item executor — ONE measurement pipeline for every
    condition: prompt-metadata copy, the declared deterministic instruments,
    sampled generation, categorical parsing, reader scores, and consistent
    record emission all happen here, from the condition's resolved effective
    configuration, with identical resume/checkpoint semantics through the
    run's ``GenerationWriter``. Returns True when a cancel was observed (the
    caller parks the run resumable).

    Record construction is byte-identical to the historical ordinary-condition
    loop for ordinary conditions (``eff`` mirrors the manifest and
    ``provenance`` is empty), which preserves the interrupted+resumed ==
    uninterrupted byte-equality contract.

    Scripted-transcript items run through this SAME executor for every
    condition type: the item's ``transcript`` is threaded into
    ``generate``/``score_options`` (which render it via
    ``prompt_render.render_transcript``), and their records carry
    ``scriptedTranscript: true`` plus the transcript itself — the transcript
    is the stimulus, and records are the rebuild-without-rerun archive.

    ``readout_reading`` (issue #8) is the prompt reading the answer-token
    readouts read their prompts by: the run's own
    (``prompt_reading.readout_reading``), so a prompt its generation reads
    in chunks is read out in the same chunks. None reads every readout's
    prompt in a single pass, as before."""
    # Condition-scoped transcript gate: variant conditions carry their OWN
    # prompt mode, so a rawCompletion variant over transcript items must
    # refuse at condition start — never as a mid-run template error.
    if eff.prompt_mode == prompt_render.RAW_COMPLETION and any(
            p.get("transcript") for p in prompts):
        raise RuntimeError(
            f"condition '{eff.name}': task prompts include scripted "
            "transcripts but the condition's promptMode is rawCompletion — "
            "transcript items render through the chat template by "
            "definition; use chatAssistant")
    from . import probe_measurements, probe_observation, policy_artifacts, policy_execution
    measurement_config = probe_measurements.validate(manifest.raw.get('probeMeasurements'))
    measurement_probes = probe_measurements.load(measurement_config, root)
    if measurement_config and measurement_config['probes'] and not wants_sampled:
        raise probe_measurements.ProbeError('Study probes observe generated responses. Select sampledText as an outcome instrument, or remove measurements from this direct-scoring-only study.')
    if eff.variant is not None and eff.variant.intervention_policies and (not wants_sampled or wants_choice):
        raise ValueError('Intervention policies currently execute on sampled responses. Use sampledText without direct choice scoring for this agent study; direct scoring does not yet execute policies.')
    # Span policies resolve on every prompt of this arm before any of it is generated. The run's
    # preflight has already resolved them all (policy_spans.run_preflight), so these are cache hits;
    # a direct caller gets the same refusal, at this condition's start.
    span_render = None
    if eff.variant is not None and policy_artifacts.span_policies(eff.variant.intervention_policies):
        from . import policy_spans
        if span_resolutions is None:
            span_resolutions = policy_spans.SpanResolutions(model.tokenizer, manifest.model_id)
        policy_spans.require_condition(span_resolutions, eff, prompts)
        span_render = policy_spans.render_inputs(eff)
    sampling = execution_reporting.sampling_metadata(model, eff.temperature)
    rubrics = marker_rubrics(manifest, root) if wants_sampled else {}
    # Stop-reason machinery, resolved ONCE per condition. `stop_ids` is what
    # lets a generation that emits EOS on its very last budgeted step be
    # recorded as the natural ending it is instead of as a cap; `tally` is
    # seeded from the records this job already holds, so a resumed run counts
    # a cell's earlier samples and not just the ones it generates now.
    stop_ids = truncation_gate.stop_token_ids(model)
    tally = truncation_gate.Tally(writer.records)
    length_stopped_ceiling = manifest.max_length_stopped_fraction
    # The declared reasoning protocol, threaded as kwargs ONLY when this arm
    # carries a reasoning budget (exactly as transcript_kwargs is): every
    # other arm's generate() call stays byte-for-byte unchanged, so the test
    # fakes built against it keep working. One more case reaches the
    # template: an agent that declares a level the legacy boolean cannot
    # express (`medium`, `on`) in a study with no reasoning budget thinks at
    # its own level rather than at the boolean's xhigh. Off and xhigh arms
    # keep their exact historical call. The rule is
    # `EffectiveCondition.reasoning_kwargs`, which the span preflight reads
    # too. The `</think>` id is the split the finish reason is read at,
    # resolved once per condition.
    reasoning_kwargs = eff.reasoning_kwargs()
    think_close_id = None
    # The same split for a model that writes its reasoning as a separate
    # message and has no ``</think>`` token (``reasoning_channel``); None for
    # every other model.
    reasoning_boundary = None
    if eff.reasoning_max_tokens:
        think_close_id = truncation_gate.think_close_token_id(
            getattr(model, "tokenizer", None))
        from . import reasoning_channel
        reasoning_boundary = reasoning_channel.boundary_factory(
            model, eff.prompt_mode)
    # Where this arm's answer starts (``answer_reading``): resolved once per
    # arm, None for an arm whose generations do not reason, whose records and
    # readings stay exactly what they were.
    from . import answer_reading
    answer_reader = answer_reading.live_reader(
        model, prompt_mode=eff.prompt_mode, thinking=eff.qwen_thinking_enabled)
    # Threaded as kwargs ONLY for a latent condition, exactly as
    # transcript_kwargs and readout_kwargs are: every other condition's
    # generate/score_options call signature stays byte-for-byte unchanged, so
    # the monkeypatched test fakes built against it keep working.
    latent_kwargs = ({"latent_edits": eff.latent_edits}
                     if eff.latent_edits else {})
    # The readout's prompt reading, threaded the same way: only a rule that
    # can chunk a prompt is passed (a single-pass rule reads exactly as no
    # rule does), so every other score_options call is byte-for-byte the
    # call it was.
    choice_reading_kwargs = ({"reading": readout_reading}
                             if prompt_reading.chunks_any_prompt(readout_reading)
                             else {})
    common = {
        "experiment": name, "experimentHash": experiment_hash,
        "modelID": manifest.model_id, "modelRevision": model.revision,
        "promptMode": eff.prompt_mode,
        "systemPromptHash": execution_reporting.sha256_text(eff.system_prompt),
        # …and WHICH LEVELS produced that effective hash (2026-08-24 ruling).
        # Additive provenance beside the effective hash, always present with
        # explicit nulls: the effective hash alone cannot tell a reader
        # whether an arm carried a persona, and after composition landed
        # "no persona" is a fact about the arm rather than the default.
        # Cross-engine spelling: Swift `SystemPromptCompositionStamp`.
        "systemPromptComposition": system_prompt_mod.composition(
            eff.agent_system_prompt, eff.study_system_prompt),
        **eff.provenance,
    }
    for prompt_index, prompt in enumerate(prompts):
        if cancellation.observe_cancel(should_cancel, log,
                           f"condition={eff.name} prompt={prompt_index}"):
            return True
        prompt_meta = {k: prompt[k] for k in _PROMPT_META_KEYS if k in prompt}
        transcript = prompt.get("transcript")
        # Threaded as kwargs only when the item carries a transcript, so the
        # plain-item call signature (and every monkeypatched test fake built
        # against it) is byte-for-byte unchanged.
        transcript_kwargs = {"transcript": transcript} if transcript else {}
        transcript_fields = (
            {"scriptedTranscript": True, "transcript": transcript}
            if transcript else {})

        # Answer-token logprob instrument: one deterministic, temperature-free
        # readout per (condition, prompt) — the primary categorical endpoint.
        # Runs regardless of the study's sampling temperature (it never
        # samples), under the condition's injections; a variant's PEFT adapter
        # is already applied to ``model`` by the run loop, so the stepped
        # KV-cache scoring sees the identical forward pass generation would.
        # A declared applicability scope is honored HERE, not merely validated
        # at run start: declining to measure out-of-scope rows is the whole
        # point of declaring one (response_format.scope_includes).
        in_scope = response_format.scope_includes(
            manifest.raw.get("outcomeInstrumentScope"),
            {"id": prompt.get("id"), "hasOptions": True,
             "format": prompt.get("responseFormat")})
        if wants_choice and prompt.get("options") and in_scope and not writer.skip(
                eff.name, prompt_index, prompt["id"], None,
                resume_mod.KIND_INSTRUMENT):
            from . import logprob
            choice = logprob.score_options(
                model, prompt["prompt"], list(prompt["options"]),
                model_id=manifest.model_id, injections=eff.injections,
                **latent_kwargs,
                prompt_mode=eff.prompt_mode,
                system_prompt=eff.system_prompt,
                qwen_thinking_enabled=eff.qwen_thinking_enabled,
                **transcript_kwargs, **choice_reading_kwargs)
            check_option_lengths(choice, manifest, prompt["id"])
            # Ordinal-scale fields (cross-engine contract keys
            # "ordinalPosition"/"ordinalDistribution"): the option
            # probabilities renormalized over the item's declared ladder (in
            # ladder order) and the 1-based position under the manifest's
            # declared aggregation. Keys absent when ordinalScale is not
            # declared (Swift ChoiceRecord twin).
            ordinal_fields = {}
            aggregation = task_inputs.resolve_ordinal_aggregation(manifest)
            if aggregation is not None:
                distribution = logprob.ordinal_distribution(
                    choice.ordered_probabilities)
                ordinal_fields = {
                    "ordinalDistribution": distribution,
                    "ordinalPosition": logprob.ordinal_position(
                        distribution, aggregation),
                }
            record = {
                **common,
                "condition": eff.name,
                "promptIndex": prompt_index,
                "promptID": prompt["id"], "prompt": prompt["prompt"],
                # DECLARED target only (open-issues #6): defaulting to
                # options[0] stamped every ordinalScale record with the scale
                # minimum as its "target", and analyze then emitted a
                # choiceLogOdds endpoint nobody declared (log-odds of rating
                # token "1" — pole movement confounded with distribution
                # sharpening). A None target is a fact about the item, and
                # analyze emits choiceLogOdds only for declared ones.
                "target": prompt.get("target"),
                "targetSource": "declared" if prompt.get("target") else None,
                "interventionState": eff.intervention_state,
                **prompt_meta,
                **transcript_fields,
                **choice.as_record_fields(),
                **ordinal_fields,
                # Instrument readouts are temperature-free by construction.
                **{**sampling, "temperature": 0.0, "doSample": False,
                   "topP": None, "topK": None},
            }
            writer.emit(record)
            memory_diagnostic.observe(writer, model, eff)

        if not wants_sampled:
            continue
        # One rule for the seed policy and the per-item count
        # (`sampling.derives_seeds`): a declared derivedSHA256 derives
        # per-record seeds at any samplesPerItem above temperature 0.
        seed_policy, samples = sampling_module.record_seeds(
            manifest, experiment_hash=experiment_hash, condition=eff.name,
            prompt_id=prompt["id"], temperature=eff.temperature)
        # Whether this item's rendered prompt opens the reasoning block — the
        # one fact about a tag family's boundary the sampled ids cannot say
        # (a reply with no tag at all is then all reasoning). Read once per
        # item, from the same render generation reads.
        opens_in_prompt = (answer_reader.opens_in_prompt(
            prompt["prompt"], transcript=transcript,
            system_prompt=eff.system_prompt,
            reasoning_effort=reasoning_kwargs.get("reasoning_effort"))
            if answer_reader is not None else None)
        for sample_index, seed in samples:
            if writer.skip(eff.name, prompt_index, prompt["id"],
                           sample_index, resume_mod.KIND_SAMPLED):
                continue
            # Seeded PER RECORD, so skipping completed records cannot
            # shift the sample stream of the ones still to generate —
            # and generation-LOCAL (fork_rng), so concurrent seeded
            # studies cannot corrupt each other's streams.
            # J-lens readout rides along READ-ONLY when declared: a recorder
            # per generation (never shared), armed after the injectors so it
            # observes the post-intervention residual, and the sampled ids
            # retained so the trace can be prediction-aligned to what was
            # actually emitted rather than to streamed text.
            recorder, token_ids = None, None
            # Threaded as kwargs ONLY when something needs them, exactly as
            # transcript_kwargs is: for every other study the plain call
            # signature stays byte-for-byte unchanged, so a monkeypatched test
            # fake built against it keeps working. Passing observers=None
            # still widens the call.
            #
            # Three independent reasons to capture the sampled ids: the J-lens
            # recorder needs them to align its observations (it always has),
            # `recordTokenIDs` retains them on the record so a completed
            # run stays exactly replayable (see Manifest.record_token_ids),
            # and an option-set item needs the honest token count to tell a
            # capped generation from a finished one — a truncated output must
            # parse as a choice FAILURE, never as its first-enumerated option
            # (see judicial.parse_choice).
            #
            # …and now a fourth, which is why the ids are captured for EVERY
            # generation rather than for the three special cases: `finishReason`
            # is stamped on every record, and it is knowable only from the ids.
            # The 2026-08-30 incident was a run whose records could not say
            # whether the model had finished or been cut off, so a structural
            # loss on one arm stayed invisible until a human read the text.
            # `token_ids_out` is the seam that already existed for the
            # question; this widens the generate() call for every study, so a
            # test double built against the narrow signature must accept the
            # keyword (leaving the list empty reads as "stop", the same
            # conservative default the truncation flag has always had).
            readout_kwargs = {}
            if jlens_trace is not None:
                recorder = jlens_trace.recorder_for(prompt)
                if recorder is not None:
                    token_ids = []
                    readout_kwargs = {"observers": [recorder],
                                      "token_ids_out": token_ids}
            if token_ids is None:
                token_ids = []
                readout_kwargs["token_ids_out"] = token_ids
            measurement = probe_observation.create(measurement_config, measurement_probes,
                condition=eff.name, agent=eff.name, rendering=eff.prompt_mode,
                run_directory=writer.run_directory, context={'promptID': prompt['id'], 'sampleIndex': sample_index, 'seed': str(seed), 'experimentHash': experiment_hash})
            if measurement is not None:
                readout_kwargs.setdefault('observers', []).append(measurement)
            policy = policy_execution.create(eff.variant, rendering=eff.prompt_mode,
                run_directory=writer.run_directory, context={'condition': eff.name, 'promptID': prompt['id'], 'sampleIndex': sample_index, 'seed': str(seed), 'experimentHash': experiment_hash},
                spans=None if span_render is None else policy_spans.ResponseSpans(span_resolutions, prompt['prompt'], span_render))
            if policy is not None: readout_kwargs.setdefault('observers', []).append(policy)
            # Peak device memory for this generation (CUDA only), into the
            # run's device-memory files beside the records, never in them.
            measured = (device_memory.measure(
                condition=eff.name, promptID=prompt["id"], promptIndex=prompt_index,
                sampleIndex=sample_index, seed=seed)
                if device_memory is not None else contextlib.nullcontext())
            with measured, sampling_module.seeded_generation(eff.temperature, seed):
                text = generate.generate(
                    model, prompt["prompt"], model_id=manifest.model_id,
                    max_tokens=manifest.max_tokens, temperature=eff.temperature,
                    injections=eff.injections, **latent_kwargs,
                    prompt_mode=eff.prompt_mode,
                    system_prompt=eff.system_prompt,
                    qwen_thinking_enabled=eff.qwen_thinking_enabled,
                    **readout_kwargs, **transcript_kwargs,
                    **reasoning_kwargs)
            finish = truncation_gate.finish_reason(
                token_ids, max_tokens=manifest.max_tokens,
                stop_ids=stop_ids,
                reasoning_max_tokens=eff.reasoning_max_tokens,
                think_close_id=think_close_id,
                reasoning_boundary=reasoning_boundary)
            # The answer, told apart from the reasoning ONCE, here, from the
            # sampled ids (``answer_reading``). Every reader below that scores
            # what the model answered reads it; the stored ``output`` stays
            # the whole text, and the text metrics keep reading that.
            reading = (answer_reader.read(text, token_ids=token_ids,
                                          finish_reason=finish,
                                          opens_in_prompt=opens_in_prompt)
                       if answer_reader is not None
                       else answer_reading.unstructured(text))
            record = {
                **common,
                "condition": eff.name, "seed": seed,
                "seedPolicy": seed_policy,
                "sampleIndex": sample_index,
                "promptIndex": prompt_index,
                "promptID": prompt["id"], "prompt": prompt["prompt"],
                "interventionState": eff.intervention_state,
                **prompt_meta,
                **transcript_fields,
                "output": text, "wordCount": scoring.word_count(text),
                "distinct2": scoring.distinct_bigram_ratio(text),
                # Additive (2026-10-05): a record without the key is from an
                # engine that predates it, and analyze says so.
                "markerDensity": marker_density(rubrics, text),
                # The third thing every record says about its text, and the
                # only one the text itself cannot express: WHY generation
                # ended. Stamped unconditionally, so a record without the key
                # means an engine that predates it — never a generation nobody
                # classified.
                truncation_gate.RECORD_KEY: finish,
                # Additive (2026-12-19), and only on a generation that
                # reasoned: the answer and whether one was written
                # (``answer_reading``). A study whose reasoning is off keeps
                # its record bytes.
                **reading.record_fields(),
                **sampling,
            }
            # The exact sampled sequence, for replay. Written only when the
            # study DECLARED it: a J-lens run captures ids for alignment
            # regardless, and persisting those as a side effect would make the
            # record shape depend on an unrelated block. Omitted rather than
            # written empty when nothing was captured — an empty list would
            # read as "this generation emitted nothing", a different claim
            # from "the ids were not retained".
            if manifest.record_token_ids and token_ids:
                record["outputTokenIDs"] = [int(t) for t in token_ids]
            # Numeric endpoint parse: a DECLARED registry parser wins (the
            # study's own unit grammar, workspace data); otherwise the
            # historical case-family rule (sentencing -> built-in months
            # parser) applies unchanged.
            # Read from the ANSWER: a reasoning block that tries out numbers
            # is not the reply's number, and a reply with no answer has none.
            answered = reading.text()
            if numeric_parser is not None:
                record["parsedMonths"] = (numeric_parser.parse(answered)
                                          if reading.has_answer else None)
            elif manifest.case_family == "sentencing":
                record["parsedMonths"] = (judicial.parse_months(answered)
                                          if reading.has_answer else None)
            if prompt.get("options"):
                # A generation that spent its whole token budget was cut off,
                # not finished. parse_choice turns that into None so a
                # declared unparseableEndpoint exclusion sees it. The reading
                # is now the record's own `finishReason` rather than a second
                # count comparison beside it — one notion of truncation, one
                # place, so the field and the parser can never disagree about
                # the same generation.
                hit_token_cap = (record[truncation_gate.RECORD_KEY]
                                 in truncation_gate.CUT_OFF_REASONS)
                # The choice is the ANSWER's: the parser never sees the
                # reasoning, and a reply without an answer is no choice,
                # whatever its finish reason (``answer_reading``).
                record["parsedChoice"] = (judicial.parse_choice(
                    answered, list(prompt["options"]), truncated=hit_token_cap)
                    if reading.has_answer else None)
            if reader_scorers:
                with _adapters_suspended(model, adapter_active):
                    record["readerScores"] = _reader_scores(
                        model, reader_scorers, text)
            if recorder is not None:
                # generations.jsonl gets a REFERENCE and small summaries; the
                # per-step observations live in jlens-readout.jsonl.
                record["jlensReadout"] = jlens_trace.record_generation(
                    recorder, eff, prompt, prompt_index, sample_index,
                    model=model, manifest=manifest,
                    generated_ids=token_ids or [])
            if measurement is not None:
                record['probeMeasurements'] = measurement.result(token_ids)
            if policy is not None: record['interventionDecisions'] = policy.result(token_ids)
            if policy is not None or measurement is not None:
                record['instrumentationRequirements'] = (['policy-v1', 'policy-evidence-v2'] if policy else []) + (['probe-readings-v1'] if measurement else [])
            writer.emit(record)
            tally.observe(record)
            memory_diagnostic.observe(writer, model, eff)

        # THE COMPLETENESS GATE, AT THE END OF THE CELL.
        #
        # Here and not two other places. Not mid-cell: a cell is not complete
        # until its last sample, and refusing on the first sample of eight
        # would decide a fraction from one draw. Not at the end of the run
        # either: by then the whole allocation is spent, and every later cell
        # was generated under a budget already known to be too small — the
        # cheapest honest moment to stop is the first moment the reading is
        # trustworthy, which is the sample that completes a cell.
        #
        # "Complete" means complete FOR THIS JOB: `tally` was seeded from the
        # records the writer already held, so a resumed run counts a cell's
        # earlier attempts too. Under a multi-GPU fan-out a shard's contiguous
        # key range can split a cell, and the shard then gates on the samples
        # it owns — a legitimate subsample, since samples within a cell differ
        # only by seed — while the merged run's report carries the whole cell's
        # fraction either way.
        if length_stopped_ceiling is not None:
            classified, length_stopped = tally.cell(eff.name, prompt["id"])
            problem = truncation_gate.cell_refusal(
                classified, length_stopped, threshold=length_stopped_ceiling,
                condition=eff.name, prompt_id=str(prompt["id"]),
                max_tokens=manifest.max_tokens,
                length_stopped_in_reasoning=tally.cell_in_reasoning(
                    eff.name, prompt["id"]),
                reasoning_max_tokens=eff.reasoning_max_tokens)
            if problem:
                raise lifecycle_gates.refusing(
                    lifecycle_gates.LENGTH_STOPPED, problem,
                    repair=truncation_gate.repair_action(
                        name, manifest.max_tokens,
                        reasoning_max_tokens=eff.reasoning_max_tokens))
    return False
