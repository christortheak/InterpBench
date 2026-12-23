"""The shared agent-path machine protocol, server side (WP0 step 8).

Swift twin: ``Sources/ExperimentKit/SteerLabCLIEnvelope.swift``. ONE envelope
for every agent-path verb on BOTH engines, not one per verb family — gate 5 is
defined as an agent with no prior context, so one document shape and one state
vocabulary is the whole product.

Every literal in this module is duplicated on purpose (the ``config.json``
closed-key idiom, ``docs/WP0-AGENT-SURFACE-AUDIT.md`` §3.1) and is twin-tested
in BOTH directions:

* ``Server/tests/test_cli_envelope.py`` pins the Swift constants' values and
  asserts this module equals them;
* ``Tests/ExperimentKitTests/CLIEnvelopeParityTests.swift`` pins these values
  and asserts the Swift constants equal them.

Neither engine can quietly follow the other: adding, removing, or renaming a
header key, a state, an exit code, a gate id, or an advisory code fails a test
on each side until both literals move in the same change.

What is deliberately NOT byte-identical across engines, and why:

* **Whitespace.** Swift's ``JSONEncoder`` writes ``"key" : value``; Python's
  ``json.dumps(indent=2, sort_keys=True)`` writes ``"key": value``. The
  contract is the KEY SET, the vocabularies, and the value semantics — an agent
  parses the document, it does not diff it. (``vectors compare``'s bare report
  is the one artifact where a cross-engine ``diff`` IS the point, and it keeps
  its own Python-shaped formatter on both engines.)
* **Verb sets.** Authoring belongs to an authoring CLIENT (§3.2):
  ``create``/``attach``/``freeze``/``duplicate`` and the pin/declare/set verbs
  exist on the Swift CLI, the cross-platform ``steerlab`` client and the HTTP
  API, not here — this process executes, and its workspace is a cache.
  ``study submit`` is the server's own idiom and
  has no Swift twin verb. Lockstep means the envelope and the gate ids are
  identical wherever the operation exists on both surfaces — not that the verb
  lists match.

The security rule is carried forward structurally: no field on this envelope,
and nothing a verb may put in ``result``, can hold a credential. Presence
booleans and provenance labels only.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .experiment.lifecycle_gates import (  # noqa: F401 - re-exported vocabulary
    LIFECYCLE_GATE_IDS,
    gate_of,
    repair_of,
)

#: The ENVELOPE's version, never the payload's. Swift twin:
#: ``SteerLabCLIEnvelope.schemaVersion``.
SCHEMA_VERSION = 1

#: This engine's stamp. The literal duplicates
#: ``steering.vector_store.SUBSTRATE`` (and Swift's
#: ``WorkspaceScoping.serverSubstrate``) on purpose — importing the vector
#: store here would drag torch into every ``--help``.
ENGINE = "python-hf-transformers"

#: The closed header: every one of these keys is present in every document, on
#: both engines. Swift twin: ``SteerLabCLIEnvelope.contractHeaderKeys``.
CONTRACT_HEADER_KEYS: tuple[str, ...] = (
    "changed", "engine", "message", "observedAt", "schemaVersion", "state",
    "verb",
)

#: Every key that MAY appear beyond the header, and nothing else may. Swift
#: twin: ``SteerLabCLIEnvelope.contractOptionalKeys``.
CONTRACT_OPTIONAL_KEYS: tuple[str, ...] = (
    "advisories", "error", "nextAction", "result", "workspace",
)

#: The state vocabulary and its process exit codes. **The JSON ``state`` is
#: authoritative; the exit code is a convenience for shell callers.** Swift
#: twin: ``SteerLabCLIState`` + ``SteerLabCLIState.exitCode``. Order is the
#: Swift enum's declaration order and is part of the contract.
STATE_EXIT_CODES: dict[str, int] = {
    "ready": 0,
    "planned": 0,
    "running": 0,
    "okWithAdvisories": 0,
    "needsHumanAuthentication": 10,
    "needsApproval": 11,
    "pending": 12,
    "degraded": 13,
    "blocked": 64,
    "refused": 65,
    "notFound": 66,
    "failed": 70,
}

#: The closed advisory vocabulary. Advisories NEVER change the exit code — a
#: caller that treated one as a failure would refuse to walk a legitimate
#: lifecycle, and a ``set -e`` wrapper would break on every forced-freeze
#: warning. Swift twin: ``CLIAdvisory``.
ADVISORY_CODES: tuple[str, ...] = (
    "freezeGateSkipped",
    "vacuousValidation",
    "probeAtChanceFloor",
    "judgePanelTooSmall",
    "emptyAnalysis",
    "allEffectSizesZero",
    "sweepRecommendationsOnly",
    "sweepSelectionDefaulted",
    "choiceItemsWithoutInstrument",
    "revisionAdoption",
    "revisionAdoptionWarning",
    "siteQualifyWarning",
    # Shared vocabulary: reusable-design derivation can expose lost casting
    # information or a changed semantic panel. Review the accompanying detail.
    "designDerivationWarning",
    # A measurement instrument was selected by a DEPRECATED implicit rule
    # rather than a declaration, and the verb went ahead with it. Today's one
    # instance: ``caseFamily: "sentencing"`` selecting the built-in duration
    # endpoint (``parsedMonths``) where ``numericParser`` + the workspace
    # parser registry are the declared mechanism. Named for the MECHANISM, not
    # the field: the vocabulary is closed and cross-engine, so a per-field code
    # would force a second one at the next deprecation, and the only thing an
    # agent's switch cares about is that the run was configured by inference.
    "deprecatedImplicitSelection",
    # A declared system prompt will NOT reach every item of the run, because a
    # more specific declaration replaces it for some of them. Today's one
    # instance: pinned task items whose scripted ``transcript`` opens with the
    # item's own ``system`` turn, which replaces the study frame for that item
    # (one rule on both engines). Named for the MECHANISM, not the transcript
    # case: the vocabulary is closed and cross-engine, and what an agent's
    # switch cares about is that something it wrote will not arm every arm.
    "systemPromptNotApplied",
    # A capability reading was taken under ONE operating regime where the
    # battery charter asks for two. Today's one instance: a standalone
    # `battery run` against a format-2 battery, which declares only short
    # greedy answers — so the report carries accuracy and no generation
    # health, and cannot express length inflation, variance collapse, or
    # incoherence. Named for the MECHANISM, not the format: what an agent's
    # switch cares about is that the floor it is about to cite is narrower
    # than the charter's floor.
    "singleRegimeCapabilityReading",
    # The model's chat-template CAPABILITY RECORD has something to say about
    # a declaration the verb accepted: an effort level ASSUMED from the model
    # id because no probed record exists, a frozen study whose declared level
    # the probed template ignores, a record standing in for another revision.
    # Named for the MECHANISM — the record spoke — not for any one finding:
    # the vocabulary is closed and cross-engine, and what an agent's switch
    # cares about is that the template, not the declaration, decides what
    # the model rendered.
    "modelCapabilities",
    # A capability control was NOT applied to one of the study's conditions,
    # and the study froze cleanly anyway because the control could not have
    # been applied. Today's one instance: a variant condition whose agent
    # carries an intervention policy, which the capability battery cannot run
    # — freeze exempts that condition from the batteryEvidence gate and stamps
    # ``capabilityBatteryNotApplied`` instead of marking the study forced.
    # Named for the MECHANISM (a control that did not apply), not for
    # policies: what an agent's switch cares about is that the frozen study
    # has an arm with no capability control behind it.
    "capabilityControlNotApplied",
    # The workspace's chosen compute cannot run something the study declares
    # (probe measurements, agents with intervention policies, SAE latent arms,
    # a J-lens readout). Said at verify and in the readiness checklist so the
    # researcher learns while designing, never as a refusal: verify and freeze
    # stay open, because a study may be authored here and run elsewhere. Which
    # choice can run what is the shipped catalog's ``whereItRuns``.
    "computeCannotRun",
    # An ordinary analysis used the choices a run stored, and the current
    # choice parser would read some of them differently (a run read by an
    # older parser keeps its mistakes). Never a refusal: the detail names
    # `results check-choices` and `analyze --reread-choices`.
    "storedChoicesReadDifferently",
    # Some validation texts are also extraction texts, so validation can read
    # better than it would on unseen text. Today's one instance: `concept
    # import-chat`, which holds out pairs by ROW, so a reply that repeats in
    # the source can land on both sides. Named for the MECHANISM, not the
    # importer; never a refusal, and the detail says how to hold out texts.
    "validationOverlapsExtraction",
    # An analysis read a source run that had not completed (paused at a
    # checkpoint, still running, marked failed). Never a refusal: the
    # analysis is legitimate material, and its source-snapshot.json records
    # the snapshot so no reader presents it as the finished run's. Named for
    # the MECHANISM. The Mac engine analyzes completed runs only, so today only
    # this engine emits it (``source_snapshot``; Swift twin ``SourceSnapshot``).
    "unfinishedSourceAnalyzed",
    # A declared seed setting the run will not read: under seedPolicy
    # derivedSHA256, at temperature 0 decoding is greedy and no seed is used,
    # and above it the fixed seed list is set aside for samplesPerItem derived
    # seeds; and a study that records answer-token readouts only reads each
    # item once, so its list of several seeds is not used. Said at `verify`
    # and at the sampling write (`set-sampling`, `set-protocol`), never a
    # refusal. Named for the
    # MECHANISM; the detail is ``sampling.unused_seed_settings`` (Swift twin
    # ``StudySampling.unusedSeedSettings``), byte for byte.
    "seedSettingNotUsed",
    # A newer SteerLab release than the Mac app's command line is known, from
    # the answer the last update check recorded in the app's own settings.
    # Never a refusal and never a network request. Only the Mac command line
    # emits it (``install version``, ``workspace guide``, ``setup inspect``;
    # Swift twin ``CommandLineUpdate``); this client carries it so the
    # vocabulary stays one list.
    "clientUpdateAvailable",
    # The study measures the baseline agent alone: a declared
    # agentComparison with no agent, injection, or SAE latent arm, whose run
    # executes the one arm ``baseline`` (``manifest.baseline_only_study``).
    # Legal, and said at verify, at freeze, and by its analysis, where it
    # takes the place of ``emptyAnalysis``: no effects is what this design
    # produces, not a sign that something went wrong. The detail is
    # ``manifest.BASELINE_ONLY_STUDY_ADVISORY`` (Swift twin
    # ``ExperimentStore.baselineOnlyStudyAdvisory``), byte for byte.
    "baselineOnlyStudy",
    # A study frozen under an older release verifies, so its existing runs
    # stay readable, but a rule added since refuses it when it is submitted
    # or run: today, temperature 0 with several seeds on a study that
    # generates sampled text (public issue #9). Said at `verify` so the reader
    # learns before submitting; the detail names the rule's sentence and the
    # repair (duplicate, then set one seed). Never a refusal at verify. The
    # detail is ``sampling.frozen_greedy_seed_list_advisory`` (Swift twin
    # ``StudySampling.frozenGreedySeedListAdvisory``), each client spelling
    # its own repair. Also said of a draft that declares no arm: it can freeze
    # (a preregistration may), and its run is refused
    # (``study_admission.nothing_to_run_advisory``, Swift twin
    # ``SweepDraftNotes.nothingToRunAdvisory``).
    "refusedWhenRun",
    # A panel seat declares its own temperature, and it is the study's
    # temperature, so the declaration changes nothing (public issue #15).
    # Said at `verify` for a panel study, never a refusal. Named for the
    # MECHANISM; the detail is ``multi_agent.seat_temperature_advisories``
    # (Swift twin ``MultiAgentRunner.seatTemperatureAdvisories``), byte for
    # byte.
    "seatTemperatureChangesNothing",
    # An attached agent's model revision could not be checked against the
    # revision the study pins: the agent records none (saved before agents
    # recorded one), or one side is a branch, a tag, or a shortened hash the
    # other begins with. Said at `verify`, never a refusal; two commits that
    # differ are refused instead. The detail is ``agent_identity.revision_note``
    # (Swift twin ``ModelVariantArtifact.revisionNote``), byte for byte.
    "agentRevisionNotChecked",
    # An agent a study runs (an attached arm, or the agent a panel seat is
    # cast with) uses raw completion and declares a thinking LEVEL. A raw
    # completion bypasses the chat template and can only switch thinking on
    # or off, so the level runs as plain on and the agent's records say on.
    # Said at `verify`, never a refusal. Named for what happens; the detail
    # is ``agent_identity.raw_completion_level_note`` (Swift twin
    # ``ModelVariantArtifact.rawCompletionLevelNote``), byte for byte.
    "agentLevelRunsAsOn",
    # A draft condition the study runs is a sweep's recommendation whose grid
    # was scored, in whole or in part, before the answer rules: freeze
    # refuses it (gate ``selectionEvidence``), and the detail names the three
    # ways forward. Said at `verify`, never a refusal there. The detail is
    # ``held_sweep_conditions.verify_advisory`` (Swift twin
    # ``HeldSweepConditions.verifyAdvisory``).
    "sweepRecommendationHeld",
    # A draft condition the study runs is a sweep's recommendation whose run
    # is not in this workspace's runs/ folder, and whose block says nothing of
    # how its grid was scored: the selection gate could not check it, and
    # does not refuse it. Said at `verify` and at freeze. The detail is
    # ``held_sweep_conditions.unchecked_advisory`` (Swift twin
    # ``HeldSweepConditions.uncheckedAdvisory``).
    "sweepScoringUnchecked",
    # An attach recorded a concept that this study's type will not use: a
    # declared agent comparison with no sweep of its own, or a multi-agent
    # study. The pin is written, and the concept is then left out of verify,
    # packaging, and every run. Said at attach, never a refusal. The detail is
    # ``experiment_store.concept_not_used_advisory`` (Swift twin
    # ``ExperimentStore.conceptNotUsedAdvisory``), byte for byte.
    "conceptNotUsedByStudyType",
)


def exit_code_for(state: str) -> int:
    """The exit code a state implies. Unknown states are a programming error,
    not a degradation: an agent that mis-reads a refusal as a success does more
    damage than one that stops."""
    try:
        return STATE_EXIT_CODES[state]
    except KeyError:  # pragma: no cover - guarded by the vocabulary test
        raise ValueError(f"unknown CLI state {state!r}") from None


def _iso8601(seconds: float) -> str:
    """ISO-8601 with a ``Z``, matching Swift's ``.iso8601`` date strategy, so
    no caller ever parses a float timestamp."""
    return datetime.fromtimestamp(
        seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


#: Injectable clock — the seam the golden fixtures pin (Swift twin: the
#: ``now:`` parameter on ``ExperimentCLIRunner``). Without it every fixture
#: would churn on ``observedAt``.
now = time.time


def advisory(code: str, detail: str) -> dict:
    """Build an advisory from the closed vocabulary, so a typo cannot mint a
    code no agent knows."""
    if code not in ADVISORY_CODES:
        raise ValueError(
            f"unknown advisory code {code!r} — the vocabulary is closed: "
            f"{', '.join(ADVISORY_CODES)}")
    return {"code": code, "detail": detail}


@dataclass
class Envelope:
    """The one versioned document an agent-path verb writes to stdout in
    ``--json`` mode.

    Rules carried verbatim from the Swift twin, because they are the reason it
    works: exactly one JSON document on stdout with every diagnostic on stderr;
    sorted keys and ISO-8601 dates so a golden is stable; commands are argv
    arrays, never shell strings; no property can hold a credential; ``--json``
    is honoured even when parsing itself fails.
    """

    verb: str
    state: str
    message: str
    changed: bool = False
    engine: str = ENGINE
    observed_at: float | None = None
    workspace: str | None = None
    advisories: list = field(default_factory=list)
    next_action: dict | None = None
    error: dict | None = None
    result: dict | None = None

    def __post_init__(self) -> None:
        if self.observed_at is None:
            self.observed_at = now()
        exit_code_for(self.state)   # vocabulary check at construction

    @property
    def exit_code(self) -> int:
        """Derived from ``state``, so the document and the process agree by
        construction — there is no second table."""
        return exit_code_for(self.state)

    def add_advisories(self, entries) -> None:
        """Append advisories, keeping the omitted-when-empty wire rule. Does
        NOT touch ``state``: promoting ``ready`` to ``okWithAdvisories`` is the
        caller's decision at the point it knows the verb succeeded."""
        for entry in entries or ():
            self.advisories.append(entry)

    def to_dict(self) -> dict:
        payload = {
            "schemaVersion": SCHEMA_VERSION,
            "verb": self.verb,
            "engine": self.engine,
            "state": self.state,
            "changed": bool(self.changed),
            "observedAt": _iso8601(self.observed_at),
            "message": self.message,
        }
        if self.workspace:
            payload["workspace"] = self.workspace
        if self.advisories:
            payload["advisories"] = list(self.advisories)
        if self.next_action:
            payload["nextAction"] = dict(self.next_action)
        if self.error:
            payload["error"] = dict(self.error)
        if self.result:
            payload["result"] = self.result
        return payload

    def json_text(self) -> str:
        """The one JSON document, newline-terminated."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


def next_action(verb: str, *, requires_human: bool = False,
                missing_permission_flags=(), detail: str | None = None) -> dict:
    """The exact next command's shape — field-for-field identical on the wire
    to Swift's ``SteerLabCLIEnvelope.NextAction``."""
    return {
        "verb": verb,
        "requiresHuman": bool(requires_human),
        "missingPermissionFlags": list(missing_permission_flags),
        "detail": detail,
    }


def workspace_path() -> str | None:
    """Which data root answered — so an agent can tell a wrong-workspace answer
    from a wrong answer. A path, never a credential."""
    try:
        from .experiment import paths
        return paths.project_root()
    except Exception:  # pragma: no cover - a root that cannot resolve
        return None


def success(verb: str, message: str, *, changed: bool = False, advisories=(),
            result: dict | None = None, next_action_: dict | None = None,
            state: str | None = None) -> Envelope:
    """A success, with the state chosen by whether anything was advised — so a
    caller cannot accidentally report ``ready`` while carrying advisories."""
    entries = list(advisories)
    envelope = Envelope(
        verb=verb,
        state=state or ("okWithAdvisories" if entries else "ready"),
        message=message, changed=changed, workspace=workspace_path(),
        result=result or None, next_action=next_action_)
    envelope.add_advisories(entries)
    return envelope


def refusal(verb: str, *, code: str, reason: str, repair_action: str,
            gate: str | None = None, gates=(), state: str = "refused",
            result: dict | None = None,
            next_action_: dict | None = None) -> Envelope:
    """A gate refusal against a healthy system: exit 65 by default, with the
    gate NAMED rather than described.

    ``gate`` is explicit and is not derived from ``gates[0]``: freeze evaluates
    its gates in a historical refusal order and stamps them in the closed
    vocabulary's order, which are different permutations, so a derived gate
    would name one the message does not describe. The invariant enforced here
    is the weaker, true one — ``gate`` is always a MEMBER of ``gates``.
    """
    all_gates = list(gates)
    if gate and gate not in all_gates:
        all_gates.insert(0, gate)
    error = {
        "code": code,
        "reason": reason,
        "repairAction": repair_action,
    }
    named = gate or (all_gates[0] if all_gates else None)
    if named:
        error["gate"] = named
    if all_gates:
        error["gates"] = all_gates
    return Envelope(
        verb=verb, state=state, message=reason, workspace=workspace_path(),
        error=error, result=result or None, next_action=next_action_)


def failure(verb: str, *, code: str, reason: str, repair_action: str,
            state: str = "failed", result: dict | None = None) -> Envelope:
    """An operational failure — something broke, no gate declined anything."""
    return Envelope(
        verb=verb, state=state, message=reason, workspace=workspace_path(),
        error={"code": code, "reason": reason, "repairAction": repair_action},
        result=result or None)


# --- what a verb returns beyond what it printed --------------------------------


@dataclass
class CLIResult:
    """What an agent-path verb produced, beyond what it printed — the material
    of the envelope's ``result``, ``message``, ``changed``, and advisories.

    **Hashes here are FULL.** The elided ``…`` display stays in the human line,
    where it is a courtesy; in a machine document it is a provenance hole.
    """

    message: str = ""
    changed: bool = False
    state: str = "ready"
    payload: dict = field(default_factory=dict)
    advisories: list = field(default_factory=list)
    next_action: dict | None = None
    #: Human-mode exit code, when it is not 0 (the verbs that report a
    #: non-blocking problem, e.g. ``attach-artifact``'s violations).
    exit_code: int = 0
    #: Set on a REFUSING result (``state`` not a success): the stable machine
    #: code, its gate id where the refusal is gate-shaped, and the runnable
    #: repair. A verb that refuses by returning rather than raising —
    #: ``data check``'s blockers, ``vectors compare``'s threshold — says so
    #: here.
    code: str = ""
    gate: str | None = None
    repair_action: str = ""


# --- strict flag parsing (audit §7 step 5's P0-4, server side) -----------------


JSON_FLAG = "--json"
OUT_FLAG = "--out"
#: Print the verb's declared surface and run NOTHING (WP0 step 11). Declared on
#: every verb from that step on: until then a strict parser answered ``--help``
#: with exit 64, which is the one refusal a caller cannot repair by reading it.
#: Swift twin: ``ExperimentCLIParser.helpFlag``.
HELP_FLAG = "--help"


@dataclass(frozen=True)
class VerbSpec:
    """One agent-path verb's declared argument surface.

    Written as DATA because step 11 generates ``--help`` and
    ``CLI-REFERENCE.md``'s flag rows from it, and a chain of ``if verb ==``
    cannot be enumerated.
    """

    family: str
    verb: str
    boolean_flags: frozenset = frozenset()
    value_flags: frozenset = frozenset()
    #: True when the verb historically spelled ``--json <path>`` — a file
    #: destination rather than a mode. Accepted for one release with a
    #: deprecation warning; ``--out <path>`` is the replacement.
    accepts_legacy_json_path: bool = False
    #: The positional arguments, spelled as ``--help`` and the reference
    #: document print them. CONTRACT TEXT (step 11) — neutral and imperative.
    positional: str = ""
    #: One line saying what running the verb does. CONTRACT TEXT: it is what
    #: ``--help`` renders and what the generated ``CLI-REFERENCE.md`` regions
    #: carry, so it states the effect, not the rationale.
    purpose: str = ""
    #: Flags the verb REFUSES without. Rendered unbracketed, because "optional"
    #: and "the verb will not run without it" are the difference between a
    #: usable synopsis and a misleading one. Swift twin:
    #: ``ExperimentCLIVerbSpec.requiredFlags``.
    required_flags: frozenset = frozenset()

    @property
    def label(self) -> str:
        return f"{self.family} {self.verb}"

    @property
    def declared_flags(self) -> list:
        """Every flag the verb accepts, sorted, ``--help`` included: a caller
        told "this verb accepts …" should be told the one flag that answers the
        question it just failed to answer for itself."""
        return sorted(set(self.boolean_flags) | set(self.value_flags)
                      | {HELP_FLAG, JSON_FLAG, OUT_FLAG})


#: The fifteen server agent-path verbs (audit §2.1's fourteen, plus ``site
#: qualify`` — WP6/gate 7). Everything else in these families passes through
#: untouched: no strict parsing, no envelope, byte-stable human output.
VERB_SPECS: tuple[VerbSpec, ...] = (
    VerbSpec("experiment", "list",
             purpose="List this root's experiments with their status."),
    VerbSpec("experiment", "verify", positional="<name>",
             purpose="Re-check every pinned input against the file bytes on "
                     "disk."),
    VerbSpec("experiment", "extract", positional="<name>",
             purpose="Derive the manifest's concept vectors on this engine.",
             value_flags=frozenset({"--dtype", "--device"})),
    # A DIAGNOSTIC, not a lifecycle stage: it captures one concept's rows
    # through the extraction seam and resamples them in process, writing a
    # document under `diagnostics/` that no manifest pins and no run holds. It
    # EXECUTES a model, which is why it lives on this engine rather than on an
    # authoring client. Swift parity is owed
    # (`SteeringVectorMath.directionStability`); until it lands the diagnostic
    # is server-only, and the document says which engine measured it.
    VerbSpec("experiment", "extract-stability", positional="<name> <concept>",
             purpose="Resample one concept's extraction rows and report how "
                     "far the per-layer direction moves — a stability "
                     "diagnostic, not validation.",
             value_flags=frozenset({"--dtype", "--device", "--fraction",
                                    "--order-shuffles", "--resamples",
                                    "--seed"})),
    VerbSpec("experiment", "validate", positional="<name>",
             purpose="Score each vector on its held-out probe and report "
                     "cross-concept similarity.",
             value_flags=frozenset({"--dtype", "--device"})),
    VerbSpec("experiment", "sweep", positional="<name>",
             purpose="Sweep layer × alpha on the dev split and record a "
                     "recommendation per concept.",
             value_flags=frozenset({"--dtype", "--device"})),
    VerbSpec("experiment", "run", positional="<name>",
             purpose="Generate the measured run for every declared condition.",
             # `--shard k/K` is the multi-GPU partition the Slurm fan-out
             # submits (`bundle execute --verb run --shard k/K`), declared here
             # so it is reachable BY HAND — a checkpointed shard partial can
             # only be resumed with its own k/K, and until 2026-08-19 this verb
             # refused the very flag the resume gate's repair sentence named
             # (open-issues §16).
             value_flags=frozenset({"--dtype", "--device", "--prompts",
                                    "--resume", "--shard"})),
    VerbSpec("experiment", "evaluate", positional="<name>",
             purpose="Judge a completed run with the pinned rubric and judges.",
             boolean_flags=frozenset({"--allow-unverified-epoch"}),
             # `--sample-per-condition n` + `--sample-seed s` code a seeded,
             # stratified SUBSAMPLE of the source run instead of all of it
             # (2026-08-29) — the preregistered design a power computation
             # produces. Both or neither: either half alone refuses at 64,
             # because a subsample nobody can redraw is not evidence and a
             # seed with no size stamps a coding it did not shape.
             value_flags=frozenset({"--source", "--resume-from",
                                    "--sample-per-condition",
                                    "--sample-seed"})),
    VerbSpec("experiment", "analyze", positional="<name>",
             purpose="Compute paired effect sizes from a completed run into a "
                     "fresh run directory.",
             # `--reread-choices` reads every stored choice again with the
             # current choice parser, in memory, for this analysis only, and
             # stamps choice-reread.json; the run is never changed.
             boolean_flags=frozenset({"--allow-unverified-epoch",
                                      "--reread-choices"}),
             # `--adjudicated-endpoint <file>` substitutes an external
             # extraction campaign's verified per-record endpoint values; it
             # REQUIRES `--source` (an adjudication is evidence about one
             # specific run), which the verb refuses without — not declared
             # in `required_flags`, because `--source` is optional on every
             # other analyze.
             value_flags=frozenset({"--source", "--adjudicated-endpoint"})),
    VerbSpec("experiment", "rescore-style", positional="<name>",
             purpose="Rescore recorded style through the pinned taxonomy into a new run; preserve the source.",
             boolean_flags=frozenset({"--allow-unverified-epoch"}), value_flags=frozenset({"--source"})),
    VerbSpec("experiment", "complete-judgment", positional="<name>",
             purpose="Complete a deferred evaluation through its packet, instruction, epoch and coverage gates.",
             value_flags=frozenset({"--awaiting-run", "--judgments"}), required_flags=frozenset({"--awaiting-run", "--judgments"})),
    VerbSpec("experiment", "complete-sweep-judgment", positional="<name>",
             purpose="Complete a deferred sweep through its original packet and epoch gates; may append a draft recommendation.",
             value_flags=frozenset({"--awaiting-run", "--judgments"}), required_flags=frozenset({"--awaiting-run", "--judgments"})),
    VerbSpec("experiment", "promote", positional="<name> <concept>",
             purpose="Mint a variant artifact from the sweep-selected cell, "
                     "with its birth certificate.",
             value_flags=frozenset({
                 "--agent-name", "--cell", "--reason", "--sweep-run",
                 "--expect-cell", "--expect-artifact", "--expect-artifact-hash",
                 "--expect-epoch", "--qualification"})),
    VerbSpec("experiment", "confirm", positional="<name>",
             purpose="Expand a perturbation policy around a promoted agent "
                     "into hashed conditions.",
             boolean_flags=frozenset({"--no-control"}),
             value_flags=frozenset({"--agent", "--deltas"}),
             required_flags=frozenset({"--agent"})),
    VerbSpec("data", "check", positional="<optvec|lora> [<path>]",
             purpose="Report which inputs a server data template still needs.",
             value_flags=frozenset({"--dir"})),
    VerbSpec("vectors", "compare",
             positional="<a.safetensors> <b.safetensors>",
             purpose="Compare two vector artifacts and refuse below the cosine "
                     "threshold.",
             value_flags=frozenset({"--threshold"}),
             accepts_legacy_json_path=True),
    # Pole mirroring: the OTHER end of a contrastive direction, as an artifact
    # rather than as a negative α. `--concept` is declared required here (so
    # `--help` and the reference document say so) but ENFORCED in the verb
    # body, because the refusal has to explain why the mirrored pole needs a
    # name of its own and a bare "missing required flag" would not. Swift twin:
    # `steerlab-cli vectors mirror-poles`.
    VerbSpec("vectors", "mirror-poles", positional="<runDir/name>",
             purpose="Mint the opposite pole of a contrastive direction as a "
                     "new artifact — every layer negated bit-exactly, under a "
                     "required new concept name, with a negatedFrom stamp.",
             value_flags=frozenset({"--concept", "--output-name"}),
             required_flags=frozenset({"--concept"})),
    VerbSpec("site", "qualify",
             purpose="Run the committed fixtures on this node and report "
                     "structural parity, check by check.",
             boolean_flags=frozenset({"--skip-model-fixtures"}),
             accepts_legacy_json_path=True),
    VerbSpec("jobs", "list", purpose="List this engine's durable jobs."),
    VerbSpec("jobs", "merge", positional="<job-id>",
             purpose="Merge a split run whose shards ran under different "
                     "environments, with the difference accepted and recorded; "
                     "without the flag, show what would be accepted.",
             boolean_flags=frozenset({"--accept-mixed-environment"}),
             value_flags=frozenset({"--review"})),
    VerbSpec("jobs", "recovery", positional="<job-id>",
             purpose="Review controller ownership and a snapshot token without changing jobs."),
    VerbSpec("jobs", "recover", positional="<job-id>",
             purpose="Recover one orphan after verifying its controller exited; records an audit.",
             boolean_flags=frozenset({"--confirm-owner-exited"}),
             value_flags=frozenset({"--review-token", "--reason"}),
             required_flags=frozenset({"--review-token", "--reason", "--confirm-owner-exited"})),
    # The chat-template capability record (2026-09-05). `--probe` renders
    # the pinned template through this engine's own tokenizer — weights-free
    # — and writes prompts/models/<owner>--<repo>@<revision>.json; without
    # it the verb shows the workspace record, or the id heuristic and says
    # so. Swift twin: `steerlab-cli model capabilities`.
    VerbSpec("model", "capabilities", positional="<modelID>",
             purpose="Show the model's chat-template capability record — or "
                     "with --probe, derive it from the pinned template "
                     "(system role, thinking switch, accepted reasoning-effort "
                     "levels) and write it into the workspace.",
             boolean_flags=frozenset({"--probe"}),
             value_flags=frozenset({"--revision"})),
    VerbSpec("study", "submit", positional="<experiment>",
             purpose="Submit one experiment verb to an executor as a durable "
                     "job.",
             # `--reread-choices` (with --verb analyze): the analysis reads
             # every stored choice again with the current choice parser.
             boolean_flags=frozenset({"--dry-run", "--force", "--no-evidence",
                                      "--reread-choices"}),
             value_flags=frozenset({
                 "--verb", "--executor", "--parallel", "--parallel-jobs",
                 "--gres", "--partition", "--mem", "--walltime", "--job-name",
                 "--target", "--dtype", "--device", "--prompts", "--source",
                 # The evaluate subsample, submitted rather than typed
                 # locally: the cluster is where a 7,200-record judged
                 # evaluate actually runs, so the flags have to reach it
                 # through the same channel `--source` does.
                 "--sample-per-condition", "--sample-seed",
                 # `--resume` and `--dependency` exist so the two reasons an
                 # operator writes a raw sbatch — continue a parked run, chain
                 # behind another job — go through the RENDERER, which is the
                 # only thing that requests node-local scratch and arms the
                 # cleanup trap (ledger 2026-08-23).
                 "--resume", "--dependency"})),
    # The standalone capability battery (2026-08-29). It EXECUTES models, so
    # it lives here and not on an authoring client — and it is the one verb
    # in this table with a repeatable value flag: `--agent` may be given once
    # per agent, the `panel compile --seat` shape. `parse` already keeps
    # every occurrence in the argument slice it hands the verb, so the only
    # thing repeatability needs is a reader that does not stop at the first
    # (``cli._repeated_flag``).
    VerbSpec("battery", "run", positional="<battery-file>",
             purpose="Run a capability battery against one or more agents "
                     "and write a pinned evidence run.",
             boolean_flags=frozenset({"--dry-run"}),
             value_flags=frozenset({"--agent", "--agents", "--model",
                                    "--revision", "--alpha-units", "--dtype",
                                    "--device"}),
             required_flags=frozenset({"--agent"})),
)

_SPECS_BY_LABEL = {spec.label: spec for spec in VERB_SPECS}

#: Verbs that do not exist on THIS engine, per family, mapped to the Mac
#: spelling that answers them (``cli._client_spelling`` appends the
#: cross-platform client's, for a caller with no ``steerlab-cli``).
#:
#: The policy is CLIENT-authority (audit §10.x, corrected by the maintainer
#: 2026-08-29): the authoring client's workspace is the source of truth, and
#: this engine is a runner and a cache, so none of these will ever be added
#: here. The boundary is the client versus the running hardware — never macOS
#: versus everything else. The constant's name, and ``MAC_AUTHORITY_CODE``
#: below, are HISTORICAL: they are stable identifiers agents switch on, kept
#: for compatibility rather than because they describe the rule.
#:
#: Declared HERE rather than in ``cli`` because :func:`parse` has to know them:
#: an unrecognised verb suppresses ``--json`` (the dispatch below has to print
#: its historical roster), and the one refusal an agent most needs as a
#: DOCUMENT is "that verb lives on the other engine". Gate-5 dry run #2 (P3).
MAC_AUTHORITY_VERBS: dict = {
    "experiment": {
        "create": "steerlab-cli experiment create <name> --model <id>",
        "attach": "steerlab-cli experiment attach <name> <concept>…",
        "detach": "steerlab-cli experiment detach <name> <concept>…",
        "duplicate": "steerlab-cli experiment duplicate <name> <new-name>",
        "freeze": "steerlab-cli experiment freeze <name> "
                  "[--run-substrate server]",
        # The model commit a draft resolves to. Both authoring clients have
        # the verb; this engine pins a revision only when a model load
        # resolves one into a study that names none.
        "pin-revision": "steerlab-cli experiment pin-revision <name> <commit>",
        "pin-prompts": "steerlab-cli experiment pin-prompts <name> "
                       "prompts/tasks/<file>.jsonl",
        # `--judge-pin` names the LOCAL-judge pins (``judges[].revision`` +
        # ``judges[].dtype``) this engine's own `judgeValidity` gate refuses
        # a cross-model local judge for. The redirect carries it because an
        # agent that reaches the gate HERE needs the Mac spelling that
        # repairs it — and until it existed there was none.
        "pin-rubric": "steerlab-cli experiment pin-rubric <name> "
                      "prompts/rubrics/<file>.md --judges <name>:<kind>[,…] "
                      "[--judge-pin <judge-name>=<revision>[:<dtype>]]",
        "declare-condition": "steerlab-cli experiment declare-condition "
                             "<name> <condition> --slots "
                             "<concept>:<layer>:<alpha> "
                             "--alpha-units norm|raw",
        "set-instruments": "steerlab-cli experiment set-instruments <name> "
                           "<instrument>[,…]",
        # The two sampling/exclusion writers are Mac VERBS; their FIELDS are
        # reachable on this engine as `set_protocol` keys (temperature,
        # maxTokens, promptMode, samplesPerItem, seedPolicy, exclusionRules)
        # — the redirect names the Mac spelling like its siblings, and the
        # client's `set-protocol` remains the local writer.
        "set-sampling": "steerlab-cli experiment set-sampling <name> "
                        "[--temperature <t>] [--max-tokens <n>] "
                        "[--prompt-mode <mode>] [--samples-per-item <n>] "
                        "[--seed-policy <policy>]",
        "set-exclusions": "steerlab-cli experiment set-exclusions <name> "
                          "<rule>[,…] [--endpoint <key>] [--min <x>] "
                          "[--max <x>]",
        # The study's SYSTEM PROMPT. `systemPrompt` IS a `set_protocol` key
        # here, so this could have been an exclusion like `set-sampling` —
        # but the field-discovered gap was not "no route exists", it was "no
        # agent could FIND the route": a replication whose donor carries a
        # judge-persona frame stalled because there was no verb by that name
        # on either surface, and running it without the persona would have
        # been a different study. So it is a verb on both, and this redirect
        # names both spellings like its siblings.
        "set-system-prompt": "steerlab-cli experiment set-system-prompt "
                             "<name> \"<text>\"",
        # The two measurement declarations that are NOT field assignments,
        # so the `set_protocol` shape cannot carry them and this engine
        # redirects rather than mirroring (PORTABILITY-CONTRACTS §7): each
        # DERIVES its pin from a workspace file at the moment of declaration
        # — the parser registry's SHA-256 for `set-parser`, the selected
        # item ids for `set-instrument-scope` — and both pins are
        # preregistration facts (which parser VERSION measured, which rows
        # were measured), the same reason `set-sweep-selection` stays
        # Mac-authority. Accepting either as a caller-supplied value would
        # let a study claim provenance nothing computed.
        "set-parser": "steerlab-cli experiment set-parser <name> <parser>",
        "set-instrument-scope": "steerlab-cli experiment "
                                "set-instrument-scope <name> "
                                "<responseFormat>[,…]",
        # The EVALUATION SAMPLING DESIGN, the third declaration of that shape
        # (review round 12, finding 4): the `rule` is DERIVED from the draw
        # module's canonical constant at the moment of declaration, so it is
        # no more a caller-supplied value than a registry hash is. The engine
        # still executes the design — `experiment evaluate` reads it off the
        # bundled manifest — it just never authors one.
        "set-evaluation-sampling": "steerlab-cli experiment "
                                   "set-evaluation-sampling <name> <n> "
                                   "<seed>",
        # The study's declared PRIMARY OUTCOME — which outcome leads every
        # results summary. Authoring like its siblings: the engine reads the
        # declaration off the manifest it is handed and never writes one.
        "set-primary-outcome": "steerlab-cli experiment set-primary-outcome "
                               "<name> <outcome>",
        # The J-lens RUN READOUT. This engine reads, prices, and enforces the
        # block at run start, and never writes one: the pins it carries are
        # derived when the study is authored, on the client.
        "set-jlens-readout": "steerlab-cli experiment set-jlens-readout "
                             "<name> <lens-id> --lens-sha256 <sha256> "
                             "--lens-model <model-id> --fitted-layers <l,…> "
                             "--layers <l,…> [--top-k <k>] "
                             "[--watchlist <token-id,…>]",
        # The study's PROMPT READING (issue #6). This engine honours the
        # declaration at run start and never writes one.
        "set-prompt-reading": "steerlab-cli experiment set-prompt-reading "
                              "<name> --single-pass | --chunk-tokens <n> "
                              "--above-tokens <m> | --clear",
        "set-sweep-selection": "steerlab-cli experiment set-sweep-selection "
                               "<name> --objective <metric>",
        "set-sweep-grid": "steerlab-cli experiment set-sweep-grid <name> "
                          "--layer-fractions <f1,f2,…> --alphas <a1,a2,…>",
        "set-style-taxonomy": "steerlab-cli experiment set-style-taxonomy "
                              "<name> prompts/taxonomies/<file>.json",
    },
    # `panel` is not an agent family here (its two read verbs are hand-parsed
    # and print no envelope), so this entry is read by ``cli._panel`` alone —
    # but it belongs in the ONE table regardless, because the fact it records
    # is the same fact: casting a panel writes a workspace input and pins it
    # into a manifest, which is authoring (open-issues §18).
    "panel": {
        "compile": "steerlab-cli panel compile <path-or-name> "
                   "--experiment <name> [--seat <seat>=<artifact-path>]…",
    },
}

#: The stable machine code for that redirect. NOT a gate id — the two closed
#: gate vocabularies describe a STUDY's state, and "this engine does not have
#: this verb" describes the ENGINE. It rides in ``error.code`` beside the other
#: non-gate codes (``notFound``, ``usage``, ``unknownFlag``), and
#: ``error.gate`` is absent, which is what tells an agent not to switch on it.
#:
#: THE NAME IS HISTORICAL. The rule it reports is client-authority, not
#: Mac-authority: this engine executes and does not author, wherever the
#: authoring happens. The spelling is kept because it is a stable machine code
#: that agents and the Swift CLI already switch on.
MAC_AUTHORITY_CODE = "macAuthorityVerb"

#: The families whose verbs may answer in the envelope. A family not listed
#: here never sees ``--json`` reinterpreted.
AGENT_FAMILIES: frozenset = frozenset(spec.family for spec in VERB_SPECS)


def spec_for(family: str, verb: str | None) -> VerbSpec | None:
    if verb is None:
        return None
    return _SPECS_BY_LABEL.get(f"{family} {verb}")


class UsageError(Exception):
    """A flag this verb does not accept. Exit 64 (``EX_USAGE``) in both output
    modes: the compatibility posture holds human exit codes still for
    REFUSALS, but a malformed invocation was never a refusal."""

    code = "unknownFlag"

    def __init__(self, flag: str, verb: str, declared_flags) -> None:
        super().__init__(f"{verb} does not accept {flag}")
        self.flag = flag
        self.verb = verb
        self.declared_flags = list(declared_flags)

    @property
    def reason(self) -> str:
        return f"{self.verb} does not accept {self.flag}"

    @property
    def repair_action(self) -> str:
        if not self.declared_flags:
            return f"{self.verb} takes no flags — remove {self.flag}"
        return f"{self.verb} accepts: {' '.join(self.declared_flags)}"


@dataclass
class Invocation:
    """One parsed agent-path invocation."""

    family: str
    verb: str | None
    args: list
    json: bool = False
    out_path: str | None = None
    deprecations: list = field(default_factory=list)
    #: False for a verb this module does not declare — it runs exactly as it
    #: always did.
    declared: bool = False
    #: ``--help``: print the declared surface and run nothing. Exit 0 — asking
    #: what a verb accepts is not an error.
    help: bool = False

    @property
    def label(self) -> str:
        return f"{self.family} {self.verb}" if self.verb else self.family


def parse(family: str, args: list) -> Invocation:
    """Parse one invocation's arguments (everything AFTER the family name).

    Raises :class:`UsageError` for an undeclared flag, and for a value flag
    with ``--json`` or ``--out`` standing where its value belongs. Nothing
    else: a missing positional or a bad flag VALUE stays the verb's own
    refusal, so its long-standing ``usage:`` prose is untouched.
    """
    verb = args[0] if args and not args[0].startswith("--") else None
    spec = spec_for(family, verb)

    # `--help` is answered BEFORE anything else is validated, including the
    # verb's own positional requirements: a caller asking what the arguments
    # are must not have to supply them first (WP0 step 11). It runs nothing, so
    # it can never be the flag that submits a job.
    if HELP_FLAG in args:
        return Invocation(family=family, verb=(verb if spec else None),
                          args=([spec.verb] if spec else []),
                          json=(JSON_FLAG in args), declared=spec is not None,
                          help=True)

    if spec is None:
        # Unknown or absent sub-verb: keep the arguments intact so the dispatch
        # prints the verb list it always printed, but still honour a bare
        # `--json` so a machine caller gets a document back on the one path it
        # cannot parse (audit §2.2). A MAC-AUTHORITY verb joins that exemption
        # (gate-5 dry run #2, P3): its refusal is the redirect that tells an
        # agent where the verb lives, and suppressing the document there left
        # the one answer it most needed reachable only as prose. Every other
        # unrecognised verb still suppresses `--json`, because the family's
        # non-envelope verbs print documents of their own.
        redirected = verb in MAC_AUTHORITY_VERBS.get(family, {})
        return Invocation(family=family, verb=verb, args=list(args),
                          json=(JSON_FLAG in args and family in AGENT_FAMILIES
                                and (verb is None or redirected)))

    kept = [spec.verb]
    json_mode = False
    out_path = None
    deprecations: list = []
    index = 1
    while index < len(args):
        token = args[index]
        if not token.startswith("--"):
            kept.append(token)
            index += 1
            continue
        nxt = args[index + 1] if index + 1 < len(args) else None

        if token == JSON_FLAG:
            if (spec.accepts_legacy_json_path and nxt is not None
                    and not nxt.startswith("--")):
                deprecations.append(
                    f"warning: `--json <path>` is deprecated on {spec.label} — "
                    f"use `--out {nxt}`; `--json` alone now means machine "
                    "output")
                kept.append(token)
                kept.append(nxt)
                index += 2
                continue
            json_mode = True
            index += 1
            continue

        if token == OUT_FLAG:
            if nxt is None or nxt.startswith("--"):
                raise UsageError(f"{OUT_FLAG} (needs a file path)", spec.label,
                                 spec.declared_flags)
            out_path = nxt
            index += 2
            continue

        if token in spec.boolean_flags:
            kept.append(token)
            index += 1
            continue

        if token in spec.value_flags:
            kept.append(token)
            # `--json` and `--out` are never a flag's value. Taken as one,
            # `--review --json` switched machine output off for the very
            # refusal a machine caller needed to read. It is refused here
            # and not handed on with the flag bare: most verbs take a
            # default for a flag that is absent, so `--shard --json` would
            # have run the whole study unsharded. Same wording as the Python
            # client's parser, which has always refused it.
            if nxt in (JSON_FLAG, OUT_FLAG):
                raise UsageError(f"{token} (needs a value)", spec.label,
                                 spec.declared_flags)
            # A value flag with nothing after it stays the verb's own problem
            # (it already answers with `usage:`), so the token is kept and the
            # loop ends naturally.
            if nxt is not None:
                kept.append(nxt)
                index += 2
            else:
                index += 1
            continue

        raise UsageError(token, spec.label, spec.declared_flags)

    return Invocation(family=family, verb=spec.verb, args=kept, json=json_mode,
                      out_path=out_path, deprecations=deprecations,
                      declared=True)


# --- emission ------------------------------------------------------------------


class _StdoutToStderr:
    """In ``--json`` mode stdout must carry the document and NOTHING else.

    The dispatch is not the only writer: ``tasks.py`` alone prints hundreds of
    progress lines on the model-loading verbs. Rather than route each through a
    sink, ``sys.stdout`` is pointed at ``sys.stderr`` for the duration and the
    real stream is kept for the envelope — the same two-mechanism approach the
    Swift binary uses (a sink for the dispatch, ``dup2`` for library code).
    """

    def __init__(self) -> None:
        self.document_stream = sys.stdout

    def __enter__(self):
        self.document_stream = sys.stdout
        sys.stdout = sys.stderr
        return self

    def __exit__(self, *exc) -> bool:
        sys.stdout = self.document_stream
        return False


def emit(envelope: Envelope, *, json_mode: bool, out_path: str | None,
         stream=None) -> int:
    """Serialize one envelope: the document in ``--json`` mode, plus the
    optional ``--out`` copy — which is written in BOTH modes, because "give me
    the document in a file" is a separate request from "put it on stdout".

    Returns the process exit code for the mode the caller is in.
    """
    document = envelope.json_text()
    if json_mode:
        (stream or sys.stdout).write(document)
    if out_path:
        try:
            with open(out_path, "w", encoding="utf-8") as handle:
                handle.write(document)
        except OSError as exc:
            sys.stderr.write(
                f"steerlab-server: could not write --out {out_path}: {exc}\n")
    return envelope.exit_code


def state_for_legacy_exit(code: int) -> str:
    """The envelope state for a verb this module has not converted yet.

    A pass-through verb still answers in the vocabulary rather than in an
    integer an agent would have to guess at: 0 succeeded, 64 was a malformed
    invocation, the server's historical 2 is a refusal, 85 is a checkpoint
    (``pending`` — repeating with ``--resume`` is correct), everything else is
    an operational failure.
    """
    if code == 0:
        return "ready"
    if code == 64:
        return "blocked"
    if code == 2:
        return "refused"
    if code == 85:
        return "pending"
    if code == 66:
        return "notFound"
    return "failed"


__all__ = [
    "ADVISORY_CODES", "AGENT_FAMILIES", "CONTRACT_HEADER_KEYS",
    "CONTRACT_OPTIONAL_KEYS", "CLIResult", "ENGINE", "Envelope", "HELP_FLAG",
    "Invocation",
    "JSON_FLAG", "LIFECYCLE_GATE_IDS", "OUT_FLAG", "SCHEMA_VERSION",
    "STATE_EXIT_CODES", "UsageError", "VERB_SPECS", "VerbSpec", "advisory",
    "emit", "exit_code_for", "failure", "gate_of", "next_action", "now",
    "parse", "refusal", "repair_of", "spec_for",
    "state_for_legacy_exit", "success", "workspace_path", "_StdoutToStderr",
]
