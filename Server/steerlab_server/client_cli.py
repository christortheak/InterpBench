"""``steerlab`` — the cross-platform CLIENT (Phase 1b of the portability
program).

A different entry point with a different responsibility from
``steerlab-server``, and deliberately not a rename of it:

* ``steerlab-server`` is the **engine's** command line. It executes — extract,
  validate, sweep, run, evaluate, analyze — and it REFUSES to author
  (``cli_envelope.MAC_AUTHORITY_VERBS``), because on a cluster node the
  workspace is a cache and the AUTHORING CLIENT's workspace is the source of
  truth. The boundary is client versus running hardware, not macOS versus
  everything else; the table's name is historical. Nothing here changes those
  refusals: they stay exactly as they are.
* ``steerlab`` is the **client's** command line. It authors the LOCAL
  workspace it is pointed at — create, attach, declare an arm, freeze — on any
  platform, with no model, no torch and no GPU. The AUTHORING verbs take no
  server URL and there is structurally no flag on them that could hold one
  (pinned by
  ``tests/test_client_cli.py::test_no_authoring_verb_accepts_a_server_locator``).

**Phase 2 added the ``runner`` family** — and did it as a separate family for
exactly that reason. Talking to a runner is now possible; talking to one
*while authoring* still is not. ``runner`` uploads a hash-pinned bundle,
submits it, watches the job, and brings the evidence home verified
(:mod:`steerlab_server.client.runner` is the adapter; the routes it speaks are
listed there). It authors nothing, and no authoring verb grew a locator flag
to reach it.

**Phase 3 added ``runner serve``** — localhost as a MANAGED runner. It starts
the engine's own service (``python -m steerlab_server.cli serve``, unchanged)
on loopback in token mode, under a RUNNER-OWNED root that is never the client's
workspace, and prints the URL and the token FILE's path. The ruling it
implements: the bundle protocol binds BATCH execution, so a local runner and a
cluster runner are reached the IDENTICAL way — upload → submit → evidence, with
no privileged localhost path into the client workspace. (The app's local
WORKBENCH, which serves a live workspace interactively, is the other service
role and is untouched by any of this.) It is the one long-running verb here, so
its document is a STARTUP envelope: one JSON value on stdout when the engine is
ready, then diagnostics on stderr until it stops.

**Phase 5 added ``run``** — the composite. One command takes a FROZEN study in
this workspace to a runner and brings its VERIFIED evidence back here:
package → capability check → upload → submit → wait → evidence → import →
provenance stamp, with ``--wait`` the default because waiting is the point.
It COMPOSES the verbs above and reimplements none of them, so every refusal a
caller can meet is one of theirs. Three rules it holds to, spelled out because
they are choices and not defaults: everything checkable happens BEFORE the
upload; a terminal job's evidence comes home whether it succeeded or FAILED
(with the failure loud in the document); and nothing here ever cancels a
remote job — ctrl-c and the ``--timeout`` deadline stop the WATCHING and print
the commands that re-attach. The provenance it writes is ADDITIVE and lands
inside the imported run directory: the frozen study, its manifest and every
hash in them are untouched.

**A draft may take the two steps that come before freeze.** ``run <draft>
--verb validate`` (and ``--verb extract``) hands a DRAFT to the runner, because
this client loads no model and the validation evidence freeze asks for can only
be produced on one. The evidence comes home through the same verified import,
and the document says whether freeze's ``validateEvidence`` gate is now
satisfied. The measured run and everything after it stay frozen-only
(:data:`DRAFT_STUDY_VERBS`).

**The token discipline, because it is the part that is easy to get wrong.**
A runner in token mode wants a bearer token. This client takes it from
``$STEERLAB_RUNNER_TOKEN`` or ``--token-file <path>`` and from nowhere else —
there is **no ``--token`` flag** and there will not be one: argv is readable by
every process on the machine (``ps``), lands in shell history, and is copied
into job records by well-meaning wrappers. It is never written into the
workspace, and it never appears in an envelope, a log line, or an error
message; the only thing any document says about it is the presence boolean
``tokenPresent``.

Phase 1a closed the gaps that made this possible (G1, G4, G6 —
``docs/PORTABILITY-CONTRACTS.md`` §5): a study authored **entirely** on this
engine now passes the Swift post-freeze check, a hand-built condition is
refused by name rather than by ``keyNotFound``, and neither engine defaults
``alphaInNormUnits``. So the client's job is to be a thin, honest surface over
the modules that already hold those guarantees — ``experiment_store``,
``authoring``, ``manifest``, ``bundles`` — not a second implementation of
them. Every call signature below is transcribed from the HTTP route that
already fronts it in ``api/routes.py``; every human line and every payload key
is transcribed from the Mac CLI verb it twins
(``Sources/ExperimentKit/ExperimentCLIRunner.swift``).

**The envelope is the server CLI's**, not a copy: :mod:`cli_envelope` is the
one implementation on this engine, so a client document and a server document
are the same document — one JSON value on stdout, diagnostics on stderr,
sorted keys, ISO-8601 ``observedAt``, a top-level ``workspace``, an
authoritative ``state``, and a typed ``error.code`` + ``error.repairAction``
on every refusal. The exit codes are the shared table's: 0 ok, 64 malformed,
65 refused, 66 not found, 70 failed.

**One difference from ``steerlab-server``, stated because it is deliberate:**
this surface has no compatibility posture to preserve. The server CLI holds
its human-mode exit codes byte-stable (a refusing ``experiment verify`` is 1 in
human mode and 65 under ``--json``) because ``set -e`` wrappers depend on them.
The client was born speaking the state vocabulary, so its exit code is derived
from ``state`` in BOTH modes and there is nothing to break.

**Light install.** Nothing heavy may be imported to reach ``--help`` or an
authoring verb: importing this module (and running ``--help``) must not pull
torch, transformers, fastapi, uvicorn, peft or sae_lens. That is a measured
fact about ``experiment_store``/``authoring``/``manifest``/``bundles`` and it
is guarded by an out-of-process assertion
(``tests/test_client_cli.py::test_importing_the_client_pulls_no_heavy_dependency``).
The guarantee runs to the END of the authoring lifecycle — ``verify``,
``freeze`` and ``bundle package`` included, and for studies that declare an SAE
latent condition too, since portability gap G7 was closed by giving that
condition type a torch-free schema module
(``steering.sae_latent_schema``); ``tests/test_client_cli.py::
test_the_whole_authoring_lifecycle_stays_light_including_verify`` pins it.
The rule the guards imply: if a needed module ever drags a heavy dependency
transitively, restructure the IMPORT here — lazily, inside the verb — or split
the module so the declared surface sits below the executable one. Never make
the client the exception.
"""

from __future__ import annotations

import json
import os
import sys

# Family adapters import the canonical CLI module for typed refusals. Running
# with -m must expose that same module, or its exception classes are duplicated
# and a valid refusal becomes an untyped operational failure.
if __name__ == "__main__":
    sys.modules["steerlab_server.client_cli"] = sys.modules[__name__]

from . import cli_envelope as envelope
from .client import study_assembly, design_commands, authoring_commands, model_commands, science_commands, bootstrap_commands, setup_commands
from .client import results_commands, housekeeping_commands
from .client import custom_code_commands
from .client import agent_creation
from .cli_envelope import (HELP_FLAG, JSON_FLAG, OUT_FLAG, CLIResult,
                           UsageError, VerbSpec)

#: The binary's name in every synopsis line and every repair sentence.
PROGRAM = "steerlab"

#: The role this entry point reports under ``--version``. The package is one
#: distribution with two console scripts; a caller that got the wrong one has
#: no other way to tell, and "authoring refused" vs "verb unknown" is a
#: confusing way to find out.
ROLE = "client"

#: The environment variable the client reads when ``--root`` is absent. It is
#: ``STEERLAB_WORKSPACE`` — the name the workspace contract already uses
#: (``AGENTS.md`` step 4) — and NOT the engine's ``STEERLAB_ROOT``: a machine
#: that runs both must be able to point the engine at a cluster cache and the
#: client at the workspace it authors, without one silently inheriting the
#: other's tree. Once resolved, the root IS exported as ``STEERLAB_ROOT``, for
#: the one call below it: ``experiment.paths`` reads that variable, and the
#: envelope's ``workspace`` field reads ``paths.project_root()``.
WORKSPACE_ENV = "STEERLAB_WORKSPACE"

#: The environment variable the ``runner`` family reads the bearer token from
#: when ``--token-file`` is absent. Deliberately NOT the engine's
#: ``STEERLAB_AUTH_TOKEN``: a machine that runs both must be able to serve a
#: local engine with one token and reach a remote runner with another, and an
#: adapter that silently borrowed the local server's secret would send it to a
#: host the operator never authorized. There is no ``--token`` flag — see the
#: module docstring.
RUNNER_TOKEN_ENV = "STEERLAB_RUNNER_TOKEN"


# --- the composite verb's vocabulary (Phase 5) ---------------------------------
#
# `run` composes what Phases 1b, 2 and 3 made boring. Everything below is a
# TRANSCRIPTION of a vocabulary the engine already owns, kept equal by test
# rather than by memory — the same discipline every other client surface here
# follows ("every call signature is transcribed from the HTTP route that
# already fronts it").

#: The study verbs ``POST /api/studies/submit-bundle`` accepts. Twin literal of
#: ``api/submissions.VALID_STUDY_VERBS``, sorted; kept equal by
#: ``test_run_orchestration.py::test_the_study_verb_vocabulary_twins_the_route``.
#: It is a LITERAL rather than an import because importing the route module
#: pulls FastAPI, and it is a literal rather than a read of the runner's
#: ``availableJobTypes`` because that list is the JOB-type roster and does not
#: contain ``verify`` — refusing the one model-free verb would be worse than
#: not checking at all.
RUN_STUDY_VERBS: tuple[str, ...] = ("analyze", "evaluate", "extract",
                                    "pipeline", "run", "sweep", "validate",
                                    "verify")

#: The executors a runner can be asked for. Twin of ``api/profile``'s
#: ``_VALID_EXECUTORS`` and of the submit route's own check.
RUN_EXECUTORS: tuple[str, ...] = ("local", "slurm")

#: The study verbs that load no model. A submission that names no executor
#: runs them where the runner itself runs (``local``): a scheduler allocation
#: would only make a pin check or an analysis wait in a GPU queue. Every other
#: verb sends no executor, so the runner's own applies (2026-10-20). Swift
#: twin: ``SubmitExecutorDefault.noModelVerbs``.
NO_MODEL_STUDY_VERBS: tuple[str, ...] = ("analyze", "verify")


def default_executor(executor: str | None, study_verb: str | None) -> str | None:
    """The executor a runner submission sends: the caller's, else ``local``
    for a verb that loads no model, else none (the runner decides)."""
    if executor is None and (study_verb or "").strip() in NO_MODEL_STUDY_VERBS:
        return "local"
    return executor

#: What ``run`` submits when ``--verb`` is absent. The same default both
#: submit paths already hold (``CLI-REFERENCE`` §7.1) — stated here so the
#: composite does not become a third opinion about it.
DEFAULT_STUDY_VERB = "run"

#: The study verbs ``run`` will hand to a runner while the study is still a
#: DRAFT: the two that come BEFORE freeze. This client loads no model, so the
#: validation evidence freeze asks for can only be produced on a runner — and
#: a rule that let nothing but a frozen study leave the workspace made
#: ``freeze --force`` the only route to a frozen study. ``validate`` produces
#: that evidence; ``extract`` derives the vectors alone, for a study that needs
#: them before it can finish declaring (a sweep grid's layers, a vector
#: artifact to attach).
#:
#: Everything else stays frozen-only, deliberately: the measured ``run`` and
#: every verb after it stamp their output with the study's freeze hash, and a
#: draft has none. ``sweep`` is not here either — a sweep's recommendations
#: become a condition through promotion, which this client does not have.
DRAFT_STUDY_VERBS: tuple[str, ...] = ("extract", "validate")

#: Job statuses that mean "this job has stopped moving". Twin literal of
#: ``api/jobs.TERMINAL`` (sorted), for the same FastAPI reason as above.
JOB_TERMINAL_STATUSES: tuple[str, ...] = (
    "cancelled", "cancelledResumable", "failed", "parked", "prepared",
    "succeeded")

#: The terminal statuses that mean the runner did what it was asked.
#: ``prepared`` is the dry run's terminal state — nothing executed, and
#: nothing was supposed to.
JOB_SUCCESS_STATUSES: tuple[str, ...] = ("prepared", "succeeded")

#: How long ``run --wait`` will watch a job before it gives up WATCHING. It
#: never cancels: the deadline bounds this client's patience, never the
#: runner's work. Generous on purpose — a sweep on a busy cluster queue is
#: measured in hours, and a client that timed out at ten minutes would teach
#: everyone to pass ``--no-wait`` and lose the composite entirely.
RUN_WAIT_DEADLINE = 24 * 60 * 60.0

#: The poll interval, and its gentle backoff. Every poll is one cheap
#: ``GET /api/jobs/{id}``; starting at a second keeps a ten-second job
#: responsive, and the cap keeps an eight-hour job from asking 28 800 times.
POLL_INTERVAL_START = 1.0
POLL_BACKOFF = 1.5
POLL_INTERVAL_CAP = 30.0

#: The ADDITIVE provenance record ``run`` writes into the run directory it
#: imported. House pattern: ``adjudication.STAMP_FILENAME`` and
#: ``import_bundle``'s own ``pipeline-portable.json`` — a small JSON document
#: that lands with the run, in the run's own directory, at import time.
PROVENANCE_FILENAME = "remote-execution.json"
PROVENANCE_SCHEMA = 1

#: The stages of the machine, in the order they run. ``result.stages`` carries
#: one row per name, ALWAYS all of them: a caller reading the table must be
#: able to see which stages never happened, not have to infer it from absence.
RUN_STAGES: tuple[str, ...] = ("load", "package", "capabilities", "upload",
                               "submit", "wait", "evidence", "import",
                               "provenance")

#: A stage's state. Not the envelope's vocabulary (these describe a STEP, not
#: an invocation) and deliberately a different, smaller set so nobody switches
#: on them as if they were.
STAGE_OK = "ok"
STAGE_SKIPPED = "skipped"
STAGE_REFUSED = "refused"
STAGE_FAILED = "failed"
STAGE_NOT_REACHED = "notReached"


# --- the declared verb surface -------------------------------------------------
#
# DATA, like the server's `cli_envelope.VERB_SPECS`, and for the same reasons:
# `--help` is generated from it, and the "no authoring verb takes a server
# locator" contract is checked by iterating it rather than by reading the
# dispatch and hoping. It is deliberately a SEPARATE table: the server's is a
# cross-engine twin literal (`CLIEnvelopeParityTests` pins its exact fifteen
# labels), and appending client verbs to it would assert the engine grew verbs
# it does not have.

#: The connection surface every ``runner`` verb shares. Declared once so all
#: six spell it identically — a family where one verb says ``--token-file``
#: and another says ``--tokenfile`` is a family nobody can use from memory.
_RUNNER_FLAGS: frozenset = frozenset({"--runner", "--token-file", "--timeout",
                                      "--ca-bundle"})

def _authoring_prompt_kinds():
    """The emitter's registry, for the verb table. Imported by FUNCTION and
    from `experiment.authoring_prompts`, which is stdlib plus `paths` — which
    is why a generation-prompt emitter can ship inside a 30 MB client at all,
    and why the light-install guard still reads honestly with it here."""
    from .experiment import authoring_prompts
    return authoring_prompts.KINDS


CLIENT_VERB_SPECS: tuple[VerbSpec, ...] = (
    *bootstrap_commands.VERB_SPECS,
    *setup_commands.VERB_SPECS,
    *science_commands.VERB_SPECS,
    *results_commands.VERB_SPECS,
    *study_assembly.VERB_SPECS,
    *design_commands.VERB_SPECS,
    *authoring_commands.VERB_SPECS,
    *custom_code_commands.VERB_SPECS,
    *housekeeping_commands.VERB_SPECS,
    *agent_creation.VERB_SPECS,
    *model_commands.specs(_RUNNER_FLAGS),
    VerbSpec("experiment", "create", positional="<name>",
             purpose="Create a draft study in this workspace.",
             value_flags=frozenset({"--model", "--revision", "--description"}),
             required_flags=frozenset({"--model"})),
    VerbSpec("experiment", "attach", positional="<name> <concept>…",
             purpose="Pin concepts into a draft study by stimulus hash, or "
                     "pin an existing vector artifact.",
             value_flags=frozenset({"--method", "--pool-from", "--corpus",
                                    "--reference", "--artifact",
                                    "--source-concept", "--eval-run",
                                    "--extraction-rendering",
                                    "--reading-position"})),
    # The inverse, and the reason it exists: a pinned concept could not be
    # removed or re-pointed HEADLESSLY, so a draft carried whatever it was
    # first attached with. Re-pointing one concept across many drafts is a
    # mechanical edit that had no command.
    VerbSpec("experiment", "detach", positional="<name> <concept>…",
             purpose="Remove pinned concepts from a draft study — refused "
                     "while a declaration still names one."),
    VerbSpec("experiment", "declare-condition",
             positional="<name> <condition>",
             purpose="Declare one measured arm of the study.",
             boolean_flags=frozenset({"--baseline"}),
             # `--alpha-units` is required of an arm with slots and optional
             # for `--baseline`, which carries no α; the verb enforces both.
             value_flags=frozenset({"--slots", "--alpha-units",
                                    "--band-width"})),
    VerbSpec("experiment", "remove-condition",
             positional="<name> <condition>",
             purpose="Remove one declared arm from a draft study."),
    # The sweep block's GRID half. `sweep.selection` (the RULE) is a protocol
    # field reached through `set-protocol`, exactly as on the Mac's
    # `set-sweep-selection`; the axes had no headless writer on either
    # surface, so the only way to obtain a grid was to duplicate a study that
    # had one — which brings the donor's concepts along with it.
    VerbSpec("experiment", "set-sweep-grid", positional="<name>",
             purpose="Declare the sweep's layer × alpha grid, its instrument "
                     "files, and its per-cell token budget.",
             value_flags=frozenset({"--layer-fractions", "--layers",
                                    "--alphas", "--dev-prompts", "--battery",
                                    "--max-tokens"})),
    VerbSpec("experiment", "set-protocol", positional="<name>",
             purpose="Set declared protocol fields on a draft study.",
             value_flags=frozenset({"--set"}),
             required_flags=frozenset({"--set"})),
    # The study's SYSTEM PROMPT — the deployment frame every arm is read
    # under. `systemPrompt` is (and stays) a `set-protocol` key, because it IS
    # a plain field assignment; this verb exists beside it for the two things
    # `--set` cannot do: it is DISCOVERABLE by name — the field-discovered gap
    # was an authoring agent that could not find a writer for a donor's judge
    # persona and correctly refused to improvise one — and its echo says what
    # the model will actually RECEIVE, which is family-dependent, where
    # `set-protocol` can only report that a key moved.
    VerbSpec("experiment", "set-system-prompt", positional="<name> <text>",
             purpose="Declare the study's system prompt — the deployment "
                     "frame every arm is read under. Inserted as a genuine "
                     "system turn where the model's chat template has a "
                     "system role; prepended to the first user turn where it "
                     "does not (e.g. Gemma-family); prepended to the prompt "
                     "text under rawCompletion. An agent arm reads under its "
                     "persona then this frame. \"\" clears the declaration."),
    # The two MEASUREMENT DECLARATIONS. Verbs rather than `set-protocol`
    # fields, and the reason is the same one that keeps their keys out of
    # `PROTOCOL_FIELDS`: neither is a field assignment. Each takes a NAME (a
    # parser, or a list of response formats) and DERIVES its pin from a
    # workspace file — the registry's SHA-256, the selected item ids — so
    # there is no `--registry-hash` and no `--item-ids-hash`, and there never
    # will be: a caller-supplied pin would let a study claim provenance
    # nothing computed.
    #
    # They are here because the separation that matters is between the
    # authoring CLIENT and the RUNNING hardware, not between macOS and
    # everything else (the maintainer's ruling, review round 11). An engine on
    # a compute node never authors; a client authoring its LOCAL workspace is
    # as legitimate on Linux or Windows as on a Mac, and `attach` has always
    # derived `stimulusSetHash` from workspace bytes portably.
    VerbSpec("experiment", "set-parser", positional="<name> <parser>",
             purpose="Declare the registry parser that reads this study's "
                     "numeric endpoint, pinning the registry's bytes."),
    VerbSpec("experiment", "set-instrument-scope",
             positional="<name> <responseFormat>[,…]",
             purpose="Declare which response formats the option-consuming "
                     "instruments apply to, pinning the rows they select."),
    # The J-lens RUN READOUT. A verb for the same reason as the two above: the
    # researcher declares the lens, layers, top-k width, watchlist, companion,
    # and budget ceilings, and every pin is DERIVED — the lens bytes and its
    # fitted layers from the workspace's imported lens record, the tokenizer
    # hash from the model cache, the configuration hash from the engine's own
    # payload. The Mac's twin takes those pins as flags (it never reads a
    # lens), so `--dry-run` reports them and the exact steerlab-cli spelling.
    VerbSpec("experiment", "set-jlens-readout",
             positional="<name> <lens-id>",
             purpose="Declare the study's J-lens run readout: top-k and "
                     "watched-token readings at the chosen layers, pinned to "
                     "the imported lens and priced against the readout "
                     "budget at the study's token cap. \"\" as the lens id "
                     "clears it.",
             value_flags=frozenset({"--layers", "--top-k", "--top-k-layers",
                                    "--watchlist", "--qualification",
                                    "--tokenizer-hash", "--max-armed-layers",
                                    "--max-observations", "--max-trace-bytes",
                                    "--max-full-vocab-projections"}),
             boolean_flags=frozenset({"--no-companion", "--keep-tokens",
                                      "--dry-run"})),
    # The study's PROMPT READING (issue #6): how its prompts go through the
    # model on the Python engine. A verb rather than a `set-protocol` field
    # for the reasons above: the flags choose between two shapes that take
    # different numbers, and the echo says in words what the engine will do.
    # Same verb, same flags, same result keys on the Mac.
    VerbSpec("experiment", "set-prompt-reading", positional="<name>",
             purpose="Declare how the Python engine reads this study's "
                     "prompts: --single-pass reads every prompt in one pass; "
                     "--chunk-tokens N --above-tokens M reads a prompt "
                     "longer than the larger of the two in chunks of N "
                     "tokens. The declaration is frozen with the study, and "
                     "every job a submission starts reads its prompts this "
                     "way. --clear removes it, and the engine's device "
                     "default applies again.",
             value_flags=frozenset({"--chunk-tokens", "--above-tokens"}),
             boolean_flags=frozenset({"--single-pass", "--clear",
                                      "--dry-run"})),
    # The EVALUATION SAMPLING DESIGN (review round 12, finding 4). A verb for
    # the same reason as the two above: not a field assignment. It takes the
    # design a power computation produced — a per-condition size and the seed
    # that draws it — and DERIVES the draw rule from
    # `evaluate_subsample.RULE`, so `rule` can no more be typed here than a
    # registry hash can. Declaring it is what makes "preregistered" a fact in
    # the artifact chain rather than a claim in a run stamp: every run writes
    # the manifest snapshot into its own experiment.json, and that snapshot is
    # the provenance.
    VerbSpec("experiment", "set-evaluation-sampling",
             positional="<name> <n> <seed>",
             purpose="Declare the evaluate subsample this study "
                     "preregistered — n records per condition and the seed "
                     "that draws them — so the design travels in the "
                     "manifest and lands in every run's snapshot. evaluate "
                     "then needs no flags, and a flag that disagrees with "
                     "the declaration refuses. \"\" clears the declaration."),
    # The study's PRIMARY OUTCOME: which outcome leads every results summary.
    # A verb rather than a `set-protocol` field because the value is checked
    # against what the study's own settings can produce, and the refusal
    # lists those outcomes. Same verb, same result keys, on the Mac.
    VerbSpec("experiment", "set-primary-outcome",
             positional="<name> <outcome>",
             purpose="Declare the outcome this study is about, so every "
                     "results summary leads with it and says it was declared "
                     "by the researcher. An outcome the study's settings "
                     "cannot produce is refused, with the list of the ones "
                     "they can. \"\" clears the declaration; summaries then "
                     "lead by the default order."),
    VerbSpec("experiment", "pin-revision", positional="<name> <revision>",
             purpose="Pin the model revision a draft study resolves to, in "
                     "place of any it already names. \"\" clears the pin."),
    VerbSpec("experiment", "set-style-taxonomy", positional="<name> <path>",
             purpose="Pin a reasoning-style taxonomy into a draft study."),
    VerbSpec("experiment", "pin-sae-candidates", positional="<name> <path>",
             purpose="Pin an SAE candidate roster into a draft study."),
    VerbSpec("experiment", "duplicate", positional="<name> <new-name>",
             purpose="Copy a study into a fresh draft."),
    VerbSpec("experiment", "verify", positional="<name>",
             purpose="Re-check every pinned input against the file bytes on "
                     "disk."),
    VerbSpec("experiment", "freeze", positional="<name>",
             purpose="Gate the draft and stamp it frozen.",
             boolean_flags=frozenset({"--force"})),
    VerbSpec("experiment", "list",
             purpose="List this workspace's experiments with their status."),
    # The generation-prompt emitter. A family of its own rather than an
    # `experiment` verb because it takes NO experiment: it answers "this study
    # is missing X; what do I ask an LLM for", which is a question about a
    # KIND of data, not about a manifest. It writes nothing into the workspace
    # — the emitter is never the acceptor.
    VerbSpec("authoring", "prompt", positional="<kind>",
             purpose="Emit the generation prompt for one kind of missing "
                     "study data, with its audit battery as numbers.",
             value_flags=frozenset(
                 {p.flag for k in _authoring_prompt_kinds()
                  for p in k.parameters} | {"--out-file"})),
    VerbSpec("concept", "import", positional="<name>",
             purpose="Read stimuli out of a file and save them into a "
                     "concept's datasets.",
             value_flags=frozenset({"--file", "--side"}),
             required_flags=frozenset({"--file"})),
    # The same verb, flags, refusals, and output bytes as `steerlab-cli
    # concept import-chat` (both call a twin of `chat_concept_import`; the
    # cross-engine fixture chat-concept-import.json holds them equal).
    VerbSpec("concept", "import-chat", positional="<name>",
             purpose="Create a concept from two row-aligned chat-format "
                     "JSONL files, keeping each pair's assistant replies as "
                     "its positive and negative stimuli; optionally hold out "
                     "pairs as its validation set.",
             value_flags=frozenset({"--positive", "--negative",
                                    "--validation-pairs", "--seed"}),
             required_flags=frozenset({"--positive", "--negative"})),
    VerbSpec("bundle", "package", positional="<experiment>",
             purpose="Package a study and its whole pin surface into a run "
                     "bundle.",
             value_flags=frozenset({"--out"})),
    VerbSpec("bundle", "inspect", positional="<bundle.tar.gz>",
             purpose="Read a bundle's metadata and recompute its outer "
                     "digest."),
    VerbSpec("bundle", "import", positional="<bundle.tar.gz>",
             purpose="Verify a bundle and extract it into this workspace.",
             boolean_flags=frozenset({"--overwrite"}),
             value_flags=frozenset({"--target-root", "--sha256"})),
    # The model's CHAT-TEMPLATE CAPABILITY RECORD (2026-09-05): what the
    # pinned template does with a system turn, whether it has a thinking
    # switch, which reasoning-effort levels it reads — probed by an engine
    # and kept under prompts/models/. This client has no tokenizer, so it
    # SHOWS the record (or the id heuristic, which says so) and lets a human
    # OVERRIDE one detected field with a reason; probing is the engines'
    # (`steerlab-server model capabilities --probe`, `steerlab-cli model
    # capabilities --probe`). An override is authoring — it changes what
    # every gate and render reads — which is why the family is in
    # AUTHORING_FAMILIES.
    VerbSpec("model", "capabilities", positional="<modelID>",
             purpose="Show the model's chat-template capability record "
                     "(system role, thinking switch, accepted reasoning-effort "
                     "levels), detected values beside any overrides.",
             value_flags=frozenset({"--revision"})),
    VerbSpec("model", "set-capability",
             positional="<modelID> <field> <value>",
             purpose="Override one detected capability on the record "
                     "(systemRole, thinkingSwitch, thinkOpenInPrompt) with a "
                     "reason that is displayed beside the detected value and "
                     "stamped into runs; \"\" clears the override.",
             value_flags=frozenset({"--revision", "--reason"})),

    # --- runner (Phase 2) ---------------------------------------------------
    #
    # Every verb here takes `--runner <url>`; none of them authors anything.
    # `_RUNNER_FLAGS` is the connection surface, identical on all six so a
    # caller learns it once: WHERE (`--runner`), WHO (`--token-file`, or
    # $STEERLAB_RUNNER_TOKEN), HOW LONG (`--timeout`), and WHAT TRUST
    # (`--ca-bundle`). There is deliberately no flag that DISABLES TLS
    # verification: the adapter supports it for a library caller who must,
    # but turning off certificate checking should take more than one word on
    # a command line.
    VerbSpec("runner", "science-call", positional="<operation>", purpose="Call a catalogued scientific HTTP action on its existing owner; unsupported surfaces return a typed routing repair.", value_flags=_RUNNER_FLAGS | {"--action", "--request"}, required_flags=frozenset({"--runner", "--action", "--request"})),
    VerbSpec("runner", "science-stage", positional="<server-archive-path>", purpose="Verify an uploaded or externally transferred input archive and stage an isolated execution copy.", value_flags=_RUNNER_FLAGS | {"--sha256"}, required_flags=frozenset({"--runner", "--sha256"})),
    VerbSpec("runner", "lens-push", positional="<lensID>", purpose=science_commands.LENS_PUSH_PURPOSE, value_flags=_RUNNER_FLAGS | {"--adopt"}, required_flags=frozenset({"--runner"})),
    VerbSpec("runner", "lens-status", positional="<lensID>", purpose=science_commands.LENS_STATUS_PURPOSE, value_flags=_RUNNER_FLAGS, required_flags=frozenset({"--runner"})),
    VerbSpec("runner", "science-export", positional="<job-id>", purpose="Package completed diagnostic output and return its hash for permitted transfer.", value_flags=_RUNNER_FLAGS, required_flags=frozenset({"--runner"})),
    VerbSpec("runner", "science-fetch", positional="<job-id>", purpose="Download, verify and import diagnostic evidence into the local workspace, retaining a custody receipt.", value_flags=_RUNNER_FLAGS, required_flags=frozenset({"--runner"})),
    VerbSpec("runner", "cleanup-plan", positional="<job-id>", purpose="Reverify local diagnostic custody and review policy-bounded remote output removal.", value_flags=_RUNNER_FLAGS | {"--receipt-sha256"}, required_flags=frozenset({"--runner", "--receipt-sha256"})),
    VerbSpec("runner", "cleanup-apply", positional="<job-id>", purpose="Reverify custody and apply the exact reviewed cleanup with explicit removal confirmation.", value_flags=_RUNNER_FLAGS | {"--receipt-sha256", "--plan-sha256"}, boolean_flags=frozenset({"--confirm-removal"}), required_flags=frozenset({"--runner", "--receipt-sha256", "--plan-sha256", "--confirm-removal"})),
    VerbSpec("runner", "science-plan", positional="<request.json>", purpose="Review staged standalone battery or stability inputs and runner resources.", value_flags=_RUNNER_FLAGS | {"--gpu-type", "--walltime"}, required_flags=frozenset({"--runner"})),
    VerbSpec("runner", "science-submit", positional="<request.json>", purpose="Submit the exact reviewed standalone diagnostic; use runner jobs and logs to reconnect.", value_flags=_RUNNER_FLAGS | {"--plan-sha256", "--gpu-type", "--walltime"}, required_flags=frozenset({"--runner", "--plan-sha256"})),
    VerbSpec("runner", "resubmit", positional="<job-id>", purpose="Resume an eligible checkpointed or cancelled-resumable job through its existing gate.", value_flags=_RUNNER_FLAGS | {"--walltime"}, boolean_flags=frozenset({"--retry-refused-walltime"}), required_flags=frozenset({"--runner"})),
    VerbSpec("runner", "reconcile", purpose="Fold all known child records and run the existing merge pass on this endpoint.", value_flags=_RUNNER_FLAGS, required_flags=frozenset({"--runner"})),
    VerbSpec("runner", "recovery", positional="<job-id>", purpose="Inspect job ownership and the external recovery review token.", value_flags=_RUNNER_FLAGS, required_flags=frozenset({"--runner"})),
    VerbSpec("runner", "recover", positional="<job-id>", purpose="Attest that the recorded owner exited and request gated recovery.", value_flags=_RUNNER_FLAGS | {"--review-token", "--reason"}, boolean_flags=frozenset({"--confirm-owner-exited"}), required_flags=frozenset({"--runner", "--review-token", "--reason", "--confirm-owner-exited"})),
    VerbSpec("runner", "capabilities",
             purpose="Ask a runner what it is and what it can execute.",
             value_flags=_RUNNER_FLAGS,
             required_flags=frozenset({"--runner"})),
    VerbSpec("runner", "upload", positional="<bundle.tar.gz>",
             purpose="Upload a run bundle to a runner and verify it arrived "
                     "byte-identical.",
             value_flags=_RUNNER_FLAGS,
             required_flags=frozenset({"--runner"})),
    VerbSpec("runner", "submit",
             purpose="Submit an already-uploaded bundle to a runner for "
                     "execution.",
             # `--reread-choices` (with --verb analyze): the analysis reads
             # every stored choice again with the runner's current parser.
             boolean_flags=frozenset({"--dry-run", "--no-evidence",
                                      "--reread-choices"}),
             # `--source` (with --verb analyze or evaluate): the completed run
             # on the runner to read, as `results check-choices` prints it.
             value_flags=_RUNNER_FLAGS | frozenset({
                 "--bundle-path", "--bundle-sha", "--verb", "--executor",
                 "--target-root", "--dtype", "--device", "--parallel",
                 "--source"}),
             required_flags=frozenset({"--runner", "--bundle-path",
                                       "--bundle-sha", "--verb"})),
    VerbSpec("runner", "jobs", positional="[<job-id>]",
             purpose="List a runner's jobs, read one, or cancel one.",
             boolean_flags=frozenset({"--cancel"}),
             value_flags=_RUNNER_FLAGS,
             required_flags=frozenset({"--runner"})),
    VerbSpec("runner", "merge", positional="<job-id>",
             purpose="Merge a split run whose shards ran under different "
                     "environments, with the difference accepted and recorded; "
                     "without the flag, show what would be accepted.",
             boolean_flags=frozenset({"--accept-mixed-environment"}),
             value_flags=_RUNNER_FLAGS | frozenset({"--review"}),
             required_flags=frozenset({"--runner"})),
    VerbSpec("runner", "status", positional="<job-id>",
             purpose="Report one job's scheduler view, records written so "
                     "far, and how it ended, then exit; a split run reports "
                     "each part.",
             value_flags=_RUNNER_FLAGS,
             required_flags=frozenset({"--runner"})),
    VerbSpec("runner", "logs", positional="<job-id>",
             purpose="Read a job's log lines from a runner; with --tail N, "
                     "its last N lines and those of its own scheduler output.",
             boolean_flags=frozenset({"--follow"}),
             value_flags=_RUNNER_FLAGS | frozenset({"--tail"}),
             required_flags=frozenset({"--runner"})),
    VerbSpec("runner", "evidence", positional="<job-id>",
             purpose="Download a finished job's evidence bundle and verify "
                     "its outer digest.",
             value_flags=_RUNNER_FLAGS | frozenset({"--out", "--temp",
                                                    "--max-bytes"}),
             required_flags=frozenset({"--runner", "--out"})),

    # --- runner serve (Phase 3) ---------------------------------------------
    #
    # The one verb in this family that does NOT address a runner: it BECOMES
    # one, by starting the engine's own service on loopback under a
    # RUNNER-OWNED root. It therefore declares none of `_RUNNER_FLAGS`'
    # addressing surface (`--runner`, `--ca-bundle`) — there is nothing to
    # address and no certificate to trust — and no token flag either: the
    # token is MINTED here rather than presented, and its path is printed.
    # `--timeout` keeps the family's "HOW LONG" meaning, narrowed to the one
    # wait this verb has: how long the engine may take to answer /api/info.
    VerbSpec("runner", "serve",
             purpose="Serve this machine as a managed local runner on "
                     "loopback.",
             value_flags=frozenset({"--runner-root", "--port", "--timeout"})),

    # --- run (Phase 5) ------------------------------------------------------
    #
    # The composite. It COMPOSES the six verbs above — it does not reimplement
    # any of them — and it is a SOLO family (`steerlab run <experiment>`,
    # never `steerlab run run <experiment>`) because there is no second `run`
    # verb to disambiguate from and the command a person types is the one the
    # documents should name.
    #
    # `--timeout` means something different here from everywhere else in this
    # binary, and the difference is deliberate rather than accidental: on the
    # `runner` verbs it is the per-REQUEST budget, because those verbs make
    # one request; on this one it is the deadline for the whole WAIT, because
    # that is the only duration a caller of a composite is thinking about. The
    # per-request budget keeps its own spelling here (`--request-timeout`) so
    # neither meaning has to be guessed from context.
    VerbSpec("run", "run", positional="<experiment>",
             purpose="Take a study to a runner and bring its verified "
                     "evidence home. The measured run and every step after it "
                     "need a frozen study; a draft is accepted for the two "
                     "steps that come before freeze, --verb validate and "
                     "--verb extract.",
             boolean_flags=frozenset({"--dry-run", "--no-evidence",
                                      "--no-wait", "--reread-choices"}),
             value_flags=frozenset({
                 "--runner", "--token-file", "--ca-bundle", "--timeout",
                 "--request-timeout", "--verb", "--executor", "--target-root",
                 "--dtype", "--device", "--parallel", "--evidence-out",
                 "--max-bytes", "--source"}),
             required_flags=frozenset({"--runner"})),
)

_SPECS_BY_LABEL = {spec.label: spec for spec in CLIENT_VERB_SPECS}

#: Families this binary dispatches, in the order ``--help`` prints them: the
#: first-run families lead (``setup``, ``workspace``, then ``authoring``, which
#: holds the study interview), because the top of this page is the first thing
#: a new caller reads.
#:
#: This tuple is what ``--help``, ``<family> --help``, and the unknown-family
#: repair all print, and :data:`HANDLERS` is what :func:`main` dispatches. The
#: two once disagreed — ``workspace``, ``setup``, and ``panel`` ran but were
#: listed nowhere, and ``steerlab workspace --help`` printed no verbs — so
#: ``test_client_cli.py::test_help_lists_every_dispatched_family`` now holds
#: this tuple, the handler table, and the verb table to the same set.
FAMILIES: tuple[str, ...] = ("setup", "workspace", "authoring", "experiment",
                             "concept", "bundle", "pack", "design", "agent",
                             "panel", "model", "science", "runner", "run",
                             "results")

#: Families whose ENTIRE surface is one verb, spelled as the family name and
#: nothing after it: ``steerlab run <experiment>``. Maps family → the verb its
#: spec is registered under. A solo family's documents and synopses name the
#: command a person actually types (``verb: "run"``), never the internal
#: ``"run run"`` its spec label carries.
SOLO_FAMILIES: dict = {"run": "run"}

#: The families that AUTHOR — the Phase-1b surface. The structural contract
#: "no authoring verb declares a flag that could hold a server locator" is
#: iterated over exactly these
#: (``test_client_cli.py::test_no_authoring_verb_accepts_a_server_locator``).
#: ``runner`` is excluded because addressing a runner is its entire job; it is
#: a SEPARATE family precisely so the exclusion is a line in a table rather
#: than a judgement call about a flag name.
AUTHORING_FAMILIES: tuple[str, ...] = ("experiment", "concept", "bundle", "pack", "design", "agent", "panel",
                                       "model", "workspace", "setup")

#: The generation-prompt emitter. NOT in :data:`AUTHORING_FAMILIES` despite
#: its name, and the distinction is the point: an authoring family WRITES into
#: the workspace, and this one reads a template registry and prints text. The
#: emitter of a generation prompt is never the acceptor of its output, so the
#: verb that emits one is structurally incapable of installing anything.
AUTHORING_PROMPT_FAMILY = "authoring"

#: The family that talks to a runner and authors nothing.
RUNNER_FAMILY = "runner"

#: The composite family (Phase 5). Excluded from :data:`AUTHORING_FAMILIES`
#: for the same reason ``runner`` is: addressing a runner is half its job. It
#: does author one thing — it IMPORTS evidence into the workspace — which is
#: precisely why it is not in the authoring set: an authoring verb may never
#: hold a locator, and this one must.
RUN_FAMILY = "run"

#: The family that takes stored results out of the workspace. NOT in
#: :data:`AUTHORING_FAMILIES`: it changes no study, concept, or manifest. It
#: reads a completed run and writes a new folder of tables and summaries
#: outside ``runs/``. It is local like the authoring families, so the "no flag
#: holds a server locator" contract is checked for it too.
RESULTS_FAMILY = "results"

#: Families that run without a workspace when none is named. The runner verbs
#: address a REMOTE engine and name their local paths explicitly (the bundle
#: to upload, the file to download into), so demanding a workspace to ask a
#: runner what it is would be ceremony. A workspace IS resolved when one is
#: named, so the envelope's ``workspace`` field stays truthful and a relative
#: path still means what it looks like.
#: ``authoring`` joins it for a different reason: an emission reads the
#: template registry, preferring a workspace's copy and falling back to the
#: shipped one, so a caller with no workspace still gets the shipped prompt
#: rather than a refusal about a study they never named.
WORKSPACE_OPTIONAL_FAMILIES: frozenset = frozenset(
    {RUNNER_FAMILY, AUTHORING_PROMPT_FAMILY, "science", "setup"})

#: The global flag that names the workspace. Declared here rather than on each
#: spec because it is lifted before the family is chosen — every verb takes it,
#: and the two verbs that do not need a workspace (``--version``, ``--help``)
#: never look.
ROOT_FLAG = "--root"

#: What a value flag's argument is called in a synopsis. A flag with no entry
#: renders ``<value>`` — the honest fallback, never an invented shape.
METAVARS: dict = {
    "--alpha-units": "<norm|raw>",
    "--alphas": "<a1,a2,…>",
    "--artifact": "<runs/<run>/<name>>",
    "--band-width": "<k>",
    "--battery": "<path>",
    "--bundle-path": "<runner-side-path>",
    "--bundle-sha": "<digest>",
    "--ca-bundle": "<path>",
    "--corpus": "<a,b,c>",
    "--demo": "<mlx|mps|cuda>",
    "--description": "<text>",
    "--dev-prompts": "<path>",
    "--device": "<cuda|cpu|mps>",
    "--dtype": "<auto|float16|bfloat16|float32>",
    "--eval-run": "<run-dir>",
    "--evidence-out": "<file.tar.gz>",
    "--extraction-rendering": "<json>",
    "--reading-position": "<label>",
    "--executor": "<local|slurm>",
    "--file": "<path>",
    "--layer-fractions": "<f1,f2,…>",
    "--layers": "<L1,L2,…>",
    "--max-bytes": "<n>",
    "--max-tokens": "<n>",
    "--method": "<method>",
    "--model": "<id>",
    "--out": "<file>",
    "--parallel": "<n>",
    "--pool-from": "<token-index>",
    "--port": "<n>",
    "--reference": "<stories-concept>",
    "--request-timeout": "<seconds>",
    "--revision": "<commit>",
    "--gpu-type": "<type>",
    "--root": "<dir>",
    "--run": "<run-dir>",
    "--runner": "<url>",
    "--source": "<runs/run-dir>",
    "--runner-root": "<dir>",
    "--set": "<key>=<json>",
    "--sha256": "<digest>",
    "--review-sha256": "<digest>",
    "--manifest-sha256": "<digest>",
    "--artifact-sha256": "<digest>",
    "--sidecar-sha256": "<digest>",
    "--side": "<positive|negative>",
    "--slots": "<concept>:<layer>:<alpha>[,…]",
    "--source-concept": "<concept>",
    "--target-root": "<dir>",
    "--temp": "<path>",
    "--timeout": "<seconds>",
    "--token-file": "<path>",
    "--verb": "<run|sweep|validate|…>",
}

#: Verb-qualified spellings, for a flag whose ARGUMENT is a different kind of
#: thing on one verb. ``--out`` is a file everywhere except ``results export``,
#: where it is the folder the export is written into.
VERB_METAVARS: dict = {
    "results export --out": "<dir>",
    "science lens-copy --from": "<workspace-dir>",
    "science lens-copy --plan-sha256": "<digest>",
    "runner lens-push --adopt": "<path-on-the-site>",
    "concept import-chat --positive": "<chat.jsonl>",
    "concept import-chat --negative": "<chat.jsonl>",
    "concept import-chat --validation-pairs": "<n>",
    "concept import-chat --seed": "<n>",
    # The J-lens readout's layers are THIS model's source layers, and a range
    # (20-24) is accepted beside single indices.
    "experiment set-jlens-readout --layers": "<l,l-l,…>",
    "experiment set-jlens-readout --top-k-layers": "<l,l-l,…>",
    "experiment set-jlens-readout --top-k": "<k>",
    "experiment set-jlens-readout --watchlist": "<token-id,…>",
    "experiment set-jlens-readout --qualification": "<qualification-id>",
    "experiment set-jlens-readout --tokenizer-hash": "<sha256>",
    "experiment set-jlens-readout --max-armed-layers": "<n>",
    "experiment set-jlens-readout --max-observations": "<n>",
    "experiment set-jlens-readout --max-trace-bytes": "<bytes>",
    "experiment set-jlens-readout --max-full-vocab-projections": "<n>",
    "experiment set-prompt-reading --chunk-tokens": "<n>",
    "experiment set-prompt-reading --above-tokens": "<m>",
}


# --- non-gate error codes ------------------------------------------------------
#
# The two closed GATE vocabularies (`LIFECYCLE_GATE_IDS`, `FORCED_GATE_IDS`)
# describe a STUDY's state and are cross-engine. These describe an invocation
# or an authoring rule and ride in `error.code` beside the envelope's own
# `notFound` / `usage` / `unknownFlag`, with `error.gate` ABSENT — which is
# what tells an agent not to switch on them as gates.

#: The workspace was never named. Not `notFound`: nothing was looked for.
WORKSPACE_UNSET_CODE = "workspaceNotSet"
#: An authoring rule of `experiment_store` declined, carrying no gate id — the
#: alpha-units declaration (Phase 1a G6), a duplicate name, a frozen manifest.
#: The REPAIR is the payload here; the code only says which switch to use.
AUTHORING_REFUSED_CODE = "authoringRefused"
#: A bundle refused itself — outer-digest mismatch, a member escaping the
#: root, a closure hole. Refusal, never failure: nothing broke.
BUNDLE_REFUSED_CODE = "bundleRefused"
#: A malformed flag VALUE (`--alpha-units sometimes`). 64, like every other
#: malformed invocation.
USAGE_CODE = "usage"
#: A verb (or family) this binary does not have. Distinct from `usage` because
#: the repair is different in kind: not "fix the value" but "here is the
#: roster". Deliberately NOT the engine's `macAuthorityVerb` — that code means
#: "the verb exists, elsewhere", and nothing here redirects.
UNKNOWN_VERB_CODE = "unknownVerb"
#: A ``runner`` verb needed something about the CONNECTION that was not
#: supplied — no ``--runner``, an unreadable token file. Distinct from
#: `usage` because the repair names an environment variable or a file rather
#: than a flag value.
RUNNER_USAGE_CODE = "runnerUsage"
#: A finished job the client was asked for evidence from packaged none. Not
#: `notFound` (the JOB was found) and not a failure (nothing broke): the run
#: really has no bundle to bring home.
NO_EVIDENCE_CODE = "evidenceNotPackaged"
#: A finished job whose record says its evidence is not ready to import
#: (``result.evidenceReadiness``; external review 2026-12-18, C2). Never
#: :data:`NO_EVIDENCE_CODE`: an archive was expected, and the record says why
#: there is none to fetch. ``pending`` while the server is trying again on
#: its own; a refusal a person acts on otherwise.
EVIDENCE_NOT_READY_CODE = "evidenceNotReady"
#: A finished job whose record names one archive path under two digests,
#: with nothing to say which bytes are the run's evidence (external review
#: 2026-12-19, D5). Nothing is fetched: a download held to either digest
#: would be a guess. A refusal, with the path and the digests.
EVIDENCE_CONFLICT_CODE = "evidenceReferenceConflict"
#: ``runner serve`` was pointed at the workspace it would have to stay out of
#: (Phase 3, the two-roles rule). A refusal, and one that names the rule: a
#: managed runner with a client workspace for a root is not a runner, it is
#: the privileged local path the bundle protocol exists to forbid.
RUNNER_ROOT_IS_WORKSPACE_CODE = "runnerRootIsWorkspace"
#: ``runner serve`` on an install that carries the client but not the engine.
#: Named BEFORE anything starts: a half-started service whose first request
#: dies on `import fastapi` is a worse answer than a sentence naming the extra.
RUNNER_EXTRA_MISSING_CODE = "runnerExtraMissing"
#: The port ``runner serve`` was told to use is already listening. Refusal,
#: not failure: something is there, and silently serving on a different port
#: (or exiting with a traceback from uvicorn) are both worse.
RUNNER_PORT_UNAVAILABLE_CODE = "runnerPortUnavailable"
#: The engine process started and then died, or never answered ``/api/info``
#: inside the deadline. An operational failure — nothing declined anything.
RUNNER_START_FAILED_CODE = "runnerStartFailed"
#: ``runner serve`` on a platform the ENGINE cannot serve on. Windows, today
#: and by maintainer ruling: the engine's file-locking chain is ``fcntl``, which
#: does not exist there, and a platform abstraction is not being invested in.
#: A typed refusal that says so — before any filesystem work — is honest;
#: minting a token, making a runner root, and then dying inside a child
#: process on ``import fcntl`` is not. Nothing else on this surface is
#: affected: authoring locally and submitting to a REMOTE runner both work on
#: Windows, and the refusal names that path.
RUNNER_PLATFORM_UNSUPPORTED_CODE = "runnerPlatformUnsupported"
#: ``run`` was asked for a step that needs a frozen study, on one that is not.
#: The measured run hands a bundle to a machine that will execute it and cite
#: the result, and a draft has no freeze hash for that citation to rest on.
#: The refusal names the steps a draft IS accepted for
#: (:data:`DRAFT_STUDY_VERBS`) and the route from this draft to a frozen one.
NOT_FROZEN_CODE = "experimentNotFrozen"
#: The runner cannot execute what ``run`` was asked to submit — an unknown
#: study verb, an unknown executor, or ``--executor slurm`` against a runner
#: that schedules locally. Raised BEFORE the upload: an archive staged on a
#: runner that was never going to run it is disk nobody reclaims.
RUNNER_CANNOT_EXECUTE_CODE = "runnerCannotExecute"
#: The submit request was sent and never answered. NOT a refusal and never
#: retried: the job may exist, and the only honest repair is to LOOK. State
#: ``pending`` (exit 12) since public issue #11: on a cluster the runner is
#: usually still preparing the job, and on a runner that advertises
#: ``cluster.submissionKey`` a repeat is answered with that job.
SUBMIT_OUTCOME_UNKNOWN_CODE = "submitOutcomeUnknown"
#: The remote job reached a terminal state that is not a success. The evidence
#: it did package still comes home; this code says the RUN failed, loudly, so
#: nothing downstream mistakes a partial for a result.
REMOTE_JOB_FAILED_CODE = "remoteJobFailed"
#: ``run --wait`` gave up watching. The remote job was deliberately NOT
#: cancelled — this client never kills work it did not do.
WAIT_DEADLINE_CODE = "waitDeadlineExceeded"
#: `model set-capability` on a model whose template was never probed: an
#: override sits beside a DETECTED value, and this client cannot detect one.
CAPABILITY_RECORD_MISSING_CODE = "capabilityRecordMissing"


class ClientRefusal(Exception):
    """A refusal this module raises itself, already typed.

    Everything the underlying modules raise is translated in
    :func:`_envelope_for_exception`; this is for the refusals that belong to
    the CLIENT — an unnamed workspace, a flag value outside its vocabulary —
    which have no module-level exception to carry them.

    ``payload`` is the material of the envelope's ``result`` on a refusal. It
    exists for the runner verbs, whose declines carry facts a caller acts on
    (the two digests of a mismatch, which runner answered, the job id) — and
    it is the reason :func:`_envelope_for_exception` needs no import from
    :mod:`steerlab_server.client.runner`: the runner handler translates its
    own exceptions into this one, so the authoring paths never pull httpx to
    build a refusal document.
    """

    def __init__(self, *, code: str, reason: str, repair_action: str,
                 state: str = "blocked", payload: dict | None = None,
                 gate: str | None = None) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.repair_action = repair_action
        self.state = state
        self.payload = dict(payload or {})
        #: A LIFECYCLE gate id, when this refusal is one of the store's own
        #: rules re-raised from a client verb rather than a client rule. The
        #: contract is that a lifecycle refusal's ``code`` IS its gate id and
        #: that ``error.gate`` is present — a client that dropped the gate
        #: would make its refusal unrecognisable to an agent switching on it.
        self.gate = gate


class ServeCompleted(Exception):
    """``runner serve`` already emitted its document and has now stopped.

    The envelope-then-stream shape (``PORTABILITY-CONTRACTS`` §9.4) needs a
    way to say
    "the document is gone, do not write a second one": every other verb
    RETURNS a :class:`CLIResult` that :func:`main` turns into exactly one
    envelope, but this one emits a STARTUP envelope and then serves for as
    long as the operator leaves it running. Raising is how it returns without
    re-entering that path — caught in :func:`main` above the blanket handler,
    where it becomes the process exit code and nothing else.
    """

    def __init__(self, exit_code: int) -> None:
        super().__init__(f"runner serve finished with {exit_code}")
        self.exit_code = exit_code


# --- parsing -------------------------------------------------------------------


class Invocation:
    """One parsed client invocation.

    Mirrors ``cli_envelope.Invocation`` and adds the two things the client's
    verbs need that the engine's pass-through dispatch did not: a resolved
    FLAG MAP (the engine hands its verbs an argv slice, because those verbs
    already parse their own), and repeatable value flags (``--set``).
    """

    def __init__(self, *, family: str, spec: VerbSpec | None,
                 positionals: list, flags: dict, json: bool = False,
                 out_path: str | None = None, help: bool = False) -> None:
        self.family = family
        self.spec = spec
        self.positionals = positionals
        self.flags = flags
        self.json = json
        self.out_path = out_path
        self.help = help
        #: The REAL stdout, kept for the one verb whose document is a STARTUP
        #: envelope rather than a completion envelope (``runner serve``).
        #: Every other verb lets :func:`main` emit for it after the handler
        #: returns; a verb that never returns while it is working has to emit
        #: mid-flight, and under ``--json`` ``sys.stdout`` is pointed at
        #: stderr by then. Set by :func:`main` before dispatch; ``None``
        #: everywhere else, including in tests that build an Invocation by
        #: hand.
        self.document_stream = None
        #: The workspace this invocation resolved (``--root`` or
        #: ``$STEERLAB_WORKSPACE``), or ``None`` when a workspace-optional
        #: family ran without one. Set by :func:`main`. The runner verbs record
        #: a submitted job's origin here (``client.job_origins``) only when a
        #: workspace was actually named — never in an inherited engine root.
        self.workspace_root = None

    @property
    def label(self) -> str:
        return verb_label(self.spec) if self.spec else self.family

    def one(self, flag: str) -> str | None:
        """The last value given for ``flag``, or ``None``. Last-wins, so a
        wrapper script that appends an override does what it looks like it
        does."""
        values = self.flags.get(flag)
        return values[-1] if values else None

    def all(self, flag: str) -> list:
        return list(self.flags.get(flag, ()))

    def has(self, flag: str) -> bool:
        return flag in self.flags


def spec_for(family: str, verb: str | None) -> VerbSpec | None:
    if verb is None:
        return None
    return _SPECS_BY_LABEL.get(f"{family} {verb}")


def verb_label(spec: VerbSpec) -> str:
    """How a verb NAMES itself — in an envelope's ``verb``, in a synopsis, and
    in a repair sentence.

    Almost always ``<family> <verb>``, which is what :class:`VerbSpec` builds.
    A SOLO family is the exception: its whole surface is one verb spelled as
    the family name, so ``steerlab run`` is the command and a document
    reporting ``verb: "run run"`` would name a spelling nobody can type.
    """
    if SOLO_FAMILIES.get(spec.family) == spec.verb:
        return spec.family
    return spec.label


def parse(family: str, args: list) -> Invocation:
    """Parse one family invocation's arguments (everything AFTER the family
    name), strictly.

    An undeclared flag raises :class:`cli_envelope.UsageError` — the engine's
    class, so the code (``unknownFlag``), the reason and the repair sentence
    are the same strings on both surfaces. ``--help`` is answered before any
    positional is validated: a caller asking what the arguments are must not
    have to supply them first.
    """
    # A SOLO family's first token is already its first POSITIONAL — there is
    # no verb word to consume, because the family name is the verb.
    solo_verb = SOLO_FAMILIES.get(family)
    if solo_verb is not None:
        verb = solo_verb
        spec = spec_for(family, solo_verb)
        first = 0
    else:
        verb = args[0] if args and not args[0].startswith("--") else None
        spec = spec_for(family, verb)
        first = 1

    if HELP_FLAG in args:
        return Invocation(family=family, spec=spec, positionals=[], flags={},
                          json=(JSON_FLAG in args), help=True)

    if spec is None:
        known = sorted(s.verb for s in CLIENT_VERB_SPECS if s.family == family)
        raise ClientRefusal(
            code=UNKNOWN_VERB_CODE,
            reason=(f"{family} has no verb {verb!r} on this client"
                    if verb else f"{family} needs a verb"),
            repair_action=f"{family} verbs: {' '.join(known)}  (see "
                          f"`{PROGRAM} {family} {HELP_FLAG}`)")

    positionals: list = []
    flags: dict = {}
    json_mode = False
    out_path = None
    index = first
    while index < len(args):
        token = args[index]
        if not token.startswith("--"):
            positionals.append(token)
            index += 1
            continue
        nxt = args[index + 1] if index + 1 < len(args) else None

        if token == JSON_FLAG:
            json_mode = True
            index += 1
            continue
        if token == OUT_FLAG and OUT_FLAG not in spec.value_flags:
            # `--out` is the envelope's destination — EXCEPT on the two verbs
            # that declare it as their own argument (`bundle package --out
            # <archive>`, `runner evidence --out <file>`). Before this the
            # global branch ran first unconditionally, so those verbs' `--out`
            # never reached `invocation.flags` at all: the flag silently wrote
            # the DOCUMENT to the path and the verb used its default output.
            # A declared flag that quietly does something else is worse than a
            # missing one, so the declaration wins. Those two verbs' envelope
            # still travels on stdout under `--json`; they simply have no
            # second spelling for "write the document to a file".
            if nxt is None or nxt.startswith("--"):
                raise UsageError(f"{OUT_FLAG} (needs a file path)", spec.label,
                                 spec.declared_flags)
            out_path = nxt
            index += 2
            continue
        if token in spec.boolean_flags:
            flags.setdefault(token, []).append("")
            index += 1
            continue
        if token in spec.value_flags:
            if nxt is None or nxt.startswith("--"):
                raise UsageError(f"{token} (needs a value)", spec.label,
                                 spec.declared_flags)
            flags.setdefault(token, []).append(nxt)
            index += 2
            continue
        raise UsageError(token, spec.label, spec.declared_flags)

    return Invocation(family=family, spec=spec, positionals=positionals,
                      flags=flags, json=json_mode, out_path=out_path)


# --- the workspace -------------------------------------------------------------


def _lift_root(args: list) -> tuple[list, str | None]:
    """Pop the global ``--root <dir>``, returning the remaining args.

    Global rather than per-verb because it names WHICH workspace answered, not
    what the verb does, and because a caller must be able to write it before or
    after the verb without thinking about it.
    """
    out = list(args)
    root = None
    while ROOT_FLAG in out:
        i = out.index(ROOT_FLAG)
        if i + 1 >= len(out) or out[i + 1].startswith("--"):
            raise ClientRefusal(
                code=USAGE_CODE,
                reason=f"{ROOT_FLAG} requires a directory path",
                repair_action=f"{PROGRAM} {ROOT_FLAG} <workspace-dir> <verb> …")
        root = out[i + 1]
        out = out[:i] + out[i + 2:]
    return out, root


def resolve_workspace(explicit: str | None) -> str:
    """The workspace this invocation authors, or a typed refusal naming BOTH
    ways to name one.

    There is no default and there will not be one. The engine's
    ``paths.project_root()`` falls back to the current directory, which is
    right for a cluster node started inside its cache and wrong for a client:
    the commonest client mistake is authoring into the SOURCE CHECKOUT, and a
    cwd fallback makes that mistake silent and successful. Naming the
    workspace is one flag; recovering a study written into the wrong tree is
    not.
    """
    raw = explicit if explicit is not None else os.environ.get(WORKSPACE_ENV)
    if not (raw or "").strip():
        raise ClientRefusal(
            code=WORKSPACE_UNSET_CODE,
            reason=(f"no workspace named: pass {ROOT_FLAG} <dir> or set "
                    f"{WORKSPACE_ENV} — this client authors a workspace "
                    "directly and never guesses which one"),
            repair_action=(
                f"{PROGRAM} {ROOT_FLAG} ~/SteerLab/Workspaces/<study> <verb> … "
                f"or: export {WORKSPACE_ENV}=~/SteerLab/Workspaces/<study>  "
                "(create one with `steerlab workspace init <dir>`, or use a "
                "shared existing workspace directory)"))
    root = os.path.realpath(os.path.abspath(os.path.expanduser(raw)))
    if not os.path.isdir(root):
        raise ClientRefusal(
            code="notFound", state="notFound",
            reason=f"workspace {raw!r} is not a directory",
            repair_action=(
                "name an existing workspace directory — a typo'd root would "
                "otherwise point every path at nothing, and the verb would "
                "author a study nobody can find"))
    # From here on the workspace IS the artifact root: `experiment.paths` reads
    # STEERLAB_ROOT, and so does the envelope's `workspace` field. Exported
    # rather than threaded through every call so the two cannot disagree.
    os.environ["STEERLAB_ROOT"] = root
    return root


# --- help ----------------------------------------------------------------------


def _metavar(flag: str, label: str | None = None) -> str:
    if label is not None and f"{label} {flag}" in VERB_METAVARS:
        return VERB_METAVARS[f"{label} {flag}"]
    return METAVARS.get(flag, "<value>")


def synopsis(spec: VerbSpec) -> str:
    """One synopsis line for one verb. Required flags render unbracketed —
    "optional" and "the verb will not run without it" are the difference
    between a usable synopsis and a misleading one."""
    parts = [PROGRAM, verb_label(spec)]
    if spec.positional:
        parts.append(spec.positional)
    for flag in sorted(spec.required_flags):
        parts.append(f"{flag} {_metavar(flag, spec.label)}"
                     if flag in spec.value_flags else flag)
    for flag in sorted(spec.value_flags - spec.required_flags):
        parts.append(f"[{flag} {_metavar(flag, spec.label)}]")
    for flag in sorted(spec.boolean_flags - spec.required_flags):
        parts.append(f"[{flag}]")
    return " ".join(parts)


def help_text(family: str | None = None, verb: str | None = None) -> str:
    """The page ``--help`` prints. Generated from :data:`CLIENT_VERB_SPECS`, so
    it cannot describe a verb this binary does not have."""
    spec = spec_for(family or "", verb)
    if spec is not None:
        lines = [synopsis(spec), "", f"  {spec.purpose}", "",
                 "flags:"]
        for flag in spec.declared_flags:
            metavar = (f" {_metavar(flag, spec.label)}"
                       if flag in spec.value_flags else "")
            lines.append(f"  {flag}{metavar}")
        lines.append(f"  {ROOT_FLAG} {_metavar(ROOT_FLAG)}")
        return "\n".join(lines) + "\n"

    lines = [
        f"usage: {PROGRAM} [{ROOT_FLAG} <workspace-dir>] <family> <verb> "
        f"[…] [{JSON_FLAG}] [{OUT_FLAG} <file>]",
        "",
        f"{PROGRAM} is the cross-platform CLIENT: it authors the LOCAL "
        "workspace it is",
        "pointed at, and hands hash-pinned bundles to a runner that executes "
        "them.",
        "It runs no model itself. The engine's command line is "
        "`steerlab-server`.",
        "",
        f"The workspace comes from {ROOT_FLAG} <dir> or ${WORKSPACE_ENV}; "
        "there is no default.",
        f"The {RUNNER_FAMILY} verbs take {'--runner'} <url> and read their "
        f"bearer token from",
        f"${RUNNER_TOKEN_ENV} or --token-file <path> — never from a flag "
        "(argv is public).",
        f"`{RUNNER_FAMILY} serve` is the exception: it BECOMES a runner "
        "(loopback, token mode,",
        "a runner-owned root that is never your workspace) and prints the "
        "URL and token path.",
        "",
    ]
    for name in FAMILIES:
        if family and name != family:
            continue
        lines.append(f"{name}:")
        for spec in CLIENT_VERB_SPECS:
            if spec.family != name:
                continue
            lines.append(f"  {synopsis(spec)}")
            lines.append(f"      {spec.purpose}")
        lines.append("")
    lines.append(f"{PROGRAM} --version    the package version and this "
                 "entry point's role")
    return "\n".join(lines) + "\n"


def help_payload(family: str | None = None, verb: str | None = None) -> dict:
    """The same page as DATA, so a machine caller never parses the columns a
    human reads."""
    specs = [s for s in CLIENT_VERB_SPECS
             if (family is None or s.family == family)
             and (verb is None or s.verb == verb)]
    return {
        "program": PROGRAM,
        "role": ROLE,
        "workspaceFlag": ROOT_FLAG,
        "workspaceEnvironmentVariable": WORKSPACE_ENV,
        "verbs": [{
            "family": spec.family,
            "verb": spec.verb,
            "label": verb_label(spec),
            "purpose": spec.purpose,
            "positional": spec.positional,
            "synopsis": synopsis(spec),
            "flags": spec.declared_flags,
            "requiredFlags": sorted(spec.required_flags),
        } for spec in specs],
    }


# --- verbs: experiment ---------------------------------------------------------


def _require(values: list, count: int, spec: VerbSpec) -> None:
    if len(values) < count:
        raise ClientRefusal(
            code=USAGE_CODE,
            reason=f"usage: {synopsis(spec)}",
            repair_action=f"{PROGRAM} {verb_label(spec)} {HELP_FLAG}  "
                          "(the verb's declared surface, runs nothing)")


def _experiment_summary(document: dict) -> dict:
    """The listing row for one manifest document. FULL hashes: the human line
    elides them, a machine document must not."""
    return {
        "name": document.get("name"),
        "status": document.get("status"),
        "modelID": document.get("modelID"),
        "modelRevision": document.get("modelRevision"),
        "concepts": [c.get("name") for c in document.get("concepts") or []],
        "conditionCount": len(document.get("conditions") or []),
        "freezeHash": document.get("freezeHash"),
    }


def _alpha_in_norm_units(invocation: Invocation) -> bool | None:
    """``--alpha-units norm|raw`` → the manifest's boolean, or ``None`` when
    the flag is ABSENT.

    ``None`` is not a default: it is passed through as an ABSENT key, so
    ``experiment_store._condition_entry`` produces the engine's own typed
    refusal carrying ``ALPHA_UNITS_REPAIR``. That refusal is a cross-engine
    contract (Phase 1a, G6) whose text is a twin literal of the Mac's — the
    one thing this client must not paraphrase.
    """
    raw = invocation.one("--alpha-units")
    if raw is None:
        return None
    if raw == "norm":
        return True
    if raw == "raw":
        return False
    raise ClientRefusal(
        code=USAGE_CODE,
        reason=(f"--alpha-units must be norm | raw — got {raw!r}. norm "
                "denominates α by the residual-stream norm at that layer on "
                "the pinned neutral corpus, which is what makes α comparable "
                "across concepts"),
        repair_action=("re-run with --alpha-units norm (the project "
                       "convention) or --alpha-units raw"))


def _parse_slots(spec_text: str) -> list:
    """``<concept>:<layer>:<alpha>[,…]`` — the manifest's own spelling.

    Not (yet) the Mac verb's four-field form (``…:<alpha>[:add|ablate]``),
    and this client has no ``--control``: an ablation or a control cell is
    declared on the Mac, or through the manifest document itself
    (``POST /api/authoring/{name}/condition``), and ``experiment_store.
    _condition_entry`` carries the slot's ``mode`` and the condition's
    ``controlType`` since 2026-09-05. A fourth field here is REFUSED (usage),
    never silently dropped — extending the grammar is a client change with
    its own reference-doc regeneration, not a projection fix.
    """
    slots = []
    for chunk in spec_text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split(":")
        if len(parts) != 3:
            raise ClientRefusal(
                code=USAGE_CODE,
                reason=(f"slot {chunk!r} is not <concept>:<layer>:<alpha> — "
                        "this client declares the three fields the manifest "
                        "stores"),
                repair_action=("--slots <concept>:<layer>:<alpha>[,…], e.g. "
                               "--slots french:17:0.4"))
        concept, layer, alpha = (p.strip() for p in parts)
        try:
            slots.append({"concept": concept, "layer": int(layer),
                          "alpha": float(alpha)})
        except ValueError:
            raise ClientRefusal(
                code=USAGE_CODE,
                reason=(f"slot {chunk!r} has a non-numeric layer or alpha"),
                repair_action=("--slots <concept>:<layer>:<alpha> — layer is "
                               "an integer, alpha a number")) from None
        if slots[-1]["layer"] < 0:
            # The Mac's `declare-condition` has always refused this at its
            # parse; here it was written, and met only by the run.
            raise ClientRefusal(
                code=USAGE_CODE,
                reason=(f"slot {chunk!r} has a negative layer — a layer is a "
                        "block index, 0 or more"),
                repair_action=("--slots <concept>:<layer>:<alpha> — layer is "
                               "an integer, 0 or more"))
    return slots


#: Every setting flag of ``experiment set-jlens-readout``. A clear takes none.
_JLENS_READOUT_SETTINGS = ("--layers", "--top-k", "--top-k-layers",
                           "--watchlist", "--qualification", "--tokenizer-hash",
                           "--max-armed-layers", "--max-observations",
                           "--max-trace-bytes", "--max-full-vocab-projections",
                           "--no-companion", "--keep-tokens")

#: How a binding readout ceiling reads in a sentence.
_JLENS_CEILING_WORDS = {"maxFullVocabProjections": "full-vocabulary projections",
                        "maxTraceBytes": "trace bytes",
                        "maxObservations": "observations"}


def _jlens_readout_settings(invocation: Invocation, name: str):
    """The verb's flags → ``Settings``, shape-checked by the owner's parsers."""
    from .experiment import jlens_readout_authoring as readout

    def given(flag):
        return invocation.one(flag) is not None

    layers = invocation.one("--layers")
    if layers is None:
        raise readout.store.MeasurementDeclarationError(
            "a J-lens readout needs --layers: the source layers it reads",
            repair=readout.usage(name))
    budget = {field: readout.parse_whole(
                  invocation.one(flag), flag, low=1,
                  high=readout.MAX_BUDGET_VALUE, name=name)
              for flag, field in readout.BUDGET_FLAGS if given(flag)}
    settings = readout.Settings(
        layers=readout.parse_layers(layers, "--layers", name=name),
        top_k=(readout.parse_whole(invocation.one("--top-k"), "--top-k",
                                   low=0, high=readout.MAX_TOP_K, name=name)
               if given("--top-k") else 0),
        top_k_layers=(readout.parse_layers(invocation.one("--top-k-layers"),
                                           "--top-k-layers", name=name)
                      if given("--top-k-layers") else None),
        watchlist=readout.parse_watchlist(invocation.one("--watchlist") or "",
                                          name=name),
        companion=not invocation.has("--no-companion"),
        budget=budget,
        qualification_id=(invocation.one("--qualification") or "").strip()
        or None,
        tokenizer_hash=(readout.parse_sha256(invocation.one("--tokenizer-hash"),
                                             "--tokenizer-hash", name=name)
                        if given("--tokenizer-hash") else None),
        record_token_ids=invocation.has("--keep-tokens"))
    readout.check_settings(settings, name=name)
    return settings


def _set_jlens_readout(invocation: Invocation, name: str,
                       lens_id: str) -> CLIResult:
    """``experiment set-jlens-readout``. The owner is
    ``experiment.jlens_readout_authoring``; this is the flag translation and
    the echo. Swift twin: the ``set-jlens-readout`` case of
    ``ExperimentCLIRunner``, with the same flat result keys."""
    from .experiment import experiment_store as store
    from .experiment import jlens_readout_authoring as readout

    lens_id = lens_id.strip()
    dry_run = invocation.has("--dry-run")
    try:
        if not lens_id:
            typed = [f for f in _JLENS_READOUT_SETTINGS if invocation.has(f)]
            if typed:
                raise store.MeasurementDeclarationError(
                    f"\"\" clears the J-lens readout, and {', '.join(typed)} "
                    "declares one — a clear takes no settings",
                    repair=(f"{PROGRAM} experiment {readout.VERB} {name} \"\"  "
                            f"(clears it), or {readout.usage(name)}"))
            document, existed = readout.clear(name, dry_run=dry_run)
            line = ((f"(dry run, nothing written) would clear the J-lens "
                     f"readout on {name!r}" if dry_run else
                     f"cleared the J-lens readout on {name!r}")
                    if existed else
                    f"{name!r} declares no J-lens readout — nothing to clear")
            print(line)
            return CLIResult(
                message=line, changed=existed and not dry_run,
                payload={"experiment": name, "lensID": None,
                         "jlensReadout": None,
                         "written": existed and not dry_run,
                         "pinsComplete": False, "estimate": None,
                         "pins": None, "macCommand": None, "notes": []})
        settings = _jlens_readout_settings(invocation, name)
        report = readout.declare(name, lens_id, settings, dry_run=dry_run)
    except store.MeasurementDeclarationError as exc:
        # An out-of-range value, an unfitted layer, or a budget that cannot
        # cover one response: MALFORMED (64), the Swift twin's classification.
        raise ClientRefusal(
            code=USAGE_CODE, state="blocked", reason=str(exc),
            repair_action=exc.repair_action) from exc
    block, priced = report["block"], report["estimate"]
    per = priced["perResponse"]
    pieces = [f"lens {lens_id}",
              f"layers {readout.compact_layers(block['layers'])}"]
    if block["topK"]:
        pieces.append(f"top-{block['topK']} at {priced['topKLayers']} layer(s)")
    if block["watchlist"]:
        pieces.append(f"{len(block['watchlist'])} watched token(s)")
    pieces.append("logit-lens companion "
                  + ("on" if block["logitLensCompanion"] else "off"))
    line = (("(dry run, nothing written) would declare" if dry_run
             else "declared")
            + f" a J-lens readout on {name!r}: " + ", ".join(pieces))
    allowed = priced["responsesAllowed"]
    cost = (f"priced at the {priced['maxTokens']}-token cap, one response "
            f"costs {per['observations']:,} observations, "
            f"{per['fullVocabProjections']:,} full-vocabulary projections, "
            f"and about {per['projectedTraceBytes'] / 1e6:.1f} MB of trace; "
            + (f"the declared budget covers {allowed:,} response(s), limited "
               f"by {_JLENS_CEILING_WORDS[priced['limitedBy']]}. Run start "
               "refuses a study with more responses than that (conditions × "
               "items × samples)" if allowed is not None else
               "the declared budget does not bound the number of responses"))
    print(line)
    print(cost)
    for note in report["notes"]:
        sys.stderr.write(f"note: {note}\n")
    if dry_run:
        print(f"steerlab-cli spelling: {report['macCommand']}")
    return CLIResult(
        message=line, changed=not dry_run,
        payload={
            "experiment": name,
            "lensID": lens_id,
            # The block AS WRITTEN (or as it would be, on a dry run), every
            # pin in full, so a caller reads the declaration rather than the
            # flags it typed.
            "jlensReadout": block,
            "written": not dry_run,
            "pinsComplete": "configHash" in block,
            "estimate": priced,
            "pins": report["pins"],
            "macCommand": report["macCommand"],
            "notes": report["notes"],
        })


def _set_prompt_reading(invocation: Invocation, name: str) -> CLIResult:
    """``experiment set-prompt-reading``. The owner is
    ``experiment.prompt_reading``; this is the flag translation and the echo.
    Swift twin: the ``set-prompt-reading`` case of ``ExperimentCLIRunner``
    (``PromptReading.run``), with the same flat result keys."""
    from .experiment import experiment_store as store
    from .experiment import prompt_reading

    dry_run = invocation.has("--dry-run")
    try:
        rule = prompt_reading.rule_from_flags(
            single_pass=invocation.has("--single-pass"),
            chunk_tokens=invocation.one("--chunk-tokens"),
            above_tokens=invocation.one("--above-tokens"),
            clear=invocation.has("--clear"), name=name)
    except store.MeasurementDeclarationError as exc:
        raise ClientRefusal(
            code=USAGE_CODE, state="blocked", reason=str(exc),
            repair_action=exc.repair_action) from exc
    _document, previous, written = prompt_reading.declare(
        name, rule, dry_run=dry_run)
    line = prompt_reading.echo(name, rule, previous=previous, dry_run=dry_run)
    print(line)
    return CLIResult(
        message=line, changed=written,
        payload=prompt_reading.result_payload(name, rule, previous=previous,
                                              written=written))


def _experiment(invocation: Invocation) -> CLIResult:
    """The study-authoring verbs. Every call is the one the matching route in
    ``api/routes.py`` makes; every payload key twins the Mac verb's."""
    if invocation.spec.verb in authoring_commands.EXPERIMENT_VERBS:
        return authoring_commands.run(invocation)
    if invocation.spec.verb in housekeeping_commands.EXPERIMENT_VERBS:
        return housekeeping_commands.run(invocation)
    if invocation.spec.verb in study_assembly.EXPERIMENT_VERBS:
        return study_assembly.run(invocation)
    if invocation.spec.verb in custom_code_commands.EXPERIMENT_VERBS:
        return custom_code_commands.run(invocation)
    from .experiment import experiment_store as store
    from .experiment.manifest import Manifest
    from .experiment.paths import experiments_directory

    spec = invocation.spec
    verb = spec.verb
    args = invocation.positionals

    if verb == "list":
        directory = experiments_directory()
        # Hidden entries are not studies: `experiment delete` (and the app's
        # Delete) move a draft into an `experiments/.trash-<time>/` folder.
        names = sorted(
            n for n in os.listdir(directory)
            if not n.startswith(".")
            and (os.path.isdir(os.path.join(directory, n)) or n.endswith(".json"))
        ) if os.path.isdir(directory) else []
        listed: list = []
        for name in names:
            plain = name.removesuffix(".json")
            try:
                document = store.load_raw(plain)
                row = _experiment_summary(document)
                print(f"{row['name']}  [{row['status']}]  "
                      f"model={row['modelID']}  "
                      f"concepts={'+'.join(row['concepts'])}  "
                      f"conditions={row['conditionCount']}")
                listed.append(row)
            except Exception as exc:   # noqa: BLE001 — one bad manifest must
                # not hide the rest of the workspace.
                print(f"{plain}: unreadable ({exc})")
                listed.append({"name": plain, "unreadable": str(exc)})
        if not listed:
            print("no experiments")
        return CLIResult(
            message="no experiments" if not listed
                    else f"{len(listed)} experiment(s)",
            payload={"count": len(listed), "experiments": listed})

    _require(args, 1, spec)
    name = args[0]

    if verb == "create":
        model = invocation.one("--model")
        if not model:
            raise ClientRefusal(
                code=USAGE_CODE, reason=f"usage: {synopsis(spec)}",
                repair_action="name the model the study measures: --model "
                              "<hf-id>")
        document = store.create(
            name, model_id=model, revision=invocation.one("--revision"),
            description=invocation.one("--description") or "")
        revision = document.get("modelRevision")
        line = (f"created draft {document['name']!r} "
                f"(model {document['modelID']}"
                + (f" @ {revision[:12]}…" if revision else "") + ")")
        print(line)
        return CLIResult(
            message=line, changed=True,
            payload={
                "name": document["name"], "status": document["status"],
                "modelID": document["modelID"],
                # FULL revision: the human line elides it, a document must not.
                "modelRevision": revision,
                "path": os.path.join(experiments_directory(),
                                     document["name"]),
            },
            next_action=envelope.next_action(
                f"experiment attach {document['name']} <concept>"))

    if verb == "attach":
        concepts = args[1:]
        artifact = invocation.one("--artifact")
        method = invocation.one("--method") or (
            "pinnedArtifact" if artifact else "meanDifference")
        if not concepts:
            raise ClientRefusal(
                code=USAGE_CODE, reason=f"usage: {synopsis(spec)}",
                repair_action="name at least one concept to pin")
        pool = invocation.one("--pool-from")
        corpus = [c.strip() for c in (invocation.one("--corpus") or "").split(",")
                  if c.strip()]
        # HOW the stimulus reaches the model, declared at attach. Parsed here
        # so a malformed declaration is a `usage` refusal naming the flag —
        # the store's own ExtractionRenderingError would land as a generic
        # authoring refusal and never name what to retype.
        rendering = invocation.one("--extraction-rendering")
        if rendering is not None:
            from .steering.extraction_rendering import (
                ExtractionRenderingError, parse_declaration)
            try:
                parse_declaration(rendering)
            except ExtractionRenderingError as exc:
                reason = str(exc)
                head, _, repair = reason.partition(" — repair: ")
                raise ClientRefusal(
                    code=USAGE_CODE, reason=head or reason,
                    repair_action=repair or (
                        'declare {"mode": "raw"} or {"mode": "chatTemplate"}')
                ) from exc
        # WHERE in the stimulus the residual stream is read, declared at
        # attach. Parsed here for the same reason the rendering is: a label
        # this engine does not know must be a `usage` refusal naming the flag
        # and the vocabulary, not a generic authoring refusal that names
        # neither. The store re-runs every rule (one definition) — this is the
        # translation, not a second parser.
        reading = invocation.one("--reading-position")
        if reading is not None:
            from .steering.reading_position import (ReadingPositionError,
                                                    declaration_conflict)
            from .steering.reading_position import \
                parse_declaration as parse_reading
            conflict = declaration_conflict(
                reading, int(pool) if pool is not None else None)
            if conflict:
                head, _, repair = conflict.partition(" — repair: ")
                raise ClientRefusal(code=USAGE_CODE, reason=head,
                                    repair_action=repair)
            try:
                parse_reading(reading)
            except ReadingPositionError as exc:
                reason = str(exc)
                head, _, repair = reason.partition(" — repair: ")
                raise ClientRefusal(
                    code=USAGE_CODE, reason=head or reason,
                    repair_action=repair or "name a reading position") from exc
        document = store.attach(
            name, list(concepts), method=method,
            pool_from_token=int(pool) if pool is not None else None,
            corpus_concepts=corpus or None,
            reference=invocation.one("--reference"),
            vector_artifact=artifact,
            source_concept=invocation.one("--source-concept"),
            eval_run=invocation.one("--eval-run"),
            extraction_rendering=rendering,
            reading_position=reading)
        pinned = [{"concept": c.get("name"),
                   "stimulusSetHash": c.get("stimulusSetHash"),
                   "method": (c.get("options") or {}).get("method")}
                  for c in document.get("concepts") or []
                  if c.get("name") in set(concepts)]
        for entry in pinned:
            digest = entry["stimulusSetHash"] or ""
            print(f"pinned {entry['concept']} @ {digest[:12]}… "
                  f"({entry['method']})")
        # Said now, not first by a later command: this study type will not
        # use what was just pinned. Advice only.
        unused = store.concept_not_used_advisory(
            document, [entry["concept"] for entry in pinned])
        if unused:
            print(f"advisory: {unused}")
        return CLIResult(
            state="okWithAdvisories" if unused else "ready",
            advisories=([envelope.advisory("conceptNotUsedByStudyType", unused)]
                        if unused else []),
            message=f"pinned {len(pinned)} concept(s) into {name!r}",
            changed=True,
            payload={"experiment": name, "pinned": pinned,
                     "conceptCount": len(document.get("concepts") or [])},
            next_action=envelope.next_action(
                f"experiment declare-condition {name} <condition> "
                "--slots <concept>:<layer>:<alpha> --alpha-units norm|raw"))

    if verb == "detach":
        concepts = args[1:]
        if not concepts:
            raise ClientRefusal(
                code=USAGE_CODE, reason=f"usage: {synopsis(spec)}",
                repair_action="name at least one pinned concept to remove")
        # Every refusal is the STORE's (one definition, both engines): a
        # not-pinned concept and a concept some declaration still reads are
        # typed lifecycle refusals there, and `_typed_envelope_for_exception`
        # already carries a gate id out as `error.code` + `error.gate`.
        document = store.detach(name, list(concepts))
        remaining = len(document.get("concepts") or [])
        for concept in concepts:
            print(f"detached {concept} from {name!r}")
        return CLIResult(
            message=(f"detached {len(concepts)} concept(s) from {name!r} "
                     f"({remaining} remaining)"),
            changed=True,
            payload={"experiment": name, "detached": list(concepts),
                     "conceptCount": remaining},
            next_action=envelope.next_action(f"experiment verify {name}"))

    if verb == "set-sweep-grid":
        # Shape only here; every RULE (range, sign, ascent, the model's depth)
        # is the store's, so the CLI, the HTTP route and the Mac verb refuse
        # on one definition. An unparseable entry still refuses HERE: dropping
        # it would silently shrink the grid, and a four-cell sweep reported as
        # the five-cell one that was asked for is the quiet loss this surface
        # exists to prevent.
        def _axis(flag: str, cast, example: str):
            raw = invocation.one(flag)
            if raw is None:
                return None
            parts = [p.strip() for p in raw.split(",") if p.strip()]
            if not parts:
                raise ClientRefusal(
                    code=USAGE_CODE,
                    reason=f"{flag} is empty — an axis names at least one "
                           "value",
                    repair_action=(f"{PROGRAM} experiment set-sweep-grid "
                                   f"{name} {flag} {example}"))
            values = []
            for part in parts:
                try:
                    values.append(cast(part))
                except ValueError:
                    raise ClientRefusal(
                        code=USAGE_CODE,
                        reason=(f"{flag} expects comma-separated "
                                + ("whole block indices"
                                   if cast is int else "numbers")
                                + f" — got {part!r}"),
                        repair_action=(f"{PROGRAM} experiment set-sweep-grid "
                                       f"{name} {flag} {example}")) from None
            return values

        fractions = _axis("--layer-fractions", float, "0.5,0.7,0.85")
        absolute = _axis("--layers", int, "13,18,22")
        ladder = _axis("--alphas", float, "0.05,0.08,0.1,0.13")
        budget_raw = invocation.one("--max-tokens")
        dev = invocation.one("--dev-prompts")
        battery = invocation.one("--battery")
        if fractions is not None and absolute is not None:
            raise ClientRefusal(
                code=USAGE_CODE,
                reason=("--layer-fractions and --layers are two spellings of "
                        "ONE axis — declaring both leaves no way to say which "
                        "the grid is"),
                repair_action=(f"{PROGRAM} experiment set-sweep-grid {name} "
                               "--layer-fractions 0.5,0.7,0.85  (portable "
                               "across models), or --layers 13,18,22  (this "
                               "model's own block indices)"))
        if all(v is None for v in (fractions, absolute, ladder, budget_raw,
                                   dev, battery)):
            raise ClientRefusal(
                code=USAGE_CODE,
                reason=("set-sweep-grid needs at least one axis or input to "
                        "set — it edits the grid a draft has rather than "
                        "restating the whole block, so a call with no flags "
                        "would write nothing and report a change"),
                repair_action=f"usage: {synopsis(spec)}")
        budget = None
        if budget_raw is not None:
            try:
                budget = int(budget_raw)
            except ValueError:
                raise ClientRefusal(
                    code=USAGE_CODE,
                    reason=("--max-tokens must be a whole number of tokens — "
                            f"got {budget_raw!r}"),
                    repair_action=(f"{PROGRAM} experiment set-sweep-grid "
                                   f"{name} --max-tokens 80")) from None
        document = store.set_sweep_grid(
            name, layer_fractions=fractions, layers=absolute, alphas=ladder,
            dev_prompts_file=dev, battery_file=battery, max_tokens=budget)
        report = document.get("_sweepGrid") or {}
        block = document.get("sweep") or {}
        cells = len(block.get("layerFractions") or []) \
            * len(block.get("alphas") or [])
        depth = report.get("layerCount")
        resolved = report.get("resolvedLayers") or []
        collapsed = int(report.get("collapsedFractions") or 0)
        line = (f"declared the sweep grid on {name!r}: "
                f"{len(block.get('layerFractions') or [])} depth(s) × "
                f"{len(block.get('alphas') or [])} alpha(s) = {cells} cell(s)"
                + (f" — layers {', '.join(str(x) for x in resolved)} "
                   f"of {depth}" if depth
                   else " — layer indices unknown until something is "
                        "extracted for this model")
                + (f" ({collapsed} depth(s) collapsed onto a layer already in "
                   "the grid — widen the spacing if that was not the intent)"
                   if collapsed else ""))
        print(line)
        return CLIResult(
            message=line, changed=True,
            payload={
                "experiment": name,
                "layerFractions": block.get("layerFractions"),
                "alphas": block.get("alphas"),
                "alphaUnits": "residualNorm",
                "cellCount": cells,
                "collapsedFractions": collapsed,
                # Stated, never guessed: an absent depth is a fact about this
                # workspace, and a caller must be able to tell "no layers"
                # from "not resolvable yet".
                "layerCount": depth,
                "resolvedLayers": resolved if depth else None,
                "devPromptsFile": block.get("devPromptsFile"),
                "batteryFile": block.get("batteryFile"),
                "maxTokens": block.get("maxTokens"),
                "declaredAbsoluteLayers": bool(
                    report.get("declaredAbsoluteLayers")),
            },
            # `experiment verify` rather than a pointer at the selection
            # criterion: `sweep.selection` is NOT reachable from this client
            # (`set_protocol`'s allowed-key set does not carry `sweep`), and a
            # nextAction naming a call that would write nothing is worse than
            # none. Declaring the criterion is Mac-authority, and
            # `cli_envelope.MAC_AUTHORITY_VERBS` is where an agent reads that.
            next_action=envelope.next_action(f"experiment verify {name}"))

    if verb == "declare-condition":
        _require(args, 2, spec)
        condition_name = args[1].strip()
        baseline = invocation.has("--baseline")
        slot_spec = invocation.one("--slots")
        if baseline and slot_spec is not None:
            raise ClientRefusal(
                code=USAGE_CODE,
                reason=("--baseline and --slots are exclusive — a baseline "
                        "arm is the condition with NO slots"),
                repair_action="drop one of --baseline / --slots")
        if not baseline and slot_spec is None:
            raise ClientRefusal(
                code=USAGE_CODE,
                reason=("declare-condition needs --slots "
                        "<concept>:<layer>:<alpha>[,…], or --baseline for an "
                        "explicit no-intervention arm"),
                repair_action=f"{PROGRAM} {synopsis(spec)}")
        condition: dict = {"name": condition_name,
                           "slots": _parse_slots(slot_spec or "")}
        band = invocation.one("--band-width")
        if band is not None:
            try:
                width = int(band)
            except ValueError:
                width = 0
            if width < 1:
                raise ClientRefusal(
                    code=USAGE_CODE,
                    reason=f"--band-width expects an integer ≥ 1 — got {band!r}",
                    repair_action="--band-width 1 (the single-layer default)")
            condition["bandWidth"] = width
        # ABSENT, not defaulted, when the flag was not given: the engine owns
        # that refusal and its text is a cross-engine twin literal. A
        # baseline is the one exception: it carries no α, so both clients
        # stamp the same value for it — norm, the project convention
        # (2026-10-20; twin: the Mac's `declare-condition`).
        units = _alpha_in_norm_units(invocation)
        if units is None and baseline:
            units = True
        if units is not None:
            condition["alphaInNormUnits"] = units
        document = store.declare_condition(name, condition)
        entry = next((c for c in document.get("conditions") or []
                      if c.get("name") == condition_name), {})
        line = (f"declared {condition_name!r} on {name!r} "
                f"({len(entry.get('slots') or [])} slot(s), α in "
                f"{'norm' if entry.get('alphaInNormUnits') else 'raw'} units)")
        print(line)
        return CLIResult(
            message=line, changed=True,
            payload={"experiment": name, "condition": entry,
                     "conditionCount": len(document.get("conditions") or [])})

    if verb == "remove-condition":
        _require(args, 2, spec)
        document = store.remove_condition(name, args[1])
        line = f"removed {args[1]!r} from {name!r}"
        print(line)
        return CLIResult(
            message=line, changed=True,
            payload={"experiment": name, "removed": args[1],
                     "conditionCount": len(document.get("conditions") or [])})

    if verb == "set-protocol":
        fields: dict = {}
        for assignment in invocation.all("--set"):
            key, sep, raw = assignment.partition("=")
            if not sep or not key.strip():
                raise ClientRefusal(
                    code=USAGE_CODE,
                    reason=f"--set expects <key>=<json> — got {assignment!r}",
                    repair_action='--set temperature=0.7 --set '
                                  'seeds=[0,1,2] --set '
                                  'taskDescription=\'"answer the item"\'')
            try:
                fields[key.strip()] = json.loads(raw)
            except json.JSONDecodeError:
                # A bare word is the commonest spelling of a string value and
                # refusing it would be pedantry, not safety.
                fields[key.strip()] = raw
        # A key outside the vocabulary refuses BEFORE the store is touched —
        # at 64, the shape `set-instruments` gives an out-of-vocabulary
        # instrument on the Mac. The store refuses the same keys itself
        # (`set_protocol` is shared with the HTTP route); this earlier check
        # exists so the client's refusal is a malformed invocation, not an
        # authoring rule, because that is what a typo'd flag value is.
        unknown = sorted(k for k in fields if k not in store.PROTOCOL_FIELDS)
        if unknown:
            named = ", ".join(f"'{k}'" for k in unknown)
            raise ClientRefusal(
                code=USAGE_CODE,
                reason=(f"unknown protocol field(s) {named} — known: "
                        + ", ".join(store.PROTOCOL_FIELDS)),
                repair_action=(f"{PROGRAM} experiment set-protocol {name} "
                               "--set <key>=<json> with keys from the "
                               "declared vocabulary; nothing was written"))
        document = store.set_protocol(name, fields)
        applied = sorted(fields)
        line = f"set {len(applied)} protocol field(s) on {name!r}"
        print(line)
        # The capability record's non-blocking notes on what was just
        # declared — an effort level ASSUMED from the model id because no
        # probed record exists, for one — said at the write, not at the run.
        advisories = []
        from .cli_envelope import advisory as _advisory
        if "reasoningEffort" in fields or "systemPrompt" in fields:
            for note in store.capability_advisories(document):
                sys.stderr.write(f"ADVISORY: {note}\n")
                advisories.append(_advisory("modelCapabilities", note))
        # A seed setting the run will not read, said where it was written.
        # Swift twin: `set-sampling`'s advisories.
        if any(key in fields for key in (
                "temperature", "samplesPerItem", "seedPolicy", "seeds",
                "outcomeInstruments")):
            from .experiment import sampling as _sampling
            for note in _sampling.unused_seed_settings(
                    document.get("temperature", 0.0),
                    document.get("samplesPerItem", 1),
                    document.get("seedPolicy"),
                    document.get("seeds") or [0],
                    study_kind=document.get("studyKind"),
                    instruments=document.get("outcomeInstruments")):
                sys.stderr.write(f"ADVISORY: {note}\n")
                advisories.append(_advisory("seedSettingNotUsed", note))
            # A sampling value the instruments never read, said where it was
            # written. Swift twin: `set-sampling`'s and `set-instruments`'.
            from .experiment import execution_plan as _plan
            inert = _plan.inert_sampling_advisory(
                document.get("outcomeInstruments"),
                document.get("temperature", 0.0),
                document.get("samplesPerItem", 1))
            if inert:
                sys.stderr.write(f"ADVISORY: {inert}\n")
                advisories.append(_advisory("choiceItemsWithoutInstrument",
                                            inert))
        return CLIResult(
            message=line, changed=bool(applied),
            state="okWithAdvisories" if advisories else "ready",
            advisories=advisories,
            payload={"experiment": name, "applied": applied})

    if verb == "set-system-prompt":
        # One value positional, and `""` is the CLEAR — so the arity check is
        # `2` and not "at least one non-empty argument", exactly as the two
        # measurement declarations below.
        _require(args, 2, spec)
        document = store.set_system_prompt(name, args[1])
        frame = document.get("systemPrompt")
        # WHAT THE MODEL WILL SEE, not merely that a field moved: the delivery
        # route is family-dependent and is the thing a researcher arming a
        # persona actually needs to know. Read from the renderer's own family
        # predicate (`prompt_render._is_gemma`), so the echo and the run
        # cannot name different routes. Swift twin: the same branch on
        # `PromptRendering.isGemma`.
        #
        # promptMode comes FIRST (external review round 12, finding 5): a
        # rawCompletion study renders no chat template at all, so there is no
        # system TURN to be had on any family — `render()` prepends the frame
        # to the raw prompt (`system + "\n\n" + prompt`). The echo used to
        # derive delivery from the family alone and reported `systemTurn` for
        # a Qwen rawCompletion study, which named a route the run never took.
        # Execution was always right; only this sentence lied. Swift twin:
        # the same three-way branch in `ExperimentCLIRunner`.
        from .experiment import model_capabilities as _mc, prompt_render
        delivery = prompt_render.system_prompt_delivery(
            document.get("modelID") or "",
            document.get("promptMode") or prompt_render.CHAT_ASSISTANT,
            _mc.resolve(document.get("modelID") or "",
                        document.get("modelRevision")))
        if frame:
            line = (f"declared a system prompt on {name!r} — {len(frame)} "
                    "character(s), delivered as "
                    + ("a prepend to the raw prompt (this study renders "
                       "rawCompletion — no chat template, so no system turn "
                       "on any family)" if delivery == "promptPrepend"
                       else "a system turn" if delivery == "systemTurn"
                       else "a prepend to the first user turn (this model "
                            "family has no system role)"))
        else:
            line = (f"cleared the system prompt on {name!r} — arms run under "
                    "their own persona alone, or under none")
        print(line)
        # The ONE path on which a declared frame does not reach the model: a
        # pinned item whose transcript opens with its own system turn replaces
        # it for that item. Said HERE, at the moment the frame is declared,
        # rather than left for a reader of the records to notice.
        advisories = []
        replaced, total = ((0, 0) if not frame
                           else store.transcript_system_turn_count(document))
        if replaced > 0:
            detail = store.system_prompt_not_applied_detail(
                replaced, total, document.get("taskPromptsFile") or "")
            sys.stderr.write(f"ADVISORY: {detail}\n")
            from .cli_envelope import advisory as _advisory
            advisories.append(_advisory("systemPromptNotApplied", detail))
        from .experiment import system_prompt as system_prompt_mod
        # FLAT echo keys matching the Swift verb's result shape exactly, so an
        # agent reads the same fields after either spelling.
        return CLIResult(
            message=line, changed=True,
            state="okWithAdvisories" if advisories else "ready",
            advisories=advisories,
            payload={
                "experiment": name,
                # The frame AS STORED (trimmed, absent-when-empty).
                "systemPrompt": frame,
                # DERIVED here and never typed: the `composition.study` hash
                # every record of this study will stamp beside its effective
                # `systemPromptHash`. Named for the LEVEL, not for the
                # record's key, so the two are not confused.
                "studyFrameHash": system_prompt_mod.text_hash(frame),
                "delivery": delivery,
                "itemsWithOwnSystemTurn": replaced,
            })

    if verb == "set-jlens-readout":
        _require(args, 2, spec)
        return _set_jlens_readout(invocation, name, args[1])

    if verb == "set-prompt-reading":
        return _set_prompt_reading(invocation, name)

    if verb in ("set-parser", "set-instrument-scope"):
        # Both take exactly one value positional, and both accept `""` as the
        # CLEAR — which is why the arity check is `2` and not "at least one
        # non-empty argument": an empty string is a legal value here, and the
        # clear is the affordance a stale declaration is removed with.
        _require(args, 2, spec)
        value = args[1]
        # The store owns every rule and every sentence (one definition, both
        # engines). The only translation is the CLASSIFICATION: an
        # out-of-vocabulary value is a MALFORMED invocation (64), the shape
        # the Swift twins throw `ExperimentError.malformed` for, while the
        # store's other refusals stay authoring refusals at 65. Doing it here
        # rather than in `_typed_envelope_for_exception` keeps the mapping
        # beside the verbs it describes.
        try:
            if verb == "set-parser":
                document = store.set_numeric_parser(name, value)
            else:
                formats = [f.strip() for f in value.split(",") if f.strip()]
                document = store.declare_outcome_instrument_scope(
                    name, formats)
        except store.MeasurementDeclarationError as exc:
            raise ClientRefusal(
                code=USAGE_CODE, state="blocked", reason=str(exc),
                repair_action=exc.repair_action) from exc
        if verb == "set-parser":
            declared = document.get("numericParser")
            digest = document.get("parserRegistryHash") or ""
            line = (f"declared parser {declared!r} on {name!r} "
                    f"(registry @ {digest[:12]}…)" if declared
                    else f"cleared the parser declaration on {name!r}")
            print(line)
            # FLAT echo keys matching the Swift verb's result shape exactly
            # (Tests/Fixtures/cli-envelopes/experiment-set-parser.json), so
            # an agent reads the same fields after either spelling. The kind
            # is read back from the registry the write just pinned, so the
            # echo says what the study will actually parse WITH.
            from .experiment import parser_registry
            kind = None
            if declared:
                try:
                    kind = parser_registry.parser_spec(declared).get("kind")
                except parser_registry.ParserRegistryError:
                    kind = None
            return CLIResult(
                message=line, changed=True,
                payload={"experiment": name,
                         "numericParser": declared,
                         "parserKind": kind,
                         # The pin is REPORTED, never accepted: a caller reads
                         # which registry bytes this study preregistered.
                         "parserRegistryHash":
                             document.get("parserRegistryHash"),
                         "registryFile": parser_registry.REGISTRY_FILE})
        scope = document.get("outcomeInstrumentScope")
        line = (f"declared the instrument scope on {name!r}: "
                f"{', '.join(scope.get('responseFormats') or [])} — "
                f"{scope.get('itemCount')} item(s) @ "
                f"{(scope.get('itemIDsHash') or '')[:12]}…" if scope
                else f"cleared the instrument scope on {name!r}")
        print(line)
        # FLAT echo keys, matching the Swift verb's result shape exactly
        # (Tests/Fixtures/cli-envelopes/experiment-set-instrument-scope.json):
        # an agent that reads result.responseFormats after running either
        # spelling must find it — a nested block here would be the same
        # two-speakers trap as result.response, one verb over.
        return CLIResult(
            message=line, changed=True,
            payload={
                "experiment": name,
                "responseFormats": (scope or {}).get("responseFormats") or [],
                "itemCount": (scope or {}).get("itemCount") or 0,
                "itemIDsHash": (scope or {}).get("itemIDsHash"),
            })

    if verb == "set-evaluation-sampling":
        # `<name> <n> <seed>` declares; `<name> ""` clears. The arity is 2,
        # not 3, for the same reason the two verbs above check 2 and not "one
        # non-empty argument": the empty string is a legal value here and the
        # clear is the affordance a superseded design is removed with. Both
        # halves or neither still applies INSIDE the declaration, and the
        # store's refusal owns that sentence.
        _require(args, 2, spec)
        size = args[1]
        seed = args[2] if len(args) > 2 else ""
        try:
            document = store.declare_evaluation_sampling(
                name, size, seed, program=PROGRAM)
        except store.MeasurementDeclarationError as exc:
            raise ClientRefusal(
                code=USAGE_CODE, state="blocked", reason=str(exc),
                repair_action=exc.repair_action) from exc
        from .experiment import evaluate_subsample
        design = document.get(evaluate_subsample.DECLARATION_KEY)
        line = (f"declared the evaluation sampling design on {name!r}: "
                f"{design['samplePerCondition']} record(s) per condition at "
                f"seed {design['sampleSeed']}" if design
                else f"cleared the evaluation sampling design on {name!r}")
        print(line)
        # FLAT echo keys matching the Swift verb's result shape exactly, so an
        # agent reads the same fields after either spelling. `rule` is echoed
        # in FULL: it is the derivation a reader recomputes the membership
        # from, and a truncated one certifies nothing.
        return CLIResult(
            message=line, changed=True,
            payload={
                "experiment": name,
                "samplePerCondition": (design or {}).get("samplePerCondition"),
                "sampleSeed": (design or {}).get("sampleSeed"),
                "rule": (design or {}).get("rule"),
            })

    if verb == "set-primary-outcome":
        # `<name> <outcome>` declares; `<name> ""` clears. The store owns the
        # rule and the sentence; the only translation here is the
        # classification, exactly as for the declarations above: an outcome
        # the study cannot produce is a value outside this study's
        # vocabulary, so it answers `blocked` (64) with the list to retype.
        _require(args, 2, spec)
        try:
            document = store.set_primary_outcome(
                name, args[1], program=PROGRAM)
        except store.MeasurementDeclarationError as exc:
            raise ClientRefusal(
                code=USAGE_CODE, state="blocked", reason=str(exc),
                repair_action=exc.repair_action) from exc
        from .experiment import headline_outcome
        declared = document.get(headline_outcome.MANIFEST_KEY)
        line = (f"declared the primary outcome of {name!r}: {declared}. "
                "Every results summary of this study will lead with it."
                if declared
                else f"cleared the primary outcome of {name!r}. Results "
                     "summaries will lead by the default order.")
        print(line)
        # FLAT echo keys matching the Swift verb's result shape exactly, so an
        # agent reads the same fields after either spelling.
        return CLIResult(
            message=line, changed=True,
            payload={
                "experiment": name,
                "primaryOutcome": declared,
                "plain": (headline_outcome.plain_phrase(declared)
                          if declared else None),
                "producibleOutcomes": headline_outcome.producible(document),
            })

    if verb == "pin-revision":
        _require(args, 2, spec)
        from .experiment import manifest_declaration_policy
        before = store.load_raw(name).get("modelRevision")
        document = store.set_model_revision(name, args[1])
        pinned = document.get("modelRevision")
        if pinned is None:
            line = f"{name!r} pins no model revision"
        else:
            line = f"{name!r} pins model revision {pinned}"
            if not manifest_declaration_policy.is_commit_like(pinned):
                line += ("  (a branch or tag, which freeze refuses: name the "
                         "commit before freezing)")
        if before and before != pinned:
            line += f"; it was {before}"
        print(line)
        return CLIResult(
            message=line, changed=before != pinned,
            payload={"experiment": name, "modelRevision": pinned,
                     "previousModelRevision": before})

    if verb == "set-style-taxonomy":
        _require(args, 2, spec)
        document = store.pin_reasoning_style_taxonomy(name, args[1])
        line = (f"pinned taxonomy {args[1]} @ "
                f"{(document.get('reasoningStyleTaxonomyHash') or '')[:12]}…")
        print(line)
        return CLIResult(
            message=line, changed=True,
            payload={"experiment": name,
                     "reasoningStyleTaxonomyPath":
                         document.get("reasoningStyleTaxonomyPath"),
                     "reasoningStyleTaxonomyHash":
                         document.get("reasoningStyleTaxonomyHash")})

    if verb == "pin-sae-candidates":
        _require(args, 2, spec)
        document = store.pin_sae_candidates(name, args[1])
        block = document.get("saeCandidates") or {}
        line = f"pinned SAE candidates {block.get('path')} @ " \
               f"{(block.get('hash') or '')[:12]}…"
        print(line)
        return CLIResult(message=line, changed=True,
                         payload={"experiment": name,
                                  "saeCandidates": block})

    if verb == "duplicate":
        _require(args, 2, spec)
        document = store.duplicate(name, args[1])
        line = f"created draft {document['name']!r} from {name!r}"
        print(line)
        return CLIResult(
            message=line, changed=True,
            payload={"name": document["name"], "source": name,
                     "status": document.get("status")})

    if verb == "verify":
        manifest = Manifest.load(name)
        violations = manifest.verify(None)
        if not violations:
            print("OK — all pinned inputs verified")
            # What the model's capability record says without blocking —
            # for a FROZEN study, the template-derived rules it was not
            # frozen under (an effort level the probed template ignores).
            from .cli_envelope import advisory as _advisory
            advisories = []
            for note in manifest.capability_advisories(None):
                sys.stderr.write(f"ADVISORY: {note}\n")
                advisories.append(_advisory("modelCapabilities", note))
            # Something the study declares that the workspace's chosen
            # compute cannot run: said now, while designing, and never a
            # refusal. Swift twin: the Mac `experiment verify`.
            from .experiment import compute_limits, paths as _paths
            for note in compute_limits.client_advisories(
                    manifest.raw, _paths.project_root(), program=PROGRAM):
                sys.stderr.write(f"ADVISORY: {note}\n")
                advisories.append(_advisory("computeCannotRun", note))
            # A declared seed setting the run will not read (seedPolicy
            # derivedSHA256 at temperature 0, or beside a seed list it sets
            # aside; or a readout-only study's seed list). Swift twin: the
            # Mac `experiment verify`.
            from .experiment import sampling as _sampling
            for note in _sampling.manifest_unused_seed_settings(manifest):
                sys.stderr.write(f"ADVISORY: {note}\n")
                advisories.append(_advisory("seedSettingNotUsed", note))
            # A sampling value the study's instruments never read (a
            # readout-only study's temperature or samplesPerItem): said here,
            # never refused. Swift twin: the Mac `experiment verify`.
            from .experiment import execution_plan as _plan
            inert = _plan.inert_sampling_advisory(
                manifest.outcome_instruments, manifest.temperature,
                manifest.samples_per_item)
            if inert:
                sys.stderr.write(f"ADVISORY: {inert}\n")
                advisories.append(_advisory("choiceItemsWithoutInstrument",
                                            inert))
            # A study frozen under an older release that a rule added since
            # refuses when it is submitted or run (public issue #9): it
            # verifies, so its runs stay readable, and the reader learns here.
            frozen_note = _sampling.frozen_greedy_seed_list_advisory(manifest)
            if frozen_note:
                sys.stderr.write(f"ADVISORY: {frozen_note}\n")
                advisories.append(_advisory("refusedWhenRun", frozen_note))
            # …and the agent-arm rules (public issues #16, #17), the same way.
            from .experiment import agent_identity as _agent_identity
            arm_note = _agent_identity.frozen_arm_problems_advisory(manifest, None)
            if arm_note:
                sys.stderr.write(f"ADVISORY: {arm_note}\n")
                advisories.append(_advisory("refusedWhenRun", arm_note))
            # …and a condition's steering slot outside its vector, the same way.
            from .experiment import condition_slot_layers as _slot_layers
            slot_note = _slot_layers.frozen_advisory(manifest, None)
            if slot_note:
                sys.stderr.write(f"ADVISORY: {slot_note}\n")
                advisories.append(_advisory("refusedWhenRun", slot_note))
            # An agent revision the spelling cannot check is said, not refused.
            for note in _agent_identity.manifest_arm_notes(manifest):
                sys.stderr.write(f"ADVISORY: {note}\n")
                advisories.append(_advisory("agentRevisionNotChecked", note))
            # An agent in raw completion that declares a thinking level runs
            # as plain on, and its records say on: said, not refused. Swift
            # twin: the Mac `experiment verify`.
            for note in _agent_identity.manifest_raw_completion_level_notes(manifest, None):
                sys.stderr.write(f"ADVISORY: {note}\n")
                advisories.append(_advisory("agentLevelRunsAsOn", note))
            # A study that measures the baseline agent alone verifies, and
            # says what it is. Swift twin: the Mac `experiment verify`.
            from .experiment import manifest as _manifest_module
            if _manifest_module.baseline_only_study(manifest.raw):
                note = _manifest_module.BASELINE_ONLY_STUDY_ADVISORY
                sys.stderr.write(f"ADVISORY: {note}\n")
                advisories.append(_advisory("baselineOnlyStudy", note))
            # A panel seat whose declared temperature is the study's: the
            # declaration changes nothing (issue #15). Swift twin: the Mac
            # `experiment verify`.
            from .experiment import multi_agent as _multi_agent
            for note in _multi_agent.study_seat_temperature_advisories(
                    manifest, _paths.project_root()):
                sys.stderr.write(f"ADVISORY: {note}\n")
                advisories.append(_advisory("seatTemperatureChangesNothing", note))
            # A draft condition that rests on a sweep recommendation the
            # answer rules hold back (freeze refuses it), or whose sweep
            # could not be checked. Swift twin: the Mac `experiment verify`.
            # …or whose concept's recipe has changed since its sweep.
            from .experiment import recipe_since_sweep as _since
            here = _paths.project_root()
            for code, note in _since.verify_advisories(
                    manifest.name, manifest.raw, here):
                sys.stderr.write(f"ADVISORY: {note}\n")
                advisories.append(_advisory(code, note))
            return CLIResult(
                message="OK — all pinned inputs verified",
                state="okWithAdvisories" if advisories else "ready",
                advisories=advisories,
                payload={"experiment": manifest.name,
                         "status": manifest.status,
                         "verified": True, "violations": [],
                         "experimentHash": manifest.content_hash()})
        for violation in violations:
            print(f"VIOLATION: {violation}")
        # `pinDrift` only when a pinned file's bytes changed, went missing, or
        # appeared. A draft with nothing attached, and a declaration that
        # contradicts itself, used to arrive under the same code with a repair
        # about restoring files that never changed.
        from .experiment import lifecycle_gates, verification_refusal
        gate = verification_refusal.gate(violations)
        if gate == lifecycle_gates.PIN_DRIFT:
            message = (f"{len(violations)} pinned input(s) of "
                       f"{manifest.name!r} no longer match their hashes")
        elif gate == lifecycle_gates.EMPTY_STUDY:
            message = verification_refusal.empty_reason(manifest.name,
                                                        violations)
        else:
            message = (f"{len(violations)} problem(s) in the declared "
                       f"settings of {manifest.name!r} (each is listed in "
                       "result.violations)")
        return CLIResult(
            state="refused", code=gate, gate=gate, message=message,
            repair_action=verification_refusal.repair(
                manifest.name, violations, program=PROGRAM),
            payload={"experiment": manifest.name, "status": manifest.status,
                     "verified": False, "violations": list(violations)})

    if verb == "freeze":
        from .cli_envelope import advisory
        forced = invocation.has("--force")
        # `cached_revision=None`: resolving a revision out of a local HF cache
        # is an ENGINE capability (it needs huggingface_hub and a populated
        # cache). The client pins the revision explicitly instead
        # (`experiment create --revision`, `experiment pin-revision`), and the
        # freeze gate refuses when nothing is pinned — which is the honest
        # answer here, not a silent guess about somebody else's cache.
        frozen = store.freeze(name, force=forced, cached_revision=None)
        line = (f"froze {frozen['name']!r} @ "
                f"{(frozen.get('freezeHash') or '')[:12]}…"
                + (" (FORCED — gates skipped: "
                   + (", ".join(frozen.get("forcedGatesSkipped") or [])
                      or "none") + ")" if forced else ""))
        print(line)
        payload = {
            "name": frozen.get("name"), "status": frozen.get("status"),
            "freezeHash": frozen.get("freezeHash"),
            "modelID": frozen.get("modelID"),
            "modelRevision": frozen.get("modelRevision"),
            "gitCommit": frozen.get("gitCommit"),
            "frozenAt": frozen.get("frozenAt"),
            "frozenBy": frozen.get("frozenBy"),
            "forced": bool(frozen.get("freezeForced")),
        }
        advisories = []
        skipped = list(frozen.get("forcedGatesSkipped") or [])
        if skipped:
            payload["forcedGatesSkipped"] = skipped
            for gate in skipped:
                advisories.append(advisory(
                    "freezeGateSkipped",
                    f"gate '{gate}' would have failed and was skipped by "
                    "--force; the frozen study records this permanently in "
                    "freezeForced and forcedGatesSkipped"))
        # A condition the capability battery could not be applied to (its
        # agent carries an intervention policy): the freeze is clean and NOT
        # forced, and the envelope says in plain words what the frozen study
        # therefore lacks. Non-blocking, like every advisory.
        from .experiment import freeze_policy
        not_applied = list(
            frozen.get(freeze_policy.BATTERY_NOT_APPLIED_KEY) or [])
        if not_applied:
            payload[freeze_policy.BATTERY_NOT_APPLIED_KEY] = not_applied
            for entry in not_applied:
                advisories.append(advisory(
                    "capabilityControlNotApplied",
                    freeze_policy.battery_not_applied_sentence(
                        str(entry.get("condition")), str(entry.get("reason")))))
        # A study that measures the baseline agent alone froze with no
        # validation or battery evidence asked of it, because it steers
        # nothing; the envelope says what the frozen design measures. Swift
        # twin: the Mac `experiment freeze`.
        from .experiment import manifest as _manifest_module
        if _manifest_module.baseline_only_study(frozen):
            note = _manifest_module.BASELINE_ONLY_STUDY_ADVISORY
            sys.stderr.write(f"ADVISORY: {note}\n")
            advisories.append(advisory("baselineOnlyStudy", note))
        # The store's non-blocking freeze advisories (cross-substrate validate
        # evidence, legacy attaches, the forced-freeze line). Loud on stderr
        # AND in the payload; they never move the state or the exit code.
        freeze_notes = store.freeze_advisories(frozen)
        for text in freeze_notes:
            sys.stderr.write(f"ADVISORY: {text}\n")
        payload["freezeAdvisories"] = freeze_notes
        return CLIResult(
            message=line, changed=True,
            state="okWithAdvisories" if advisories else "ready",
            advisories=advisories, payload=payload,
            next_action=envelope.next_action(
                f"bundle package {frozen.get('name')}",
                detail="package the frozen study for an engine to execute"))

    raise ClientRefusal(                       # pragma: no cover - unreachable
        code=USAGE_CODE, reason=f"unhandled verb {spec.label!r}",
        repair_action=f"{PROGRAM} {spec.family} {HELP_FLAG}")


# --- verbs: concept ------------------------------------------------------------


def _concept(invocation: Invocation) -> CLIResult:
    """Concept intake — exactly what ``authoring.py`` supports, no more.

    ``authoring.parse_import`` reads JSONL/CSV/plain text into ``pairs`` and
    ``texts`` and says in its own docstring that "the UI decides which side
    single texts join". This client is that decider's headless twin, so it
    ASKS (``--side``) rather than picking: a stimulus filed on the wrong pole
    inverts the direction the vector points, and nothing downstream would say
    so.
    """
    from .experiment import authoring

    spec = invocation.spec
    if spec.verb == "import-chat":
        return _concept_import_chat(invocation)
    args = invocation.positionals
    _require(args, 1, spec)
    name = args[0]
    path = invocation.one("--file")
    if not path:
        raise ClientRefusal(
            code=USAGE_CODE, reason=f"usage: {synopsis(spec)}",
            repair_action="--file <path> — the stimuli to read (JSONL pairs, "
                          "JSONL {\"text\": …}, two-column CSV, or plain "
                          "lines)")
    try:
        with open(path, encoding="utf-8") as handle:
            content = handle.read()
    except OSError as exc:
        raise FileNotFoundError(exc.errno, str(exc), path) from exc

    parsed = authoring.parse_import(content, os.path.basename(path))
    pairs, texts = parsed["pairs"], parsed["texts"]
    side = invocation.one("--side")
    if texts and side not in ("positive", "negative"):
        raise ClientRefusal(
            code=USAGE_CODE,
            reason=(f"{len(texts)} unpaired text(s) in {os.path.basename(path)}"
                    " and no --side: an unpaired stimulus has no pole, and "
                    "filing it on the wrong one inverts the direction the "
                    "vector points"),
            repair_action="--side positive | --side negative  (or supply "
                          "paired input: JSONL {\"positive\", \"negative\"} "
                          "or a two-column CSV)")

    existing = authoring.read_concept(name)
    positive = list(existing["positive"])
    negative = list(existing["negative"])
    positive.extend(p["positive"] for p in pairs)
    negative.extend(p["negative"] for p in pairs)
    if texts:
        (positive if side == "positive" else negative).extend(texts)

    info = authoring.save_concept(name, positive, negative)
    line = (f"imported {len(pairs)} pair(s) and {len(texts)} text(s) into "
            f"{name!r} ({info['positiveCount']}+{info['negativeCount']} "
            "stimuli)")
    print(line)
    return CLIResult(
        message=line, changed=bool(pairs or texts),
        payload={"concept": name,
                 "importedPairs": len(pairs), "importedTexts": len(texts),
                 "side": side,
                 "positiveCount": info["positiveCount"],
                 "negativeCount": info["negativeCount"],
                 "contentHash": info.get("contentHash"),
                 "stimulusSetHash": info.get("hash")})


def _concept_import_chat(invocation: Invocation) -> CLIResult:
    """A new concept from two row-aligned chat files — the twin of
    ``steerlab-cli concept import-chat``. Every rule, sentence, and byte lives
    in :mod:`steerlab_server.experiment.chat_concept_import`; this verb reads
    the flags and translates its refusals into the envelope."""
    from .experiment import chat_concept_import as chat

    spec = invocation.spec
    args = invocation.positionals
    positive = invocation.one("--positive")
    negative = invocation.one("--negative")
    if len(args) != 1 or not positive or not negative:
        raise ClientRefusal(
            code=USAGE_CODE, reason=f"usage: {synopsis(spec)}",
            repair_action=(f"{PROGRAM} concept import-chat <name> --positive "
                           "<chat.jsonl> --negative <chat.jsonl> "
                           "[--validation-pairs <n> --seed <n>]"))
    try:
        pairs_text = invocation.one("--validation-pairs")
        seed_text = invocation.one("--seed")
        outcome = chat.import_concept(
            args[0], positive, negative, root=invocation.workspace_root,
            validation_pairs=(chat.parse_count(pairs_text)
                              if pairs_text is not None else 0),
            seed=chat.parse_seed(seed_text) if seed_text is not None else None)
    except chat.ChatImportRefusal as refusal:
        raise ClientRefusal(code=refusal.code, reason=refusal.reason,
                            repair_action=refusal.repair_action,
                            state=refusal.state) from None
    lines = chat.summary_lines(outcome)
    for line in lines:
        print(line)
    # Never a refusal: a row hold-out that repeats extraction texts is the
    # documented rule at work, so it is said, with what to do about it.
    advisories = [envelope.advisory(code, detail)
                  for code, detail in chat.advisories(outcome)]
    return CLIResult(
        message=lines[0], changed=True,
        state="okWithAdvisories" if advisories else "ready",
        payload=chat.result_payload(outcome), advisories=advisories,
        next_action=envelope.next_action(
            f"experiment attach <name> {outcome['name']}",
            detail="pin the new concept into a draft study"))


# --- verbs: authoring ----------------------------------------------------------


def _model(invocation: Invocation) -> CLIResult:
    """The chat-template capability record — show it, or override one
    detected field with a reason. No probing here: this client holds no
    tokenizer, and a record it cannot derive it must not invent."""
    if invocation.spec.verb in ("plan", "install", "status", "cancel"):
        model_commands.validate(invocation)
        return _runner(invocation)
    from .experiment import model_capabilities as mc

    spec = invocation.spec
    verb = spec.verb
    args = invocation.positionals
    revision = invocation.one("--revision")

    if verb == "capabilities":
        _require(args, 1, spec)
        model_id = args[0]
        view = mc.resolve(model_id, revision)
        for line in view.summary_lines():
            print(line.replace("**", ""))
        for note in view.advisories:
            sys.stderr.write(f"ADVISORY: {note}\n")
        from .cli_envelope import advisory as _advisory
        advisories = [_advisory("modelCapabilities", note)
                      for note in view.advisories]
        return CLIResult(
            message=(f"{model_id}: capabilities from {view.source}"
                     + (f" ({view.path})" if view.path else "")),
            state="okWithAdvisories" if advisories else "ready",
            advisories=advisories,
            payload=_capabilities_payload(view))

    if verb == "set-capability":
        _require(args, 3, spec)
        model_id, field_name, value = args[0], args[1], args[2]
        found = mc.lookup(model_id, revision)
        if found is None or found.path is None:
            raise ClientRefusal(
                code=CAPABILITY_RECORD_MISSING_CODE, state="notFound",
                reason=(f"no capability record for {model_id}"
                        + (f" at revision {revision}" if revision else "")
                        + f" under {mc.DIRECTORY}/ — an override sits beside a "
                        "DETECTED value, so the template has to be probed first"),
                # This client has no tokenizer, so it cannot probe; an ENGINE
                # does, and its command line is named because that is the one
                # command that produces the record. No other client's verb is
                # named here: a repair is a command its reader can run.
                repair_action=(f"probe the template on an engine, which can "
                               "load the tokenizer: steerlab-server model "
                               f"capabilities {model_id} --probe on the "
                               "machine that runs the model. The record it "
                               f"writes under {mc.DIRECTORY}/ belongs in this "
                               "workspace; then re-run"))
        # The workspace `main` resolved is exported as STEERLAB_ROOT, which
        # is what every store path reads — the same tree `mc.lookup` searched.
        from .experiment import paths as _paths
        path = os.path.join(_paths.project_root(), found.path)
        record = mc.read_record(path)
        try:
            updated = mc.set_override(
                record, field_name, value, invocation.one("--reason") or "")
        except mc.RecordError as exc:
            raise ClientRefusal(
                code=USAGE_CODE, reason=str(exc),
                repair_action=(f"{PROGRAM} model set-capability {model_id} "
                               "<systemRole|thinkingSwitch|thinkOpenInPrompt> "
                               "<value> --reason <text>; \"\" as the value "
                               "clears the override"))
        written = mc.write_record(updated)
        view = mc.effective(mc.read_record(path), path=written)
        cleared = field_name not in (updated.get("overrides") or {})
        line = (f"cleared the {field_name} override on {model_id}" if cleared
                else f"overrode {field_name} on {model_id}: detected "
                     f"{(record.get('detected') or {}).get(field_name)!r} → "
                     f"{updated['overrides'][field_name]['value']!r} "
                     f"({updated['overrides'][field_name]['reason']})")
        print(line)
        return CLIResult(message=line, changed=True,
                         payload=_capabilities_payload(view))

    raise ClientRefusal(  # pragma: no cover - the parser refuses first
        code=UNKNOWN_VERB_CODE, reason=f"model {verb!r} is not a verb",
        repair_action=f"{PROGRAM} model --help")


def _capabilities_payload(view) -> dict:
    """The record as the envelope's ``result``: the effective view's stamp
    plus the raw detected/overrides blocks, so a reader sees both."""
    payload = view.stamp()
    payload.update({
        "modelID": view.model_id,
        "revision": view.revision,
        "foldSeparator": view.fold_separator,
        "thinkTokens": dict(view.think_tokens),
        "architecture": dict(view.architecture) if view.architecture else None,
        "overrideDetail": dict(view.overrides),
        "advisories": list(view.advisories),
    })
    return payload


def _authoring_prompt(invocation: Invocation) -> CLIResult:
    """``authoring prompt <kind>`` — render one generation prompt and print it.

    Reads the template registry, writes NOTHING into the workspace. That
    asymmetry is the design: a study is blocked by missing data far more often
    than by a missing verb, and the answer to missing data is a prompt — but
    the emitter of a prompt must never be the acceptor of its output, so this
    verb stops at the text. Mac twin: ``ExperimentCLIRunner
    .runAuthoringCommand``; the rendered bytes are identical on both engines
    for the same registry and the same arguments.
    """
    if invocation.spec.verb == "study":
        return design_commands.run(invocation)
    from .experiment import authoring_prompts

    spec = invocation.spec
    args = invocation.positionals
    _require(args, 1, spec)
    kind_id = args[0]
    entry = authoring_prompts.kind(kind_id)
    flags = {p.flag: p.key for k in authoring_prompts.KINDS
             for p in k.parameters}
    # A flag the PARSER accepts (it accepts every kind's flags, since the verb
    # is one spec) but this KIND does not own would otherwise vanish silently,
    # leaving a caller convinced they had set something.
    if entry is not None:
        owned = {p.flag for p in entry.parameters}
        foreign = sorted(f for f in flags
                         if f not in owned and invocation.one(f) is not None)
        if foreign:
            raise ClientRefusal(
                code=USAGE_CODE,
                reason=(f"'{kind_id}' does not take {foreign[0]} — it takes "
                        + " ".join(p.flag for p in entry.parameters)),
                repair_action=" ".join(
                    [f"{PROGRAM} authoring prompt {kind_id}"]
                    + [f'{p.flag} "…"' for p in entry.parameters
                       if p.required]))
    arguments = {}
    for parameter in (entry.parameters if entry is not None else ()):
        value = invocation.one(parameter.flag)
        if value is not None:
            arguments[parameter.key] = value
    try:
        emission = authoring_prompts.emit(
            kind_id, arguments, program=PROGRAM)
    except authoring_prompts.AuthoringPromptError as exc:
        # Typed on the store's terms: a gate id when the refusal is about the
        # WORKSPACE's state (a registry file that is not there), a usage code
        # when it is about the invocation.
        raise ClientRefusal(
            code=exc.gate or USAGE_CODE, gate=exc.gate, reason=str(exc),
            state="refused" if exc.gate else "blocked",
            repair_action=exc.repair_action) from None
    print(emission.text)
    wrote = None
    # `--out-file`, not `--out`: this client lifts `--out` before the family is
    # chosen (it names the ENVELOPE's file), so unlike the Mac verb this one
    # cannot re-own that spelling. The two engines' flag differs; the emitted
    # bytes do not.
    out_file = invocation.one("--out-file")
    if out_file:
        with open(out_file, "w", encoding="utf-8") as handle:
            handle.write(emission.text)
        wrote = out_file
    payload = {
        "kind": emission.kind,
        "prompt": emission.text,
        # The provenance citations. Named exactly as a manifest would record
        # them, so a study can carry them verbatim. The SPEC hash identifies
        # the wording (template + partials, pre-substitution); the INSTANCE
        # hash identifies this emission (that wording rendered with these
        # parameters). Two emissions differing only in concept share the first
        # and differ in the second.
        "promptSpecHash": f"sha256:{emission.prompt_spec_hash}",
        "promptInstanceHash": f"sha256:{emission.prompt_instance_hash}",
        "templateFiles": list(emission.template_files),
        "fromWorkspaceCopy": emission.from_workspace_copy,
        "destination": emission.destination,
        "parameters": dict(emission.parameters),
    }
    if wrote:
        payload["outPath"] = wrote
    return CLIResult(
        message=(f"emitted the {emission.kind!r} authoring prompt "
                 f"({len(emission.text)} characters, promptSpecHash "
                 f"sha256:{emission.prompt_spec_hash[:12]}…, "
                 f"promptInstanceHash sha256:"
                 f"{emission.prompt_instance_hash[:12]}…)"
                 + (f" → {wrote}" if wrote else "")),
        changed=bool(wrote),
        payload=payload,
        # Never "install this": the emitter is not the acceptor, and the next
        # action is a review that runs the prompt's own battery.
        next_action=envelope.next_action(
            "hand the prompt to an author, then have a SECOND reviewer re-run "
            "its audit battery against the delivery before any file is "
            "installed",
            requires_human=True))


# --- verbs: bundle -------------------------------------------------------------


def _bundle(invocation: Invocation) -> CLIResult:
    from .experiment import bundles

    spec = invocation.spec
    verb = spec.verb
    args = invocation.positionals
    _require(args, 1, spec)

    if verb == "package":
        meta = bundles.package_experiment(args[0],
                                          output_path=invocation.one("--out"))
        line = (f"packaged {args[0]!r}: {len(meta.get('entries') or [])} "
                f"entry(ies)")
        print(line)
        return CLIResult(message=line, changed=True, payload=meta)

    if verb == "inspect":
        meta = bundles.inspect_bundle(args[0])
        line = (f"{meta.get('kind')} bundle for "
                f"{meta.get('experiment')!r}: "
                f"{len(meta.get('entries') or [])} entry(ies)")
        print(line)
        return CLIResult(message=line, payload=meta)

    if verb == "import":
        # `--sha256` is the out-of-band outer pin Phase 1a added (G3), spelled
        # exactly as `steerlab-server bundle import` and the Mac's
        # `experiment import-evidence` spell it. Optional by the contract;
        # a client that has the digest should always pass it, because it is
        # the only check that catches a wholesale SUBSTITUTED archive — a
        # swapped bundle is internally consistent.
        result = bundles.import_bundle(
            args[0], target_root=invocation.one("--target-root"),
            allow_overwrite=invocation.has("--overwrite"),
            expected_sha256=invocation.one("--sha256"))
        line = (f"imported {os.path.basename(args[0])}: "
                f"{len(result.get('extracted') or [])} file(s) into "
                f"{result.get('targetRoot')}")
        print(line)
        # A study that carries custom code says so on arrival, with its
        # hashes and the command that records an acknowledgement.
        custom_code_commands.attach_bundle_notice(result)
        return CLIResult(message=line, changed=True, payload=result)

    raise ClientRefusal(                       # pragma: no cover - unreachable
        code=USAGE_CODE, reason=f"unhandled verb {spec.label!r}",
        repair_action=f"{PROGRAM} {spec.family} {HELP_FLAG}")


# --- verbs: runner (Phase 2) ---------------------------------------------------


def _runner_token(invocation: Invocation) -> str | None:
    """The bearer token for this invocation, from a FILE or the environment.

    Two sources, in that order, and no third. There is no ``--token`` flag:
    argv is world-readable through ``ps`` on a shared login node, it lands in
    shell history, and wrappers copy it into job records. ``--token-file``
    keeps the secret in a file whose permissions the operator controls;
    ``$STEERLAB_RUNNER_TOKEN`` keeps it in the process that already has it.

    A world- or group-readable token file is announced on stderr and still
    used — the same call the engine's serve-time posture makes
    (``api/posture.hydrate_token``): refusing would strand a caller whose
    umask is the problem, and saying nothing would let a readable secret stay
    readable forever.
    """
    path = invocation.one("--token-file")
    if path is None:
        return (os.environ.get(RUNNER_TOKEN_ENV) or "").strip() or None
    expanded = os.path.expanduser(path)
    try:
        with open(expanded, encoding="utf-8") as handle:
            raw = handle.read()
    except OSError as exc:
        raise ClientRefusal(
            code="notFound", state="notFound",
            reason=f"could not read the token file {path!r}: {exc.strerror}",
            repair_action=(
                "point --token-file at a readable file holding ONLY the "
                f"token, or drop the flag and export {RUNNER_TOKEN_ENV}. The "
                "runner writes its own token to STEERLAB_AUTH_TOKEN_FILE "
                "(default ~/.steerlab-token) on the SERVER — copy it from "
                "there over a channel that is not this one.")) from None
    token = raw.strip()
    if not token:
        raise ClientRefusal(
            code=RUNNER_USAGE_CODE,
            reason=f"the token file {path!r} is empty",
            repair_action=("write the bearer token into it, or drop "
                           f"--token-file and export {RUNNER_TOKEN_ENV}"))
    try:
        import stat
        mode = stat.S_IMODE(os.stat(expanded).st_mode)
        if mode & 0o077:
            sys.stderr.write(
                f"warning: token file {expanded} is mode {mode:04o} — other "
                "users on this machine can read your bearer token "
                f"(repair: chmod 600 {expanded})\n")
    except OSError:      # pragma: no cover - stat succeeded to read it above
        pass
    return token


def _runner_float(invocation: Invocation, flag: str, default: float) -> float:
    raw = invocation.one(flag)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = 0.0
    if value <= 0:
        raise ClientRefusal(
            code=USAGE_CODE,
            reason=f"{flag} expects a positive number of seconds — got {raw!r}",
            repair_action=f"{flag} 60")
    return value


def _runner_int(invocation: Invocation, flag: str,
                default: int | None) -> int | None:
    raw = invocation.one(flag)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise ClientRefusal(
            code=USAGE_CODE,
            reason=f"{flag} expects an integer ≥ 1 — got {raw!r}",
            repair_action=f"{flag} 1")
    return value


def _job_row(record: dict) -> dict:
    """One listing row for one job. The full record is large (a capability
    snapshot, a log tail, a whole result); a LIST wants the columns a caller
    scans, and the single-job form still returns everything."""
    return {"id": record.get("id"), "kind": record.get("kind"),
            "status": record.get("status"), "executor": record.get("executor"),
            "executorJobID": record.get("executorJobID"),
            "createdAt": record.get("createdAt"),
            "finishedAt": record.get("finishedAt"),
            "cancellationRequested": record.get("cancellationRequested")}


# --- runner serve: localhost as a MANAGED runner (Phase 3) ---------------------
#
# The ruling this implements, recorded because the code below only makes sense
# under it: **the bundle protocol binds BATCH execution.** A local runner and a
# cluster runner must be reached the same way — upload → submit → evidence,
# every hop hash-pinned — and there is deliberately NO privileged localhost
# shortcut into the client's workspace. The app's local WORKBENCH (interactive
# serving of a live workspace) is the OTHER service role and is untouched by
# any of this: it serves the workspace on purpose, and it is not a runner.
#
# Everything else here follows from that one sentence. A managed runner gets a
# RUNNER-OWNED root; `STEERLAB_ROOT` is never allowed to name the client's
# workspace; and the four other root variables are set explicitly rather than
# inherited, because an ambient `STEERLAB_RUN_ROOT` from the operator's shell
# would put the runner's staging back inside the tree it must stay out of.

#: The directory name every platform's runner root ends with.
LOCAL_RUNNER_DIRECTORY = "local-runner"

#: The bearer token the managed runner mints for itself, under its own root.
#: Never the engine's ``~/.steerlab-token``: that file is the token of
#: whatever server the operator runs by hand, and a managed runner that
#: adopted it would hand its socket to anyone holding the other one.
RUNNER_TOKEN_FILENAME = "runner.token"

#: How long ``runner serve`` waits for the engine to answer ``/api/info``
#: before it gives up and reports what the process did. Generous: a cold
#: import of the engine stack on a laptop is seconds, and on a loaded machine
#: it is more.
SERVE_READY_DEADLINE = 90.0

#: What the engine must import to serve at all. Probed with ``find_spec``,
#: which resolves the name WITHOUT executing the module — so the light-install
#: guarantee survives the check that reports the light install.
RUNNER_EXTRA_MODULES = ("fastapi", "uvicorn")


def default_runner_root() -> str:
    """The runner-owned root for this platform.

    Per-platform convention rather than a dotfile in ``$HOME``, and a small
    internal helper rather than a dependency: the whole need is three
    ``os.path.join`` calls, and `platformdirs` in the CLIENT's dependency set
    would have to be justified to every packager for the rest of the project's
    life.

    - macOS: ``~/Library/Application Support/SteerLab/local-runner``
    - Linux/BSD: ``$XDG_DATA_HOME/steerlab/local-runner`` (default
      ``~/.local/share/steerlab/local-runner``)
    - Windows: ``%LOCALAPPDATA%\\SteerLab\\local-runner``

    Note what is NOT here: the current directory, ``$STEERLAB_WORKSPACE``, and
    ``$STEERLAB_ROOT``. The default must never be a tree the client authors —
    see :func:`_refuse_workspace_as_runner_root`.
    """
    if sys.platform == "darwin":
        return os.path.join(os.path.expanduser("~"), "Library",
                            "Application Support", "SteerLab",
                            LOCAL_RUNNER_DIRECTORY)
    if os.name == "nt":
        base = (os.environ.get("LOCALAPPDATA") or "").strip() or \
            os.path.join(os.path.expanduser("~"), "AppData", "Local")
        return os.path.join(base, "SteerLab", LOCAL_RUNNER_DIRECTORY)
    base = (os.environ.get("XDG_DATA_HOME") or "").strip() or \
        os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "steerlab", LOCAL_RUNNER_DIRECTORY)


def _contains(outer: str, inner: str) -> bool:
    """True when ``inner`` is ``outer`` or lives under it. Path-component
    comparison, not ``startswith``: ``/tmp/ws-2`` is not inside ``/tmp/ws``."""
    outer = os.path.normpath(outer)
    inner = os.path.normpath(inner)
    return inner == outer or inner.startswith(outer + os.sep)


def _refuse_workspace_as_runner_root(runner_root: str) -> None:
    """The two-roles rule, enforced where it is cheapest to enforce.

    A workspace is named on this invocation (``--root`` / ``$STEERLAB_WORKSPACE``
    — ``resolve_workspace`` exported it as ``STEERLAB_ROOT``) and the runner
    root would be that same tree, or nested with it either way. Refuse, and
    say WHY rather than just that: pointing the engine at the client workspace
    is exactly the privileged local path the bundle protocol exists to
    forbid, and the value of a local runner is that it proves the remote path
    works, which it cannot do if it takes a shortcut no remote runner has.
    """
    workspace = (os.environ.get("STEERLAB_ROOT") or "").strip()
    if not workspace:
        return
    workspace = os.path.realpath(workspace)
    if not (_contains(workspace, runner_root)
            or _contains(runner_root, workspace)):
        return
    same = os.path.normpath(workspace) == os.path.normpath(runner_root)
    raise ClientRefusal(
        code=RUNNER_ROOT_IS_WORKSPACE_CODE, state="refused",
        reason=(
            f"the runner root {runner_root!r} "
            + ("IS this client's workspace"
               if same else f"is nested with this client's workspace "
                            f"{workspace!r}")
            + " — a managed runner owns its root, and it may not own yours. "
              "Local and remote execution use the IDENTICAL bundle round trip "
              "(upload → submit → evidence); a runner rooted in the workspace "
              "would be a privileged local shortcut that no remote runner has, "
              "so a study that worked here would prove nothing about one that "
              "has to travel"),
        repair_action=(
            f"{PROGRAM} runner serve  (the runner-owned default: "
            f"{default_runner_root()}) — or --runner-root <dir> naming a "
            "directory OUTSIDE every workspace. The runner's copies are a "
            "cache; your workspace keeps only what `bundle import` puts there"))


def _refuse_serve_on_unsupported_platform() -> None:
    """Windows cannot SERVE, and says so out loud rather than half-trying.

    The engine's advisory-lock chain is built on ``fcntl`` (workspace lock, job
    database, run-status writes), which is POSIX-only, so
    ``python -m steerlab_server.cli serve`` cannot start on Windows at all. The
    maintainer has ruled against investing in a platform abstraction for it.
    That leaves two possible behaviours and only one honest one: refuse here,
    with a code and a sentence, BEFORE a runner root is created and a bearer
    token minted for a service that was never going to answer.

    It names the one thing known not to work, and promises nothing else:
    authoring and the remote round trip are pure client work, but Windows is
    untested and unsupported (README, AGENTS.md), so the repair says so
    rather than calling that path supported.
    """
    if sys.platform != "win32":
        return
    raise ClientRefusal(
        code=RUNNER_PLATFORM_UNSUPPORTED_CODE, state="refused",
        reason=(
            "`runner serve` starts the ENGINE, and the engine does not run on "
            "Windows — its file-locking chain is POSIX `fcntl`, so local "
            "execution is macOS and Linux only. Nothing was created: no "
            "runner root, no token"),
        repair_action=(
            "run studies on a Mac or Linux machine instead. SteerLab does not "
            "support Windows: nothing here is tested on it. Pure client "
            f"verbs, such as `{PROGRAM} run <experiment> --runner <url>` "
            "pointed at a runner on a Mac, a Linux machine, or a cluster "
            "login node, may work from here, but that is untested"))


def _require_runner_extra() -> None:
    """Refuse a light install BEFORE anything starts.

    ``find_spec`` resolves the name without executing the module, so this
    check does not itself import the engine stack into a client process — the
    §7 light-install guarantee is not spent to report that it holds.
    """
    import importlib.util

    missing = [name for name in RUNNER_EXTRA_MODULES
               if importlib.util.find_spec(name) is None]
    if not missing:
        return
    raise ClientRefusal(
        code=RUNNER_EXTRA_MISSING_CODE, state="refused",
        reason=(f"this install carries the client but not the engine "
                f"({', '.join(missing)} missing) — `runner serve` starts the "
                "ENGINE, which is what the `runner` extra installs"),
        repair_action=(
            "pip install 'steerlab-server[runner]'  (from a checkout: "
            "pip install -e \"Server[runner]\") — then re-run. Authoring, "
            "packaging and talking to a REMOTE runner all keep working "
            "without it; only serving one yourself needs it"))


def _runner_root_layout(runner_root: str) -> dict:
    """Create the runner-owned tree and return the paths that name it.

    ``prompts/`` and ``experiments/`` exist so the engine's serve-time
    "artifact root has no prompts or experiments" warning does not fire on a
    root that is legitimately empty; ``runs/`` is where uploads stage and
    evidence is packaged; ``.steerlab/`` is the metadata root that holds the
    durable job database. Every one of them is INSIDE the runner root, which
    is the property assertion (b) of the acceptance test deletes to prove.
    """
    for name in ("prompts", "experiments", "runs"):
        os.makedirs(os.path.join(runner_root, name), exist_ok=True)
    metadata = os.path.join(runner_root, ".steerlab")
    os.makedirs(metadata, mode=0o700, exist_ok=True)
    return {"root": runner_root, "runs": os.path.join(runner_root, "runs"),
            "metadata": metadata,
            "jobsDatabase": os.path.join(metadata, "jobs.sqlite"),
            "tokenFile": os.path.join(runner_root, RUNNER_TOKEN_FILENAME)}


def _mint_runner_token(path: str) -> bool:
    """Ensure a 0600 token file at ``path``. Returns True when it was minted.

    Reused when it is already there — restarting a runner must not invalidate
    the credential the operator already put in a shell or a script. The VALUE
    is never read here and never printed anywhere: the engine hydrates it from
    the same file, and the client verbs read it with ``--token-file``.
    """
    import secrets
    import stat as _stat

    if os.path.isfile(path):
        try:
            mode = _stat.S_IMODE(os.stat(path).st_mode)
            if mode & 0o077:
                sys.stderr.write(
                    f"warning: runner token file {path} is mode {mode:04o} — "
                    "other users on this machine can read it "
                    f"(repair: chmod 600 {path})\n")
        except OSError:      # pragma: no cover - stat of a file we just saw
            pass
        return False
    # O_EXCL, and 0600 at creation rather than a chmod afterwards: a token
    # that is world-readable for even one syscall is a token that leaked.
    handle_fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(handle_fd, "w", encoding="utf-8") as handle:
        handle.write(secrets.token_urlsafe(32) + "\n")
    return True


def _claim_port(requested: str | None) -> int:
    """The port to serve on: the one asked for, or a free ephemeral one.

    An explicit ``--port`` is BOUND-TESTED first, so "something is already
    listening there" is a typed refusal from this process rather than a
    uvicorn traceback from a child that exits half a second later. The
    ephemeral case asks the kernel for a free port and closes it again —
    a window another process could theoretically take, which the deadline
    below turns into an honest failure rather than a silent wrong port.
    """
    import socket

    if requested is None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])
    try:
        port = int(requested)
    except ValueError:
        port = -1
    if not 1 <= port <= 65535:
        raise ClientRefusal(
            code=USAGE_CODE,
            reason=f"--port expects a TCP port between 1 and 65535 — got "
                   f"{requested!r}",
            repair_action="--port 8080, or drop the flag for a free one")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as exc:
            raise ClientRefusal(
                code=RUNNER_PORT_UNAVAILABLE_CODE, state="refused",
                reason=(f"127.0.0.1:{port} is not available ({exc.strerror}) "
                        "— something is already listening there, quite "
                        "possibly a runner you started earlier"),
                repair_action=(
                    f"{PROGRAM} runner capabilities --runner "
                    f"http://127.0.0.1:{port} …  (ask what it is), or re-run "
                    "without --port and this verb picks a free one and prints "
                    "it")) from None
    return port


def _runner_environment(layout: dict, host: str) -> dict:
    """The child engine's environment, built rather than inherited.

    Every variable here is SET, not defaulted, and the reason is the two-roles
    rule: `STEERLAB_ROOT` decides what the engine calls its workspace, and the
    other three decide where its runs, its metadata and its job database land.
    An operator's shell that exports any of them — pointing at the study they
    were authoring five minutes ago — would otherwise reach straight through
    this verb and put the runner's cache inside the client's tree.

    The auth posture is likewise explicit (WP-S token mode, hydrated from the
    minted file), and `STEERLAB_AUTH_TOKEN` is REMOVED: an inherited value
    would silently outrank the file whose path this verb prints, so the
    printed path would name a credential that does not work.

    One root is deliberately NOT set here: `STEERLAB_LENS_LIBRARY_ROOT`, where
    an engine keeps converted lens files once each. It is honoured as the
    operator's shell declares it, by the engine's one root rule
    (`api/profile._lens_library_root`): a folder is this runner's lens
    library, set and empty means it has none, and unset it keeps one beside
    its own records (`<metadata>/lens-library`). A lens library holds only
    bytes filed under their own hash, outside every workspace, so a declared
    folder cannot put the runner's cache inside the client's tree, and a site
    may mean several engines to share one.
    """
    env = {**os.environ,
           "STEERLAB_ROOT": layout["root"],
           "STEERLAB_RUN_ROOT": layout["runs"],
           "STEERLAB_METADATA_ROOT": layout["metadata"],
           "STEERLAB_JOBS_DB": layout["jobsDatabase"],
           # Loopback, always. A managed local runner has no reason to accept
           # a connection from the network, and `--host` is deliberately not
           # a flag on this verb: opening a socket to the world is the
           # engine's own decision to make, through `steerlab-server serve`,
           # where the posture refusals are written for it.
           "STEERLAB_BIND": host,
           "STEERLAB_SERVICE_ROLE": "runner",
           "STEERLAB_AUTH_MODE": "token",
           "STEERLAB_AUTH_TOKEN_FILE": layout["tokenFile"],
           # A managed LOCAL runner executes locally by definition. Inheriting
           # `STEERLAB_EXECUTOR=slurm` from a cluster shell would make every
           # submission try to sbatch from a laptop.
           "STEERLAB_EXECUTOR": "local"}
    for name in ("STEERLAB_AUTH_TOKEN", "STEERLAB_DEV_OPEN_LOOPBACK"):
        env.pop(name, None)
    return env


def _pump(stream, sink) -> None:      # pragma: no cover - thread body
    """Forward the engine's output to ``sink``, line by line.

    A PIPE plus a thread rather than handing the child our own stderr: under
    ``--json`` this process' ``sys.stdout`` is a Python-level swap, not a
    ``dup2``, so a child inheriting fd 1 would write its log lines into the
    document stream — the one stream that must carry exactly one JSON value.
    Pumping puts every engine line on stderr in BOTH modes, which is what the
    envelope-then-stream contract promises.
    """
    try:
        for line in stream:
            sink.write(line if line.endswith("\n") else line + "\n")
            sink.flush()
    except (ValueError, OSError):
        pass


def _await_engine(port: int, process, *, deadline: float, host: str) -> None:
    """Poll ``GET /api/info`` until the engine answers, or raise.

    ``http.client``, not httpx: the readiness probe is one unauthenticated GET
    against a loopback socket, and doing it from the standard library keeps
    ``runner serve`` free of even the client's own third-party dependency.

    ANY HTTP status counts as ready, 401 included — in token mode an
    unauthenticated ``/api/info`` is *supposed* to be refused, and a probe that
    demanded 200 would have to hold the bearer token to ask. The question here
    is "is a SteerLab engine answering on this socket", and a refusal answers
    it.

    A deadline and a poll, never a sleep, and the child is watched for early
    exit while polling — the pattern ``test_client_runner.py::_wait_for_runner``
    established, for the same reason: a fixed sleep is either flaky or slow,
    and it cannot notice that the process it is waiting for is already dead.
    """
    import http.client
    import time

    limit = time.monotonic() + deadline
    last = "no answer yet"
    while time.monotonic() < limit:
        if process.poll() is not None:
            raise ClientRefusal(
                code=RUNNER_START_FAILED_CODE, state="failed",
                reason=(f"the engine exited with {process.returncode} before "
                        f"it served on {host}:{port} — its output is above, "
                        "on stderr"),
                repair_action=(
                    "read the engine's own lines above: a posture refusal is "
                    "exit 64 and names the variable, a port collision names "
                    "the address, and an import error names the package. "
                    f"`{PROGRAM} runner serve --port <n>` picks a different "
                    "socket"))
        connection = http.client.HTTPConnection(host, port, timeout=2.0)
        try:
            connection.request("GET", "/api/info")
            connection.getresponse().read()
            return
        except OSError as exc:
            last = str(exc)
        finally:
            connection.close()
        time.sleep(0.1)
    raise ClientRefusal(
        code=RUNNER_START_FAILED_CODE, state="failed",
        reason=(f"the engine did not answer http://{host}:{port}/api/info "
                f"within {deadline:g}s (last error: {last})"),
        repair_action=("give it longer with --timeout <seconds>, or read the "
                       "engine's lines above — it is still running and will "
                       "be stopped now"))


class _StopSignals:
    """Make SIGINT **and** SIGTERM stop the wait, so the engine cannot outlive
    this verb.

    Two holes this closes, both of which leave an orphaned server listening on
    a port nobody remembers minting a token for:

    - a SIGINT this process *inherited as ignored* (every shell puts a
      background job's SIGINT at ``SIG_IGN``, and CPython leaves an inherited
      ignore alone) would never raise ``KeyboardInterrupt`` at all;
    - a SIGTERM — from ``kill``, from a supervisor, from a test's
      ``terminate()`` — kills this process outright by default, and the child
      it started keeps running with no parent to stop it.

    Raising ``KeyboardInterrupt`` from the handler is deliberate: the wait
    below is already written to treat that as "stop cleanly", and the one
    stopping path is easier to reason about than two. Handlers are restored on
    the way out, and a non-main thread (where ``signal.signal`` is illegal) is
    tolerated rather than fatal — the verb still works there, it just cannot
    improve on the interpreter's default.
    """

    NAMES = ("SIGINT", "SIGTERM")

    def __init__(self) -> None:
        self._previous: list = []

    def __enter__(self):
        import signal

        def handler(signum, _frame):      # pragma: no cover - signal delivery
            raise KeyboardInterrupt(f"stopped by signal {signum}")

        for name in self.NAMES:
            number = getattr(signal, name, None)
            if number is None:            # pragma: no cover - POSIX has both
                continue
            try:
                self._previous.append((number, signal.signal(number, handler)))
            except (ValueError, OSError):  # pragma: no cover - not main thread
                pass
        return self

    def __exit__(self, *exc) -> bool:
        import signal
        for number, previous in self._previous:
            try:
                signal.signal(number, previous)
            except (ValueError, OSError):  # pragma: no cover
                pass
        return False


def _stop_engine(process) -> int:
    """Terminate, then kill. Returns the child's exit status."""
    if process.poll() is not None:
        return int(process.returncode)
    process.terminate()
    try:
        process.wait(timeout=20)
    except Exception:      # pragma: no cover - a child that ignores SIGTERM
        process.kill()
        try:
            process.wait(timeout=20)
        except Exception:
            pass
    return int(process.returncode or 0)


def _runner_serve(invocation: Invocation) -> CLIResult:
    """``steerlab runner serve`` — this machine, as a managed local runner.

    **Subprocess, not an in-process call**, and the choice is load-bearing
    rather than a matter of taste:

    1. The engine's ``cli._serve`` resolves the WP-S posture by MUTATING the
       process environment — it exports ``STEERLAB_AUTH_MODE`` and hydrates
       ``STEERLAB_AUTH_TOKEN`` — and then reads its artifact root from
       ``STEERLAB_ROOT``. In this process ``STEERLAB_ROOT`` may already name
       the CLIENT's workspace (``resolve_workspace`` exports it), so an
       in-process serve would have to unset and re-set the very variable the
       two-roles rule turns on. A child gets an environment BUILT for it
       (:func:`_runner_environment`), and the rule holds by construction
       instead of by discipline.
    2. It would hydrate a bearer token into the client's own environment,
       where every later verb in that shell inherits it.
    3. ``uvicorn.run`` installs signal handlers and does not return, so the
       client would have no process of its own left to stop cleanly with.
    4. It would import fastapi/uvicorn into the client process, and the
       light-import contract (§7, §8.6) is measured on exactly that.

    What the child runs is ``python -m steerlab_server.cli serve`` — the same
    entry point an operator types, on the same interpreter this client runs
    on, with no argument that does not exist today. The engine's behaviour is
    untouched by this phase; all this verb does is choose the root, mint the
    token, pick the port, and wait.
    """
    import subprocess
    import threading
    import time

    # FIRST, before argument checks and before anything touches a filesystem:
    # on Windows this verb cannot work, and the honest answer is a sentence
    # rather than a half-made runner root plus a child process that dies on
    # `import fcntl`. Maintainer ruling: local execution is macOS/Linux, and
    # the engine will not grow a platform abstraction to change that.
    _refuse_serve_on_unsupported_platform()

    if invocation.positionals:
        raise ClientRefusal(
            code=USAGE_CODE,
            reason=(f"runner serve takes no positional arguments — got "
                    f"{invocation.positionals[0]!r}"),
            repair_action=f"{PROGRAM} {synopsis(invocation.spec)}")

    _require_runner_extra()

    raw_root = invocation.one("--runner-root")
    runner_root = os.path.realpath(os.path.abspath(os.path.expanduser(
        raw_root if raw_root else default_runner_root())))
    _refuse_workspace_as_runner_root(runner_root)

    # Everything that can REFUSE happens before anything that can WRITE: a
    # busy port or a malformed timeout must not leave a half-made runner root
    # and a freshly minted credential behind for a run that never started.
    host = "127.0.0.1"
    port = _claim_port(invocation.one("--port"))
    deadline = _runner_float(invocation, "--timeout", SERVE_READY_DEADLINE)
    url = f"http://{host}:{port}"

    os.makedirs(runner_root, exist_ok=True)
    layout = _runner_root_layout(runner_root)
    minted = _mint_runner_token(layout["tokenFile"])

    process = subprocess.Popen(
        [sys.executable, "-m", "steerlab_server.cli", "serve",
         "--host", host, "--port", str(port)],
        env=_runner_environment(layout, host), cwd=runner_root,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        bufsize=1)
    threading.Thread(target=_pump, args=(process.stdout, sys.stderr),
                     daemon=True).start()

    started = time.monotonic()
    try:
        _await_engine(port, process, deadline=deadline, host=host)
    except BaseException:
        _stop_engine(process)
        raise

    # The human banner. Under `--json` `sys.stdout` IS stderr (main's
    # `_StdoutToStderr`), so these lines join the diagnostics and the document
    # stream stays clean; in human mode they are the output.
    print(f"runner: {url}")
    print(f"  runner root: {runner_root}  (RUNNER-OWNED — not a workspace)")
    print(f"  token file:  {layout['tokenFile']}  "
          f"({'minted' if minted else 'reused'}; the VALUE is never printed)")
    print("  reach it with:")
    print(f"    {PROGRAM} runner capabilities --runner {url} "
          f"--token-file {layout['tokenFile']}")
    print("  ctrl-c stops it. Evidence comes home through `runner evidence` +")
    print("  `bundle import` — the same round trip a cluster runner uses.")

    document = envelope.success(
        invocation.label, f"managed local runner serving on {url}",
        result={"url": url, "host": host, "port": port,
                "runnerRoot": runner_root,
                "runnerRootIsDefault": not raw_root,
                # PRESENCE, never the value — the same rule every other
                # runner verb's `tokenPresent` follows.
                "tokenFilePresent": True,
                "tokenFile": layout["tokenFile"],
                "tokenFileMinted": minted,
                "authMode": "token",
                "executor": "local",
                "runsDirectory": layout["runs"],
                "metadataRoot": layout["metadata"],
                "enginePID": process.pid},
        next_action_=envelope.next_action(
            f"runner capabilities --runner {url} --token-file "
            f"{layout['tokenFile']}",
            detail=("this document is a STARTUP envelope: the verb keeps "
                    "serving after it, with every further line on stderr")))
    envelope.emit(document, json_mode=invocation.json,
                  out_path=invocation.out_path,
                  stream=invocation.document_stream or sys.__stdout__)
    # Flushed HERE, deliberately: a caller that launched this verb to use the
    # runner is blocked until the document arrives, and a buffered stdout on a
    # pipe would hold it until the process exits — which is never, on purpose.
    try:
        (invocation.document_stream or sys.__stdout__).flush()
    except (ValueError, OSError):      # pragma: no cover - closed stream
        pass

    stopped_by_signal = False
    with _StopSignals():
        try:
            code = process.wait()
        except KeyboardInterrupt:
            # ctrl-c at a terminal reaches the child too (shared process
            # group); a `kill` to this process alone does not, and neither
            # does the SIGTERM a supervisor sends. `_stop_engine` covers all
            # three, so the engine can never outlive the verb that started it.
            stopped_by_signal = True
            code = _stop_engine(process)
    elapsed = time.monotonic() - started
    sys.stderr.write(
        f"{PROGRAM} runner serve: stopped after {elapsed:.0f}s "
        f"({'interrupted' if stopped_by_signal else f'engine exited {code}'})"
        f" — runner root {runner_root} kept; nothing was written to a "
        "workspace\n")
    raise ServeCompleted(0 if stopped_by_signal or code == 0 else 70)


def _require_reread_verb(reread_choices: bool, study_verb: str | None, *,
                         payload: dict) -> None:
    """``--reread-choices`` reads a completed run's stored choices again for
    one analysis; with any other step it is refused, never dropped."""
    if reread_choices and study_verb != "analyze":
        raise ClientRefusal(
            code=USAGE_CODE,
            reason=("--reread-choices is for an analysis: it reads a "
                    "completed run's stored choices again with the current "
                    f"choice parser, and the '{study_verb}' step reads no "
                    "stored choices"),
            repair_action=("add --verb analyze to analyze a completed run with "
                           "its choices re-read, or leave --reread-choices out"),
            payload=payload)


#: The steps that read a completed run and accept ``--source`` to name it.
SOURCE_RUN_VERBS = frozenset({"analyze", "evaluate"})


def _source_run(invocation, study_verb: str | None, *, payload: dict) -> str | None:
    """``--source``: the completed run on the runner that an analysis or an
    evaluation reads, named as ``results check-choices`` prints it
    (``runs/<run-dir>``) or by its directory name. Sent as the directory name,
    which the runner reads under its own ``runs/``. Refused with any other
    step, never dropped, and refused when it is not a run directory's name."""
    raw = invocation.one("--source")
    if raw is None:
        return None
    if study_verb not in SOURCE_RUN_VERBS:
        raise ClientRefusal(
            code=USAGE_CODE,
            reason=(f"--source names the completed run an analysis or an "
                    f"evaluation reads, and the '{study_verb}' step reads no "
                    "completed run"),
            repair_action=("add --verb analyze (or --verb evaluate) to read "
                           "that run, or leave --source out"),
            payload=payload)
    name = raw.strip()
    if name.startswith("runs/"):
        name = name[len("runs/"):]
    name = name.rstrip("/")
    if not name or "/" in name or name in {".", ".."}:
        raise ClientRefusal(
            code=USAGE_CODE,
            reason=(f"--source {raw!r} is not a run directory's name: name a "
                    "run under the runner's runs/ folder"),
            repair_action="--source runs/<run-directory>",
            payload=payload)
    return name


def _normalized_runner_url(runner_api, raw: str, *, payload: dict) -> str:
    """The runner locator, canonical — or this client's typed refusal.

    Called before ``common`` is built and before anything is sent, so the ONE
    string every downstream surface reproduces (the envelope's ``runner`` key,
    the ``remote-execution.json`` provenance record, every diagnostic) is the
    normalized form and never the raw argv text. The rules, and why each one
    refuses rather than silently repairs, live in
    ``client.runner.normalize_base_url``.
    """
    try:
        return runner_api.normalize_base_url(raw)
    except runner_api.RunnerError as exc:
        raise ClientRefusal(
            code=exc.code, reason=exc.reason,
            repair_action=exc.repair_action, state=exc.state,
            payload={**payload, **exc.detail}) from exc


def _runner(invocation: Invocation) -> CLIResult:
    """The runner verbs. Every call is a route that already exists in
    ``api/routes.py``; :mod:`steerlab_server.client.runner` holds the mapping
    and both integrity checks.

    The one thing to know reading this function: **nothing here ever puts the
    token in a document.** ``common`` below is what every payload starts from,
    and the only thing it says about the credential is whether there was one.
    """
    # `serve` BECOMES a runner rather than addressing one: it takes no
    # `--runner`, presents no token (it mints one), and needs no adapter — so
    # it is dispatched above every line below, including the httpx import.
    if invocation.spec.verb == "serve":
        return _runner_serve(invocation)

    from .client import runner as runner_api

    spec = invocation.spec
    base_url = invocation.one("--runner")
    if not base_url:
        raise ClientRefusal(
            code=RUNNER_USAGE_CODE,
            reason=f"{spec.label} needs --runner <url>: which engine?",
            repair_action=(
                f"{PROGRAM} {spec.family} {spec.verb} --runner "
                "http://127.0.0.1:8080 …  (the port every `serve` surface "
                "defaults to)"))
    base_url = _normalized_runner_url(runner_api, base_url, payload={})

    token = _runner_token(invocation)
    ca_bundle = invocation.one("--ca-bundle")
    client = runner_api.RunnerClient(
        base_url=base_url, token=token,
        timeout=(_runner_float(invocation, "--timeout", runner_api.DEFAULT_TIMEOUT)
                 if invocation.one("--timeout") is not None else None),
        verify=ca_bundle if ca_bundle else True)
    #: What EVERY runner payload starts from. Presence, never the value.
    common = {"runner": client.base_url, "tokenPresent": client.has_token}
    try:
        if spec.family == "model":
            return model_commands.run(client, invocation, common)
        return _runner_verb(client, invocation, common)
    except runner_api.RunnerError as exc:
        # Translated here rather than in `_envelope_for_exception` so the
        # authoring paths never import this module (and therefore httpx) to
        # build a refusal document — the light-import contract, §7.
        raise ClientRefusal(
            code=exc.code, reason=exc.reason,
            repair_action=exc.repair_action, state=exc.state,
            payload={**common, **exc.detail}) from exc
    finally:
        client.close()


def _runner_verb(client, invocation: Invocation, common: dict) -> CLIResult:
    spec = invocation.spec
    verb = spec.verb
    args = invocation.positionals

    if verb in {"science-call", "science-stage", "science-export", "science-fetch", "cleanup-plan", "cleanup-apply"}:
        from .client.diagnostic_commands import remote
        return remote(client, invocation, common)

    if verb in {"science-plan", "science-submit", "resubmit", "recovery", "recover", "reconcile"}:
        from .client.remote_workflows import run
        return run(client, invocation, common)

    if verb in {"lens-push", "lens-status"}:
        from .client import lens_transfer
        return lens_transfer.remote(client, invocation, common)

    if verb == "capabilities":
        document = client.info()
        identity = client.identity(document)
        # `/api/info` embeds the same snapshot `/api/capabilities` returns, so
        # the common case is ONE request. The dedicated route is the fallback
        # for a runner old enough (or proxied oddly enough) not to embed it.
        capabilities = document.get("capabilities")
        if not isinstance(capabilities, dict):
            capabilities = client.capabilities()
        line = (f"{identity.get('service')} "
                f"{identity.get('engineVersion')} serving "
                f"{identity.get('root')}")
        print(line)
        for note in ("devices", "loadedModels"):
            value = document.get(note)
            if value:
                print(f"  {note}: {value}")
        if identity.get("rootLooksLikeSourceCheckout"):
            sys.stderr.write(
                "warning: this runner's artifact root looks like the SteerLab "
                "SOURCE CHECKOUT, not a data workspace — anything it writes "
                "lands in the code repo\n")
        return CLIResult(
            message=line,
            payload={**common, **identity,
                     "devices": document.get("devices"),
                     "loadedModels": document.get("loadedModels"),
                     "capabilities": capabilities})

    if verb == "upload":
        _require(args, 1, spec)
        document = client.upload_run_bundle(args[0])
        meta = document.get("bundle") or {}
        digest = document.get("localSha256")
        line = (f"uploaded {document.get('filename')} "
                f"({document.get('bytes')} bytes) — the runner reports the "
                f"same sha256 {digest}")
        print(line)
        print(f"  staged at {document.get('path')}")
        return CLIResult(
            message=line, changed=True,
            payload={**common,
                     "bundle": document.get("filename"),
                     "sha256": digest,
                     "bytes": document.get("bytes"),
                     "runnerPath": document.get("path"),
                     "stagingDirectory": document.get("stagingDirectory"),
                     "executable": document.get("executable"),
                     "kind": meta.get("kind"),
                     "experiment": meta.get("experiment"),
                     "experimentContentHash": meta.get(
                         "experimentContentHash")},
            next_action=envelope.next_action(
                f"runner submit --runner {client.base_url} --bundle-path "
                f"{document.get('path')} --bundle-sha {digest} --verb run",
                detail=("the staged path and the digest together name the "
                        "bundle to execute; `--verb` chooses what to do with "
                        "it")))

    if verb == "submit":
        remote_path = invocation.one("--bundle-path")
        bundle_sha = (invocation.one("--bundle-sha") or "").strip().lower()
        study_verb = invocation.one("--verb")
        missing = [flag for flag, value in (("--bundle-path", remote_path),
                                            ("--bundle-sha", bundle_sha),
                                            ("--verb", study_verb))
                   if not value]
        if missing:
            raise ClientRefusal(
                code=USAGE_CODE,
                reason=(f"runner submit needs {', '.join(missing)} — "
                        "`runner upload` prints all three"),
                repair_action=f"{PROGRAM} {synopsis(spec)}",
                payload=dict(common))
        # The runner's identity is read BEFORE the submit, deliberately: it is
        # an idempotent GET, so a wrong URL or a dead tunnel fails here rather
        # than after a job (and possibly a scheduler allocation) exists.
        reread_choices = invocation.has("--reread-choices")
        _require_reread_verb(reread_choices, study_verb, payload=dict(common))
        source_run = _source_run(invocation, study_verb, payload=dict(common))
        identity = client.identity()
        submission = client.submit_uploaded_bundle(
            remote_path=remote_path, expected_sha256=bundle_sha,
            verb=study_verb, source_path=source_run,
            executor=default_executor(
                (invocation.one("--executor") or "").strip() or None, study_verb),
            target_root=invocation.one("--target-root"),
            dry_run=invocation.has("--dry-run"),
            dtype=invocation.one("--dtype"),
            device=invocation.one("--device"),
            package_evidence=not invocation.has("--no-evidence"),
            parallel_jobs=_runner_int(invocation, "--parallel", 1) or 1,
            reread_choices=reread_choices,
            workspace_root=invocation.workspace_root)
        run_bundle = submission.get("runBundle") or {}
        job_id = submission.get("jobId")
        # Where the job went, recorded in the named workspace so the Mac app
        # can import its evidence without a reconnect. Best effort.
        from .client import job_origins
        job_origins.record_quietly(
            invocation.workspace_root, job_id=job_id, endpoint=client.base_url,
            warn=sys.stderr.write, serving_root=identity.get("root"),
            experiment=submission.get("experiment"),
            verb=submission.get("verb"), operation="submit-bundle")
        already = submission.get("alreadySubmitted") is True
        from .client.job_reads import held_parts_summary
        held = held_parts_summary(submission)   # issue #12
        if already:
            # Issue #11: the runner recognised this request as one it had
            # already submitted, and answered with that job.
            line = (f"already submitted: {submission.get('experiment')!r} "
                    f"{submission.get('verb')} is job {job_id} on "
                    f"{client.base_url}; nothing was submitted again")
        else:
            line = (f"submitted {submission.get('experiment')!r} "
                    f"{submission.get('verb')} to {client.base_url} as job "
                    f"{job_id}"
                    + (" (dry run)" if submission.get("dryRun") else ""))
        if held:
            line += f"; {held[0]}"
        print(line)
        if already:
            print(f"  {submission.get('alreadySubmittedNote')}")
        if held:
            print(f"note: {held[1]}")
        from .client import runner as runner_api
        notice = runner_api.walltime_notice(submission)
        if notice:
            sys.stderr.write(f"warning: {notice}\n")
        return CLIResult(
            message=line, changed=not already,
            payload={**common, "jobId": job_id,
                     "alreadySubmitted": already,
                     **({"alreadySubmittedNote":
                         submission.get("alreadySubmittedNote"),
                         "currentJobID": submission.get("currentJobID"),
                         "currentStatus": submission.get("currentStatus")}
                        if already else {}),
                     "walltimeNotice": notice,
                     "experiment": submission.get("experiment"),
                     "verb": submission.get("verb"),
                     "executor": submission.get("executor"),
                     "dryRun": submission.get("dryRun"),
                     # FULL digest, and the runner's OWN reading of it — the
                     # pre-check already compared it, and a document that
                     # echoed only what the caller typed would prove nothing.
                     "bundleSha256": run_bundle.get("bundleSha256"),
                     "bundlePath": remote_path,
                     "runnerIdentity": identity,
                     "slurmJobID": submission.get("slurmJobID"),
                     "shardJobIDs": submission.get("shardJobIDs"),
                     "shardsHeld": submission.get("shardsHeld"),
                     "submissionDirectory": submission.get(
                         "submissionDirectory"),
                     "recordsDirectory": submission.get("recordsDirectory"),
                     "preflight": submission.get("preflight")},
            next_action=envelope.next_action(
                f"runner jobs {job_id} --runner {client.base_url}",
                detail="watch the job; `runner evidence` when it succeeds"))

    if verb == "jobs":
        cancelling = invocation.has("--cancel")
        if not args:
            if cancelling:
                raise ClientRefusal(
                    code=USAGE_CODE,
                    reason="--cancel needs a job id — this client will not "
                           "cancel a runner's whole queue",
                    repair_action=f"{PROGRAM} runner jobs <job-id> --cancel "
                                  f"--runner {client.base_url}",
                    payload=dict(common))
            records = client.jobs()
            rows = [_job_row(record) for record in records]
            for row in rows:
                print(f"{row['id']}  [{row['status']}]  {row['kind']}  "
                      f"executor={row['executor']}")
            if not rows:
                print("no jobs")
            return CLIResult(
                message=f"{len(rows)} job(s)" if rows else "no jobs",
                payload={**common, "count": len(rows), "jobs": rows})

        job_id = args[0]
        cancelled = None
        if cancelling:
            cancelled = client.cancel_job(job_id)
        record = client.job(job_id)
        line = (f"{record.get('id')} [{record.get('status')}] "
                f"{record.get('kind')}"
                + (" — cancel requested" if cancelling else ""))
        print(line)
        # What the engine says about the cancel (a study run keeps the
        # responses it completed) and, when the run can be resumed, the
        # exact command that does it on this client.
        cancel_note = (cancelled or {}).get("message") if cancelling else None
        resume_command = None
        if cancelling and ((cancelled or {}).get("cancelResume") or {}).get(
                "offered"):
            resume_command = (f"{PROGRAM} runner resubmit {job_id} "
                              f"--runner {client.base_url}")
        if cancel_note:
            print(cancel_note)
        if resume_command:
            print(f"To resume it later: {resume_command}")
        return CLIResult(
            message=line, changed=bool(cancelling),
            payload={**common, "job": record,
                     "cancelRequested": bool(cancelling),
                     "cancelAccepted": bool((cancelled or {}).get("ok"))
                     if cancelling else None,
                     **({"cancelNote": cancel_note} if cancel_note else {}),
                     **({"resumeCommand": resume_command}
                        if resume_command else {})})

    if verb == "status":
        from .client import job_reads
        return job_reads.status(client, invocation, common)

    if verb == "merge":
        from .client import job_reads
        return job_reads.merge(client, invocation, common)

    if verb == "logs":
        _require(args, 1, spec)
        if invocation.one("--tail") is not None:
            # A read that returns (issue #7): the last N lines of the
            # controller log and of the job's own scheduler output.
            from .client import job_reads
            return job_reads.log_tail(client, invocation, common)
        result = client.job_logs(args[0], follow=invocation.has("--follow"))
        for line in result["lines"]:
            print(line)
        message = (f"{result['lineCount']} log line(s) for {args[0]} "
                   f"[{result.get('status')}]")
        if not result["complete"]:
            sys.stderr.write(
                "note: this is a TAIL, not the whole log — the runner caps it. "
                f"`{PROGRAM} runner logs {args[0]} --follow --runner "
                f"{client.base_url}` streams to the end.\n"
                if not result["followed"] else
                "note: the stream ended before the job did (read timeout or "
                "line cap) — re-run to continue.\n")
        return CLIResult(message=message, payload={**common, **result})

    if verb == "evidence":
        _require(args, 1, spec)
        job_id = args[0]
        destination = invocation.one("--out")
        if not destination:
            raise ClientRefusal(
                code=USAGE_CODE,
                reason="runner evidence needs --out <file>: where should the "
                       "archive land?",
                repair_action=f"{PROGRAM} {synopsis(spec)}",
                payload=dict(common))
        record = client.job(job_id)
        from .client import runner as runner_api
        said = runner_api.evidence_not_ready(record)
        if said is not None:
            # Not "carries no evidence bundle": an archive was expected, and
            # the record says why there is none to fetch (review C2).
            import shlex
            from .client.job_reads import reach
            answer = _evidence_not_ready(
                said, job_id=job_id, status=record.get("status"),
                fetch_command=(f"{PROGRAM} runner evidence "
                               f"{shlex.quote(str(job_id))} --out "
                               f"<file.tar.gz> "
                               f"{reach(invocation, client.base_url)}"))
            raise ClientRefusal(
                code=EVIDENCE_NOT_READY_CODE, state=answer["state"],
                reason=answer["reason"], repair_action=answer["repair"],
                payload={**common, "jobId": job_id,
                         "status": record.get("status"), **answer["facts"]})
        conflict = runner_api.evidence_conflict(record)
        if conflict is not None:
            answer = _evidence_conflict(conflict, job_id=job_id, record=record)
            raise ClientRefusal(
                code=EVIDENCE_CONFLICT_CODE, state=answer["state"],
                reason=answer["reason"], repair_action=answer["repair"],
                payload={**common, "jobId": job_id,
                         "status": record.get("status"), **answer["facts"]})
        reference = client.evidence_reference(job_id, record=record)
        if reference is None:
            raise ClientRefusal(
                code=NO_EVIDENCE_CODE, state="refused",
                reason=(f"job {job_id} [{record.get('status')}] carries no "
                        "evidence bundle"),
                repair_action=(
                    "a job packages evidence when it COMPLETES with "
                    "packageEvidence on — check the status first "
                    f"(`{PROGRAM} runner jobs {job_id} --runner "
                    f"{client.base_url}`). A submission made with "
                    "--no-evidence never packages one, and a job that is "
                    "still running has not got there yet."),
                payload={**common, "jobId": job_id,
                         "status": record.get("status")})
        # The temp file lives BESIDE the destination by default, so the final
        # move is a same-filesystem rename and never a copy that could be
        # interrupted half way. `--temp` overrides it for a caller whose
        # destination is on a small volume. It names WHERE the bytes may wait,
        # and nothing more: an explicit --temp path that already exists is a
        # `tempPathExists` refusal, never a truncation (third-round review,
        # 2026-08-24 — it used to be opened "wb"). "Somewhere with room" is
        # exactly the kind of volume that already holds somebody's large file.
        #
        # None, not `<destination>.partial` (external review, 2026-08-24): a
        # PREDICTABLE staging name meant two downloads aimed at one
        # destination wrote the same file, and each verified bytes the other
        # was still writing. The adapter mints a unique one in the
        # destination's directory instead.
        temp_path = invocation.one("--temp")
        downloaded = client.download_bundle(
            remote_path=reference["bundlePath"],
            expected_sha256=reference.get("bundleSha256") or "",
            destination=destination, temp_path=temp_path,
            max_bytes=_runner_int(invocation, "--max-bytes", None))
        digest = downloaded["sha256"]
        advisory = _evidence_advisory(record, "evidence")
        for sentence in (advisory or {}).get("messages") or []:
            _note("evidence", f"about this evidence: {sentence}")
        import_command = (f"{PROGRAM} bundle import {downloaded['path']} "
                          f"--sha256 {digest}")
        line = (f"downloaded {os.path.basename(downloaded['path'])} "
                f"({downloaded['bytes']} bytes), outer digest verified: "
                f"{digest}")
        print(line)
        # Said out loud on stdout as well as in the document: this verb
        # deliberately does not import. Extraction is a separate act against a
        # named workspace, and it is the act that can overwrite things.
        print(f"  not imported — run: {import_command}")
        return CLIResult(
            message=line, changed=True,
            payload={**common, "jobId": job_id,
                     "path": downloaded["path"], "sha256": digest,
                     "bytes": downloaded["bytes"],
                     "runnerPath": downloaded["remotePath"],
                     "verified": True, "imported": False,
                     "importCommand": import_command,
                     **({"evidenceAdvisory": advisory} if advisory else {}),
                     "experiment": reference.get("experiment"),
                     "runDirectory": record.get("result", {}).get(
                         "runDirectory") if isinstance(record.get("result"),
                                                       dict) else None},
            next_action=envelope.next_action(
                f"bundle import {downloaded['path']} --sha256 {digest}",
                detail=("verify-and-extract into a workspace — this verb "
                        "downloaded and checked the outer digest but "
                        "deliberately did not import; importing writes into a "
                        "workspace and is a separate, named act")))

    raise ClientRefusal(                       # pragma: no cover - unreachable
        code=USAGE_CODE, reason=f"unhandled verb {spec.label!r}",
        repair_action=f"{PROGRAM} {spec.family} {HELP_FLAG}")


# --- verbs: run — the composite orchestration verb (Phase 5) -------------------
#
# ONE command from a frozen study here to verified evidence here. Every step
# below is a call into a piece that already exists and is already separately
# tested; this function is the STATE MACHINE over them and nothing else. If a
# stage here starts to contain logic rather than a call, it belongs in the
# module that owns the guarantee, not in the orchestrator.
#
# Three rules the shape follows from:
#
# 1. **Refuse before you spend.** Everything checkable — the study is frozen,
#    its pins still hash, the runner can execute this verb on this executor —
#    happens before the upload. An archive staged on a runner that was never
#    going to run it is disk nobody reclaims, and a job that dies on a
#    capability the client could have read is a scheduler allocation nobody
#    gets back.
# 2. **Evidence comes home.** A terminal job gets its bundle fetched whether it
#    SUCCEEDED or FAILED — a failed run's partial evidence is exactly what a
#    researcher needs, and "the data still exists somewhere under /scratch" is
#    not a retention policy (the same sentence `bundles` already carries). The
#    job's failure is loud in the document either way.
# 3. **Never kill work you did not do.** The wait deadline bounds this
#    client's patience, never the runner's job; SIGINT during the wait detaches
#    and prints the follow-ups. Nothing here ever calls cancel.


def _evidence_advisory(record, stage: str) -> dict | None:
    """What the record says about the archive it offers
    (``runner_api.evidence_advisory``). That reading is advice and never
    stops a verb: where it fails, there is no advisory, and one line on
    stderr says the record's note could not be read."""
    try:
        from .client import runner as runner_api
        return runner_api.evidence_advisory(record)
    except Exception as exc:  # noqa: BLE001 - advice never fails a verb
        _note(stage, "the record's note about this evidence could not be read "
                     f"({type(exc).__name__}); the archive is imported as the "
                     "record names it")
        return None


def _stage_table(recorded: dict) -> list:
    """``result.stages``: one row per declared stage, always all of them.

    A caller reading this table must be able to see which stages never
    happened. Absence would make "we never got there" and "we forgot to
    record it" the same observation.
    """
    return [recorded.get(name, {"stage": name, "state": STAGE_NOT_REACHED})
            for name in RUN_STAGES]


def _evidence_not_ready(said: dict, *, job_id: str, status,
                        fetch_command: str) -> dict:
    """How this client answers a job whose record says its evidence is not
    ready: the envelope ``state``, the ``reason`` and ``repair`` in the
    record's own words, and ``facts`` (``evidenceReadiness``, for the
    document).

    The record's ``repair`` is shown as it is written; its ``action`` is
    never branched on, so a code from a later engine reads as well as one
    known today. ``fetch_command`` is the ``runner evidence`` command that
    reaches the runner as the caller's own command did. No answer says to
    submit the study again: the run is on the runner, and what is missing is
    an archive of it.
    """
    from .client import runner as runner_api
    state = said.get("state")
    retrying = state == runner_api.EVIDENCE_RETRYING_STATE
    repair = said.get("repair") if isinstance(said.get("repair"), dict) else {}
    why = str(said.get("reason") or "the runner's record gives no reason")
    # Each step ends on its command, with nothing after it to be copied
    # along.
    steps = []
    if repair.get("command"):
        steps.append(f"on the runner's machine: {repair['command']}")
    if retrying:
        retry = said.get("retry") if isinstance(said.get("retry"), dict) else {}
        after = retry.get("nextAttemptAfter")
        when = (f", no sooner than {_iso(after)}"
                if isinstance(after, (int, float)) and not isinstance(after, bool)
                else "")
        steps.append("the runner's last attempt to write the archive did "
                     f"not finish, and it tries again on its own{when}. "
                     "Once the record names an archive, fetch it: "
                     f"{fetch_command}")
    else:
        steps.append("the run is on the runner, and nothing here calls for "
                     "a new submission. Once the record names an archive, "
                     f"fetch it: {fetch_command}")
    said_repair = str(repair.get("message") or "").strip()
    rest = " ; ".join(steps)
    account = {key: said[key] for key in (
        "schema", "state", "runId", "runDirectory", "checkedAt", "reason",
        "reasons", "affectedFiles", "affectedFilesTruncated", "repair",
        "retry") if key in said}
    # As the record lists them: on the runner, and not the run's evidence.
    # This client never fetches one as it.
    withheld = said.get("withheld")
    # Each by its path and digest, and why: the list of what its archive
    # held is the runner's to compare with, and is not repeated here.
    account["withheld"] = [{key: value for key, value in one.items() if key != "entries"}
                           for one in (withheld if isinstance(withheld, list) else [])
                           if isinstance(one, dict) and one.get("bundlePath")]
    return {
        "state": "pending" if retrying else "refused",
        "reason": (f"job {job_id} [{status}]: its evidence is "
                   + ("not ready yet" if retrying else f"not ready ({state})")
                   + f": {why}"),
        "repair": ((said_repair + " ") if said_repair else "")
                  + rest[:1].upper() + rest[1:],
        "facts": {"evidenceReadiness": account},
    }


def _evidence_conflict(conflict: dict, *, job_id: str, record: dict) -> dict:
    """How this client answers a job whose record names one archive path
    under two digests: the same shape as :func:`_evidence_not_ready`, always
    a refusal. Nothing is fetched, and no answer says to submit the study
    again: the run is on the runner, and its record is what disagrees."""
    result = record.get("result") if isinstance(record.get("result"), dict) else {}
    directory = next((place["runDirectory"] for place in (
        result, result.get("runResult"), result.get("result"))
        if isinstance(place, dict) and isinstance(place.get("runDirectory"), str)
        and place["runDirectory"]), None)
    digests = [str(digest) for digest in conflict.get("bundleSha256") or []]
    return {
        "state": "refused",
        "why": "its record names one archive under two digests",
        "reason": (f"job {job_id} [{record.get('status')}]: its record names "
                   f"one archive ({conflict.get('bundlePath')}) under "
                   f"{len(digests)} digests ("
                   + ", ".join(f"{digest[:12]}…" for digest in digests)
                   + "), and nothing on it says which bytes are the run's "
                     "evidence. Nothing was fetched"),
        "repair": ("The run is on the runner, and nothing here calls for a "
                   "new submission. Have the archive checked against the "
                   "run where it is, which brings the record into line "
                   "with what is on disk, then fetch it again. On the "
                   "runner's machine: "
                   + (f"steerlab-server bundle evidence {directory}"
                      if directory else
                      "steerlab-server bundle evidence <the run's directory>")),
        "facts": {"evidenceConflict": {"bundlePath": conflict.get("bundlePath"),
                                       "bundleSha256": digests}},
    }


def _note(stage: str, line: str) -> None:
    """One line per stage transition, on stderr in BOTH modes.

    stderr because under ``--json`` stdout carries exactly one document, and
    because a composite that runs for hours with nothing on the terminal is
    indistinguishable from a hung one.
    """
    sys.stderr.write(f"run[{stage}]: {line}\n")
    sys.stderr.flush()


def _record(stages: dict, stage: str, state: str, **facts) -> None:
    stages[stage] = {"stage": stage, "state": state,
                     **{k: v for k, v in facts.items() if v is not None}}


def _die(stages: dict, stage: str, *, code: str, reason: str, repair: str,
         state: str = "refused", common: dict | None = None,
         gate: str | None = None, facts: dict | None = None,
         stage_facts: dict | None = None,
         next_action: dict | None = None,
         submission: dict | None = None) -> "ClientRefusal":
    """Build the typed refusal for a stage that declined or broke.

    ``submission`` is what the thrower knows about the job when the stage
    table cannot say it (:func:`_submission_after`).

    Returned rather than raised so the call site reads ``raise _die(…)`` and
    the control flow is visible at the point it happens.
    """
    _record(stages, stage,
            STAGE_FAILED if state == "failed" else STAGE_REFUSED,
            **(stage_facts or {}))
    refusal = ClientRefusal(
        code=code, reason=reason, repair_action=repair, state=state, gate=gate,
        payload={**(common or {}), **(facts or {}),
                 "failedStage": stage, "stages": _stage_table(stages)})
    if next_action is not None:
        refusal.payload["nextAction"] = next_action
    _say_what_was_done(refusal, stages,
                       unknown=code == SUBMIT_OUTCOME_UNKNOWN_CODE,
                       submission=submission)
    return refusal


#: The stages of ``run`` that leave something behind once they finish: a
#: bundle in the workspace, a copy of it on the runner, a job, evidence
#: fetched, a run imported, and a provenance record.
RUN_STAGES_THAT_WRITE: tuple[str, ...] = ("package", "upload", "submit",
                                          "evidence", "import", "provenance")


def _submission(stages: dict, *, unknown: bool = False) -> dict:
    """What ``run`` did about a job, said in every answer it gives: its
    result, a detachment, and every refusal (external review 2026-12-18, R7).

    ``state`` is one of five. ``submitted``: this command created the job
    ``jobId``. ``alreadySubmitted``: the runner answered with the job an
    earlier, identical command created, and created none. ``notSubmitted``:
    no request to create a job was sent. ``refused``: the request was sent
    and the runner answered it with a refusal or an error that names no job
    (the answer is the envelope's ``error``). ``unknown``: the request was
    sent and its answer was lost, or was a success that names no job, so a
    job may exist. A caller decides
    whether a repeat is safe from this, never from ``changed`` alone: only
    ``notSubmitted`` says a repeat creates the first job."""
    submit = stages.get("submit") or {}
    job_id = submit.get("jobId")
    if submit.get("state") == STAGE_OK and job_id:
        return {"state": ("alreadySubmitted" if submit.get("alreadySubmitted")
                          else "submitted"),
                "jobId": job_id,
                **({"dryRun": True} if submit.get("dryRun") else {})}
    if submit.get("state") == STAGE_OK:
        # Answered as a success and no id on record: a job may exist.
        return {"state": "unknown"}
    return {"state": "unknown" if unknown else "notSubmitted"}


def _submission_after(exc: BaseException, failed_stage: str | None,
                      runner_api) -> dict | None:
    """What a runner error says about the job when it stopped the submit
    stage, or None when the stage table says it all.

    The submit stage is not recorded ``ok`` on any throw, and "not ok" is
    not "no job". The adapter refuses a submission whose command lacks a
    re-read AFTER the runner created the job, and names it
    (``confirm_reread``): that job exists. An answer from the runner that is
    not a success is a refusal that names no job. Everything else that
    reaches here was raised before the request was sent (a lost answer is
    ``SubmitOutcomeUnknown``, which has its own refusal)."""
    if failed_stage != "submit":
        return None
    detail = getattr(exc, "detail", None)
    job_id = detail.get("jobId") if isinstance(detail, dict) else None
    if job_id:
        return {"state": "submitted", "jobId": job_id}
    if isinstance(exc, runner_api.RunnerHTTPError):
        return {"state": "refused", "status": exc.status}
    return None


def _wrote(stages: dict, submission: dict) -> list:
    """The stages that finished and left something behind. ``submit`` is one
    of them only when this command created the job: a repeat the runner
    answered with an earlier job created none."""
    wrote = [stage for stage in RUN_STAGES_THAT_WRITE
             if (stages.get(stage) or {}).get("state") == STAGE_OK]
    created = submission.get("state") == "submitted"
    if created and "submit" not in wrote:
        wrote.insert(sum(stage in wrote for stage in ("package", "upload")), "submit")
    if not created and "submit" in wrote:
        wrote.remove("submit")
    return wrote


def _say_what_was_done(exc: BaseException, stages: dict, *,
                       unknown: bool = False,
                       submission: dict | None = None) -> None:
    """Put on a throw from ``run`` what the command had already done.

    A refusal used to answer ``changed: false`` whatever had happened before
    it: a held merge, met after the study was uploaded and its job created,
    read as a command that did nothing. ``changed`` is true once any stage
    that writes has finished (``RUN_STAGES_THAT_WRITE``), here or on the
    runner, and when a submission's answer was lost. ``result.wrote`` names
    those stages and ``result.submission`` says what became of the job."""
    said = submission or _submission(stages, unknown=unknown)
    wrote = _wrote(stages, said)
    exc.run_changed = bool(wrote) or said["state"] == "unknown"   # type: ignore[attr-defined]
    exc.run_wrote = wrote                                         # type: ignore[attr-defined]
    exc.run_submission = said                                     # type: ignore[attr-defined]
    if isinstance(exc, ClientRefusal):
        exc.payload.setdefault("submission", said)
        exc.payload.setdefault("wrote", wrote)


def _same_command(invocation: Invocation) -> str:
    """This invocation as a command a person or an agent can run again, with
    every flag it was given and the workspace it ran in (issue #11): the
    submission key is derived from all of them, so "the same command" must
    mean exactly that. It carries no secret: this client takes a token only
    by path or environment, never as a value."""
    import shlex
    spec = invocation.spec
    words = [PROGRAM]
    if invocation.workspace_root:
        words += [ROOT_FLAG, invocation.workspace_root]
    words.append(spec.family)
    if spec.family not in SOLO_FAMILIES:
        words.append(spec.verb)
    words += [str(p) for p in invocation.positionals]
    for flag, values in invocation.flags.items():
        if flag in spec.boolean_flags:
            words.append(flag)
            continue
        for value in values:
            words += [flag, str(value)]
    if invocation.json:
        words.append(JSON_FLAG)
    if invocation.out_path:
        # Where the document goes: kept, so the repeat writes where the first
        # did. It is not sent to the runner, so the key does not see it.
        words += [OUT_FLAG, invocation.out_path]
    return " ".join(shlex.quote(word) for word in words)


def _retry_once(call, *, transport_error, stage: str):
    """Run an IDEMPOTENT call, retrying once on a transport error.

    Only upload and download reach this. Upload lands in a server-minted
    staging directory, so a retry costs disk and produces a second path, never
    a second effect; download is a GET whose write is temp → verify → move.
    ``submit`` is deliberately NOT reachable from here — see
    :data:`SUBMIT_OUTCOME_UNKNOWN_CODE`.
    """
    try:
        return call()
    except transport_error as first:
        _note(stage, f"transport error ({first.reason}) — retrying once; this "
                     "call is idempotent")
        return call()


def _refuse_unexecutable(stages: dict, *, study_verb: str,
                         executor: str | None, dry_run: bool,
                         capabilities: dict, identity: dict,
                         common: dict) -> None:
    """The capability gate, BEFORE any upload.

    What the runner OFFERS is named in every refusal here, because "unsupported"
    with no roster beside it sends the reader to a different machine to find
    out what they should have typed.
    """
    scheduler = capabilities.get("schedulerMode")
    offers = {"schedulerMode": scheduler,
              "serverRole": capabilities.get("serverRole"),
              "availableJobTypes": capabilities.get("availableJobTypes"),
              "engineVersion": identity.get("engineVersion"),
              "studyVerbs": list(RUN_STUDY_VERBS)}

    if study_verb not in RUN_STUDY_VERBS:
        raise _die(
            stages, "capabilities", code=RUNNER_CANNOT_EXECUTE_CODE,
            reason=(f"no runner executes a study verb {study_verb!r} — "
                    f"submit-bundle takes: {', '.join(RUN_STUDY_VERBS)}"),
            repair=(f"{PROGRAM} run <experiment> --runner <url> --verb "
                    f"{DEFAULT_STUDY_VERB}  (the default; the roster above is "
                    "the whole vocabulary the submit route accepts)"),
            common=common, facts={"runnerOffers": offers},
            stage_facts={"requestedVerb": study_verb})

    if executor is not None and executor not in RUN_EXECUTORS:
        raise _die(
            stages, "capabilities", code=RUNNER_CANNOT_EXECUTE_CODE,
            reason=(f"unknown executor {executor!r} — a runner schedules "
                    f"{' or '.join(RUN_EXECUTORS)}"),
            repair=f"--executor {'|'.join(RUN_EXECUTORS)}",
            common=common, facts={"runnerOffers": offers},
            stage_facts={"requestedExecutor": executor})

    # The submit route's own rule, read one hop earlier: a Slurm submission
    # against a runner that is not configured for Slurm refuses THERE, after
    # the archive has been uploaded and staged. Reading `schedulerMode` costs
    # one GET that has already happened.
    effective = executor or scheduler
    if effective == "slurm" and scheduler != "slurm" and not dry_run:
        raise _die(
            stages, "capabilities", code=RUNNER_CANNOT_EXECUTE_CODE,
            reason=(f"this runner schedules {scheduler!r}, not 'slurm' — a "
                    "Slurm study submission needs STEERLAB_EXECUTOR=slurm on "
                    "the RUNNER, and nothing the client sends changes that"),
            repair=("--executor local (what this runner offers), or point "
                    "--runner at a Slurm-configured engine. `--dry-run` is "
                    "accepted against any runner, because it schedules "
                    "nothing."),
            common=common, facts={"runnerOffers": offers},
            stage_facts={"requestedExecutor": effective,
                         "runnerSchedulerMode": scheduler})


def _poll_to_terminal(client, job_id: str, *, deadline: float):
    """Watch one job until it stops moving. Returns ``(record, disposition)``.

    ``disposition`` is ``"terminal"``, ``"interrupted"`` (SIGINT) or
    ``"deadline"``. Every poll is one cheap ``GET /api/jobs/{id}``; the
    interval starts at :data:`POLL_INTERVAL_START` and backs off gently to
    :data:`POLL_INTERVAL_CAP`, so a ten-second job stays responsive and an
    eight-hour job is not asked twenty-eight thousand times.

    **SIGINT detaches; it does not cancel.** A composite that killed a running
    cluster job because somebody pressed ctrl-c in a terminal would be
    destroying work it did not do and cannot give back. The handler is
    installed for the duration of the WAIT only, and restored afterwards, so
    an interrupt anywhere else in this process behaves exactly as it always
    did. Installing it can fail (this is only legal on the main thread); a
    library caller polling from a worker thread simply gets the deadline.
    """
    import signal
    import time

    interrupted: list = []

    def _catch(signum, _frame):     # pragma: no cover - exercised by signal
        interrupted.append(signum)

    previous = None
    installed = False
    try:
        previous = signal.signal(signal.SIGINT, _catch)
        installed = True
    except (ValueError, OSError, AttributeError):    # not the main thread
        installed = False

    try:
        limit = time.monotonic() + float(deadline)
        interval = POLL_INTERVAL_START
        record = client.job(job_id)
        while True:
            if interrupted:
                return record, "interrupted"
            if str(record.get("status") or "") in JOB_TERMINAL_STATUSES:
                return record, "terminal"
            if time.monotonic() >= limit:
                return record, "deadline"
            # Sliced, because PEP 475 makes `time.sleep` RESUME after a
            # handled signal rather than return early: a single 30-second
            # sleep would swallow the ctrl-c for half a minute.
            slept = 0.0
            while slept < interval and not interrupted:
                step = min(0.1, interval - slept)
                time.sleep(step)
                slept += step
            interval = min(interval * POLL_BACKOFF, POLL_INTERVAL_CAP)
            record = client.job(job_id)
    finally:
        if installed:
            signal.signal(signal.SIGINT, previous)


def _download_evidence(client, *, reference: dict, destination: str,
                       temp_path: str | None, max_bytes: int | None) -> dict:
    """Fetch and verify one evidence archive. Verify-then-move is the
    adapter's; the retry is this machine's, and it is safe for the reason
    :func:`_retry_once` gives."""
    from .client import runner as runner_api
    return _retry_once(
        lambda: client.download_bundle(
            remote_path=reference["bundlePath"],
            expected_sha256=reference.get("bundleSha256") or "",
            destination=destination, temp_path=temp_path,
            max_bytes=max_bytes),
        transport_error=runner_api.RunnerUnreachable, stage="evidence")


#: What the provenance record says about itself, in prose, once. The house
#: pattern (``adjudication.NOTE``): a stamp a reader meets in six months has to
#: explain its own standing without the commit message that created it.
PROVENANCE_NOTE = (
    "Remote execution provenance. This run directory was produced by a RUNNER "
    "and imported into this workspace by `steerlab run`. The record is "
    "ADDITIVE and client-side: the frozen study, its manifest, its pins and "
    "every hash in them are untouched by it, nothing here is inside any "
    "content hash, and no file under experiments/ was written. It answers the "
    "question the imported bytes cannot — WHICH engine produced them, from "
    "WHICH bundle, under WHICH job — so a result can be traced back to the "
    "machine that computed it. The runner's bearer token is never recorded; "
    "runner.tokenPresent says only whether one was presented.")


def _provenance_document(*, experiment: str, manifest_facts: dict,
                         runner: dict, bundle: dict, job: dict,
                         evidence: dict | None, outcome: str,
                         timestamps: dict,
                         evidence_advisory: dict | None = None) -> dict:
    """The ADDITIVE record :data:`PROVENANCE_FILENAME` carries.

    Sorted keys on the wire, full digests (an elided hash in a provenance
    record is a provenance hole), and a closed shape: everything here is a
    fact this client observed itself or read out of a document it verified.
    ``evidence_advisory``: what the runner's record said about the archive
    when it was imported (``runner.evidence_advisory``), kept with the run
    so it is still said when the workspace is opened again; the key is
    present only when the record said something.
    """
    from . import __version__
    document = {
        "schemaVersion": PROVENANCE_SCHEMA,
        "kind": "remoteExecution",
        "note": PROVENANCE_NOTE,
        "client": {"program": PROGRAM, "role": ROLE, "version": __version__,
                   "engine": envelope.ENGINE},
        "experiment": experiment,
        "manifest": manifest_facts,
        "runner": runner,
        "runBundle": bundle,
        "job": job,
        "evidence": evidence,
        "outcome": outcome,
        "timestamps": timestamps,
    }
    if evidence_advisory is not None:
        document["evidenceAdvisory"] = evidence_advisory
    return document


def _write_provenance(run_directory: str, document: dict) -> str | None:
    """Land the record beside the run it describes, exclusively.

    ``O_EXCL``: this file is written once, as part of the landing write, and a
    second ``run`` that somehow reached the same directory must not rewrite
    the first one's provenance. In practice it cannot happen — the importer
    refuses to overwrite an existing member long before this — which is
    exactly why the guard is cheap to keep.

    Returns the path, or ``None`` when there was no run directory to stamp.
    """
    if not run_directory or not os.path.isdir(run_directory):
        return None
    path = os.path.join(run_directory, PROVENANCE_FILENAME)
    payload = json.dumps(document, indent=2, sort_keys=True) + "\n"
    try:
        handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return None
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        stream.write(payload)
    return path


def _spoken_list(words) -> str:
    """``a``, ``a and b``, ``a, b, and c`` — the Oxford comma, once."""
    words = list(words)
    if len(words) < 3:
        return " and ".join(words)
    return ", ".join(words[:-1]) + f", and {words[-1]}"


def _validate_step(name: str, runner_url: str) -> str:
    """The one command that validates a draft on a runner. Written once,
    because three refusals and the guide all name it."""
    return f"{PROGRAM} run {name} --runner {runner_url} --verb validate"


def _route_to_frozen(name: str, runner_url: str, study_verb: str) -> str:
    """The commands that take THIS draft to the step that was refused.

    Read from the draft, not recited: a study with a concept or a condition
    owes validation evidence before it can freeze, and this client can only
    get that from a runner — so when the evidence is not in the workspace yet,
    the first command is the validation, on the runner the caller already
    named. A study that owes none goes straight to freeze.
    """
    from .experiment import experiment_store as store

    measured = f"{PROGRAM} run {name} --runner {runner_url}" + (
        "" if study_verb == DEFAULT_STUDY_VERB else f" --verb {study_verb}")
    freeze = f"{PROGRAM} experiment freeze {name}"
    try:
        readiness = store.validate_evidence_readiness(name)
    except Exception:   # noqa: BLE001 — a repair sentence must never be why a
        # refusal fails to print; the general route below is still true.
        readiness = {"needed": False}
    if readiness.get("needed") and not readiness.get("satisfied"):
        return (f"{_validate_step(name, runner_url)}  (a draft is accepted "
                "for this step; the validation evidence comes home into this "
                f"workspace and is what freeze checks), then {freeze}, then "
                f"{measured}")
    return (f"{PROGRAM} experiment verify {name}, then {freeze}  (the gates "
            "it must clear are named in the refusal if it declines), then "
            f"{measured}")


def _adoption_advisory(adoption: dict | None) -> dict | None:
    """The advisory for what importing a run did to the local draft's model
    revision, or ``None`` when it did nothing worth saying.

    A runner that loads a model for a draft with no pinned revision pins the
    commit it resolved into ITS copy and stamps the evidence with it; the
    importer offers that pin to the same-named local draft
    (``experiment_store.adopt_evidence_revision``). Adopting changes the
    manifest, so it is said out loud; a conflict is a warning, because the
    evidence then certifies a different commit from the one this draft pins.
    Same two codes the Mac command line uses for the same event.
    """
    if not isinstance(adoption, dict):
        return None
    outcome = adoption.get("outcome")
    name = adoption.get("experiment")
    if outcome == "adopted":
        return envelope.advisory(
            "revisionAdoption",
            f"pinned model revision {adoption.get('revision')} into the draft "
            f"'{name}': the commit the runner resolved when it loaded the "
            "model, read from the run that came home")
    if outcome == "conflict":
        return envelope.advisory(
            "revisionAdoptionWarning",
            f"'{name}' pins model revision {adoption.get('localRevision')}, "
            f"but this run used {adoption.get('evidenceRevision')}. Nothing "
            "was changed; the run is evidence about the other commit")
    if outcome == "modelMismatch":
        return envelope.advisory(
            "revisionAdoptionWarning",
            f"'{name}' declares model {adoption.get('localModel')}, but this "
            f"run used {adoption.get('evidenceModel')}. Nothing was changed")
    if outcome == "saveFailed":
        return envelope.advisory(
            "revisionAdoptionWarning",
            f"could not pin the runner's model revision into '{name}': "
            f"{adoption.get('message')}")
    return None


def _draft_step_report(name: str, study_verb: str, *,
                       run_directory: str | None, runner_url: str) -> dict:
    """What a draft's pre-freeze step brought home, and what comes next.

    Returns ``{"facts", "advisories", "nextAction"}``. Only called for a
    study that was a draft when it was handed over and whose evidence was
    imported.

    For ``validate`` the facts are the ones the engine's own ``experiment
    validate`` reports, under the same keys (``validation[]``, ``vacuous``,
    ``vacuousConcepts[]`` — read back out of the run directory by the same
    reader), plus ``validateEvidence``: whether freeze's gate of that name is
    now satisfied, asked of the store that owns the gate. A validation that
    scored no held-out probe exits 0 on the runner and looks the same on the
    surface; saying so here is the difference between finding out now and
    finding out from the freeze refusal.
    """
    from . import cli_payloads
    from .experiment import experiment_store as store

    facts: dict = {}
    advisories: list = []
    if study_verb != "validate" or not run_directory:
        return {"facts": facts, "advisories": advisories,
                "nextAction": envelope.next_action(
                    f"run {name} --runner {runner_url} --verb validate",
                    detail=("the extracted vectors are in the imported run "
                            "directory. Validation is the step whose evidence "
                            "freeze checks; the study is still a draft"))}

    report = cli_payloads.validation_payload(name, run_directory)
    facts["vacuous"] = bool(report.get("vacuous"))
    if "vacuousConcepts" in report:
        facts["vacuousConcepts"] = report["vacuousConcepts"]
    if report.get("validation"):
        facts["validation"] = report["validation"]
    for concept in report.get("vacuousConcepts") or []:
        advisories.append(envelope.advisory(
            "vacuousValidation",
            f"no held-out probe was scored for '{concept}' — this evidence "
            "will NOT satisfy freeze's validateEvidence gate"))
    for score in report.get("validation") or []:
        if score.get("atOrBelowChance"):
            advisories.append(envelope.advisory(
                "probeAtChanceFloor",
                cli_payloads.probe_advisory_detail(score)))

    readiness = store.validate_evidence_readiness(name)
    facts["validateEvidence"] = readiness
    document = store.load_raw(name)
    needs_prompts = (
        (document.get("studyKind") or "modelOutput") != "multiAgent"
        and not document.get("taskPromptsFile"))
    if readiness.get("satisfied") and needs_prompts:
        # Freeze would succeed — and leave a study that cannot be measured:
        # the run reads its items from pinned task prompts, freeze does not
        # ask for them, and a frozen study cannot gain them. Said now, while
        # the study is still a draft. Pinning prompts does not disturb the
        # validation evidence; its scope does not include them.
        facts["taskPromptsPinned"] = False
        next_action = envelope.next_action(
            f"experiment inspect {name}",
            detail=("the validation evidence satisfies freeze's "
                    "validateEvidence gate, but this draft pins no task "
                    "prompts, and the measured run reads its items from "
                    "them. Freeze does not check for them and a frozen study "
                    "cannot gain them, so pin them first: inspect prints the "
                    f"manifest digest for {PROGRAM} experiment import-prompts "
                    f"{name} --file <items.jsonl> --manifest-sha256 <digest>. "
                    f"Then {PROGRAM} experiment freeze {name}"))
    elif readiness.get("satisfied"):
        next_action = envelope.next_action(
            f"experiment freeze {name}",
            detail=("the validation evidence is in this workspace and matches "
                    "the draft's pins, so freeze's validateEvidence gate is "
                    "satisfied. Freezing is one-way. The measured run comes "
                    f"after it: {PROGRAM} run {name} --runner {runner_url}"))
    elif readiness.get("present"):
        next_action = envelope.next_action(
            f"run {name} --runner {runner_url} --verb validate",
            requires_human=True,
            detail=("the validation that came home scored no held-out probe "
                    "for at least one concept, so it will not satisfy freeze "
                    "(result.validateEvidence.problem names the files). "
                    "Author them, attach those concepts again, then validate "
                    "again — validating without them repeats this result"))
    else:
        next_action = envelope.next_action(
            f"experiment verify {name}",
            detail=("the validation that came home does not match this "
                    "draft's pins — a pin changed after the bundle was "
                    "packaged, or the runner used a different model revision "
                    "(result.revisionAdoption). Check the pins, then validate "
                    f"again: {_validate_step(name, runner_url)}"))
    return {"facts": facts, "advisories": advisories,
            "nextAction": next_action}


def _run(invocation: Invocation) -> CLIResult:
    """``steerlab run``, with one promise kept on every way out: a throw
    says what became of the job (:func:`_say_what_was_done`). A refusal
    raised before the first stage (a missing ``--runner``, a mistyped study)
    carries no stage table; nothing was written and nothing was sent, and it
    says so in the same words as the rest."""
    try:
        return _run_whole(invocation)
    except Exception as exc:   # noqa: BLE001 — re-raised as it was
        if getattr(exc, "run_submission", None) is None:
            _say_what_was_done(exc, {})
        raise


def _run_whole(invocation: Invocation) -> CLIResult:
    """``steerlab run <experiment> --runner <url>`` — the whole machine.

    The stages, their order, and what each one is allowed to do are
    :data:`RUN_STAGES` and ``docs/PORTABILITY-CONTRACTS.md`` §10.
    """
    import time

    from .client import runner as runner_api
    from .experiment import bundles, lifecycle_gates
    from .experiment import experiment_store as store
    from .experiment.manifest import Manifest

    spec = invocation.spec
    args = invocation.positionals
    _require(args, 1, spec)
    name = args[0]

    stages: dict = {}
    started_at = time.time()

    base_url = invocation.one("--runner")
    if not base_url:
        raise ClientRefusal(
            code=RUNNER_USAGE_CODE,
            reason="run needs --runner <url>: which engine should execute it?",
            repair_action=(
                f"{PROGRAM} run {name} --runner http://127.0.0.1:8080  (start "
                f"one with `{PROGRAM} runner serve`, which prints its URL)"),
            payload={"experiment": name, "stages": _stage_table(stages)})
    # Normalized BEFORE `common` is built: this string becomes the envelope's
    # `runner` key and the provenance record's `runner.url`, both of which are
    # written once and read forever.
    base_url = _normalized_runner_url(
        runner_api, base_url,
        payload={"experiment": name, "stages": _stage_table(stages)})

    study_verb = (invocation.one("--verb") or DEFAULT_STUDY_VERB).strip()
    # `--reread-choices`: an analysis option, refused for any other step
    # before anything is built or sent.
    reread_choices = invocation.has("--reread-choices")
    _require_reread_verb(reread_choices, study_verb,
                         payload={"experiment": name, "stages": _stage_table(stages)})
    # `--source`: the completed run on the runner to analyze or evaluate,
    # checked here, before anything is built or sent (`_run_wire` sends it).
    _source_run(invocation, study_verb,
                payload={"experiment": name, "stages": _stage_table(stages)})
    executor = default_executor(
        (invocation.one("--executor") or "").strip() or None, study_verb)
    dry_run = invocation.has("--dry-run")
    package_evidence = not invocation.has("--no-evidence")
    waiting = not invocation.has("--no-wait")
    wait_deadline = _runner_float(invocation, "--timeout", RUN_WAIT_DEADLINE)
    # Absent, the adapter's own budgets apply: a minute for an ordinary
    # request, and an hour for the submit, which a server answers only after
    # measuring every task prompt (issue #11). Given, it is every request's.
    request_timeout = (_runner_float(invocation, "--request-timeout",
                                     runner_api.DEFAULT_TIMEOUT)
                       if invocation.one("--request-timeout") is not None
                       else None)
    max_bytes = _runner_int(invocation, "--max-bytes", None)
    evidence_out = invocation.one("--evidence-out")

    # ---- stage 1: the LOCAL study ------------------------------------------
    #
    # Light verbs, against the workspace, before anything is built or sent.
    # `Manifest.load` raises FileNotFoundError for a mistyped name, which
    # `_envelope_for_exception` already turns into a 66 naming the study.
    manifest = Manifest.load(name)
    document = store.load_raw(name)
    status = str(document.get("status") or "draft")
    manifest_facts = {
        "status": status,
        "contentHash": manifest.content_hash(),
        "freezeHash": document.get("freezeHash"),
        "freezeForced": bool(document.get("freezeForced")),
        "modelID": document.get("modelID"),
        "modelRevision": document.get("modelRevision"),
    }
    # `studyVerb`, not `verb`: the envelope's own top-level `verb` is this
    # binary's ("run"), and two different meanings for one key in one document
    # is how a dispatching agent picks the wrong one.
    common = {"experiment": name, "runner": base_url,
              "studyVerb": study_verb, "executor": executor}

    # A DRAFT may leave the workspace for the two steps that come before
    # freeze (:data:`DRAFT_STUDY_VERBS`), and for nothing else. The rule is
    # asked of the VERB, not of a flag: there is no `--allow-draft`, because
    # the measured run of a draft is never what anybody means.
    drafted = status == "draft" and study_verb in DRAFT_STUDY_VERBS
    if status != "frozen" and not drafted:
        raise _die(
            stages, "load", code=NOT_FROZEN_CODE,
            reason=(f"'{name}' is {status!r}, not frozen, and the "
                    f"'{study_verb}' step needs a frozen study: it hands the "
                    "study to a machine that will execute it and stamp the "
                    "result with its identity, and a draft has no freeze hash "
                    "for that citation to rest on. A draft can go to a runner "
                    "for the steps that come before freeze: "
                    f"{_spoken_list(DRAFT_STUDY_VERBS)}"),
            repair=_route_to_frozen(name, base_url, study_verb),
            common=common, facts={"draftVerbs": list(DRAFT_STUDY_VERBS)},
            stage_facts={"status": status})

    violations = manifest.verify(None)
    if violations:
        for violation in violations:
            print(f"VIOLATION: {violation}")
        # The same naming `experiment verify` uses: `pinDrift` when bytes
        # changed, and the declaration's own code when they did not.
        from .experiment import verification_refusal
        load_gate = verification_refusal.gate(violations)
        raise _die(
            stages, "load", code=load_gate, gate=load_gate,
            reason=((f"{len(violations)} pinned input(s) of {name!r} no longer "
                     "match their hashes — the bundle would carry a study that "
                     "is not the one on disk")
                    if load_gate == lifecycle_gates.PIN_DRIFT else
                    (f"{name!r} did not verify, so it cannot be handed to a "
                     f"runner: {len(violations)} problem(s) in its declared "
                     "settings (each is listed in result.violations)")),
            repair=verification_refusal.repair(name, violations,
                                               program=PROGRAM),
            common=common, facts={"violations": list(violations)},
            stage_facts={"status": status})

    # A study frozen under an older release still verifies, but a step that
    # runs it is refused at temperature 0 with several seeds (public issue
    # #9). Refused here, before anything is uploaded, so even a runner from
    # before the rule is never reached. Swift twin:
    # `SubstrateRouting.greedySeedListSubmissionRefusal`.
    from .experiment import sampling as _seed_rule
    greedy = _seed_rule.submission_greedy_seed_list_problem(manifest,
                                                            study_verb)
    if greedy:
        raise _die(
            stages, "load", code=lifecycle_gates.STUDY_DECLARATION,
            gate=lifecycle_gates.STUDY_DECLARATION, reason=greedy,
            repair=_seed_rule.greedy_seed_list_repair(
                name, frozen=status != "draft"),
            common=common, stage_facts={"status": status})
    # …and so is one whose attached agent arms break a settings-only rule
    # (public issues #16, #17), or with a condition's steering slot at a
    # layer its vector will not have: refused here, before anything is
    # uploaded.
    if _seed_rule.submission_runs_the_study(manifest, study_verb):
        from .experiment import study_admission as _admission
        arm_refusal = (_admission.agent_arm_refusal(manifest, None)
                       or _admission.slot_layer_refusal(manifest, None))
        if arm_refusal is not None:
            raise _die(
                stages, "load", code=lifecycle_gates.STUDY_DECLARATION,
                gate=lifecycle_gates.STUDY_DECLARATION, reason=str(arm_refusal),
                repair=arm_refusal.repair_action, common=common,
                stage_facts={"status": status})

    # The measured run reads its items from the pinned task prompts, and this
    # client's submission carries no other prompt file. Freeze does not ask
    # for task prompts (a multi-agent study has none), so a study can freeze
    # without them — and the runner then refuses the run after the bundle has
    # been uploaded and scheduled. Checked here instead, with the engine's
    # own sentence and repair.
    if (study_verb == DEFAULT_STUDY_VERB
            and manifest.study_kind != "multiAgent"
            and not manifest.task_prompts_file):
        from .experiment import task_inputs
        missing = task_inputs.no_task_prompts_refusal(manifest)
        raise _die(
            stages, "load", code=lifecycle_gates.MISSING_PREREQUISITE,
            gate=lifecycle_gates.MISSING_PREREQUISITE, reason=str(missing),
            repair=lifecycle_gates.repair_of(missing), common=common,
            stage_facts={"status": status})

    # Custom code: an intervention policy's expert provider is Python the
    # engine runs with the researcher's permissions. A step that can execute
    # the study's agents does not leave the workspace until someone has
    # acknowledged each provider's source hash here. Narrow on purpose:
    # providers only, executing steps only, and never a dry run, which
    # executes nothing.
    from .experiment import custom_code
    from .experiment import paths as workspace_paths
    workspace_root = workspace_paths.project_root()
    if not dry_run:
        unacknowledged = custom_code.run_refusal(
            document, workspace_root, study=name, verb=study_verb,
            program=PROGRAM)
        if unacknowledged is not None:
            raise _die(
                stages, "load", code=custom_code.GATE, gate=custom_code.GATE,
                reason=str(unacknowledged),
                repair=unacknowledged.repair_action, common=common,
                facts=unacknowledged.facts, stage_facts={"status": status})
    try:
        carried = custom_code.status(document, workspace_root)
    except custom_code.CustomCodeError as exc:
        # Reached only by a step the gate does not hold (a dry run, or a step
        # that runs no agent): a damaged record must not stop it, and the
        # provenance says the acknowledgement could not be read.
        carried = [{**provider, "acknowledged": None, "recordProblem": str(exc)}
                   for provider in custom_code.providers(document, workspace_root)]
    if carried:
        # The provenance record beside the run then shows which custom code
        # ran and who acknowledged it, and when.
        manifest_facts["customCode"] = carried

    _record(stages, "load", STAGE_OK, experiment=name, status=status,
            experimentContentHash=manifest_facts["contentHash"],
            freezeHash=manifest_facts["freezeHash"])
    _note("load", f"{name!r} is frozen and every pin verifies"
          if not drafted else
          f"{name!r} is a draft and every pin verifies; {study_verb} is a "
          "step that comes before freeze, so a draft is accepted")

    # A study whose seeds an engine from before issue #3 would choose
    # differently: refused at the capability stage when the runner does not
    # advertise the fix.
    from .experiment import prompt_reading, sampling
    seed_rule_changed = sampling.submission_needs_declared_seed_policy(
        manifest, study_verb)
    # A study an engine from before review round 3 of issue #9 would refuse
    # after its model load: refused at the same stage, for the same reason.
    greedy_rules_refusal = (
        sampling.greedy_rules_submission_refusal(manifest, base_url)
        if sampling.submission_needs_greedy_rules(manifest, study_verb)
        else None)
    # A declared prompt reading an older engine would ignore (issue #6):
    # refused at the same stage, for the same reason.
    reading_declared = prompt_reading.submission_needs_capability(
        manifest, study_verb)
    # A panel an engine from before issue #15 would run differently (it
    # passed reasoning on): refused at the same stage, for the same reason.
    from .experiment import multi_agent as _multi_agent
    panel_rule_changes = _multi_agent.submission_panel_rule_changes(
        manifest, study_verb, workspace_root)
    try:
        outcome = _run_machine(
            invocation, stages=stages, common=common, name=name,
            manifest_facts=manifest_facts, base_url=base_url,
            study_verb=study_verb, executor=executor, dry_run=dry_run,
            package_evidence=package_evidence, waiting=waiting,
            wait_deadline=wait_deadline, request_timeout=request_timeout,
            max_bytes=max_bytes, evidence_out=evidence_out,
            started_at=started_at, runner_api=runner_api, bundles=bundles,
            seed_rule_changed=seed_rule_changed,
            greedy_rules_refusal=greedy_rules_refusal,
            reading_declared=reading_declared,
            panel_rule_changes=panel_rule_changes)
    except ClientRefusal as exc:
        if "submission" not in exc.payload:
            # Raised by a helper and not through `_die`: it says the same.
            _say_what_was_done(exc, stages,
                               unknown=exc.code == SUBMIT_OUTCOME_UNKNOWN_CODE)
        raise
    except KeyboardInterrupt:
        if _first_unfinished(stages) != "submit":
            raise
        # Interrupted between the upload and the runner's answer to the
        # submission, which on a cluster can take as long as the runner
        # measures the study. Whether the job exists is exactly what is not
        # known, and leaving with no document said nothing about it. Answered
        # as a lost answer is: `pending`, with the repair to look first.
        again = _same_command(invocation)
        raise _die(
            stages, "submit", code=SUBMIT_OUTCOME_UNKNOWN_CODE, state="pending",
            reason=(f"interrupted while the submit request to {base_url} was "
                    "unanswered — a job MAY have been created, and the "
                    "runner may still be preparing it. Nothing was cancelled "
                    "and nothing was retried"),
            repair=(f"{PROGRAM} runner jobs --runner {base_url}  (look first; "
                    "the job usually appears within a few minutes). Only if "
                    "none appears, run the same command again, "
                    f"`{again}`."),
            common=common,
            facts={"retried": False, "interrupted": True,
                   "sameCommand": again}) from None
    except Exception as exc:   # noqa: BLE001 — every throw keeps its TYPE and
        # gains the stage table. The translation stays in
        # `_envelope_for_exception` (a BundleError is still `bundleRefused`, a
        # missing file is still 66); all this adds is WHERE it happened, which
        # is the one thing a composite owes a caller that a single verb does
        # not.
        exc.run_stages = _stage_table(stages)                # type: ignore[attr-defined]
        exc.run_failed_stage = _first_unfinished(stages)     # type: ignore[attr-defined]
        # A throw while the job was being created, on a request that was
        # sent, is not "no job": its answer is what was lost.
        _say_what_was_done(
            exc, stages,
            unknown=(exc.run_failed_stage == "submit"
                     and bool(getattr(exc, "request_sent", True))))
        raise
    # Every answer names what became of the job, and the stages that wrote.
    outcome.payload.setdefault("submission", _submission(stages))
    outcome.payload.setdefault(
        "wrote", _wrote(stages, outcome.payload["submission"]))
    return outcome


def _first_unfinished(stages: dict) -> str | None:
    for stage in RUN_STAGES:
        if stage not in stages:
            return stage
    return None       # pragma: no cover - every stage recorded, nothing threw


def _run_machine(invocation: Invocation, *, stages: dict, common: dict,
                 name: str, manifest_facts: dict, base_url: str,
                 study_verb: str, executor: str | None, dry_run: bool,
                 package_evidence: bool, waiting: bool, wait_deadline: float,
                 request_timeout: float | None, max_bytes: int | None,
                 evidence_out: str | None, started_at: float,
                 runner_api, bundles,
                 seed_rule_changed: bool = False,
                 greedy_rules_refusal: tuple | None = None,
                 reading_declared: bool = False,
                 panel_rule_changes: list | None = []) -> CLIResult:
    """Stages 2–9. Split from :func:`_run` only so the stage-table decoration
    above has one place to sit."""
    import time

    from .experiment import paths

    workspace = paths.project_root()

    # ---- stage 2: package, locally -----------------------------------------
    meta = bundles.package_experiment(name, verb=study_verb)
    bundle_path = meta["bundlePath"]
    bundle_sha = meta["bundleSha256"]
    bundle_facts = {"path": bundle_path, "sha256": bundle_sha,
                    "entries": len(meta.get("entries") or []),
                    "experimentContentHash": meta.get("experimentContentHash")}
    _record(stages, "package", STAGE_OK, bundlePath=bundle_path,
            bundleSha256=bundle_sha,
            entries=len(meta.get("entries") or []))
    _note("package", f"{os.path.basename(bundle_path)} "
                     f"({len(meta.get('entries') or [])} entries) "
                     f"sha256 {bundle_sha}")

    token = _runner_token(invocation)
    ca_bundle = invocation.one("--ca-bundle")
    client = runner_api.RunnerClient(
        base_url=base_url, token=token, timeout=request_timeout,
        verify=ca_bundle if ca_bundle else True)
    common = {**common, "runner": client.base_url,
              "tokenPresent": client.has_token}
    try:
        return _run_wire(
            client, invocation, stages=stages, common=common, name=name,
            manifest_facts=manifest_facts, bundle_facts=bundle_facts,
            bundle_path=bundle_path, bundle_sha=bundle_sha,
            study_verb=study_verb, executor=executor, dry_run=dry_run,
            package_evidence=package_evidence, waiting=waiting,
            wait_deadline=wait_deadline, max_bytes=max_bytes,
            evidence_out=evidence_out, started_at=started_at,
            workspace=workspace, runner_api=runner_api, bundles=bundles,
            time=time, seed_rule_changed=seed_rule_changed,
            panel_rule_changes=panel_rule_changes,
            greedy_rules_refusal=greedy_rules_refusal,
            reading_declared=reading_declared)
    except runner_api.RunnerError as exc:
        # Same translation `_runner` makes, plus the stage table: the authoring
        # paths still never import this module to build a refusal document.
        stopped_at = _first_unfinished(stages)
        raise _die(
            stages, stopped_at or "wait", code=exc.code,
            reason=exc.reason, repair=exc.repair_action, state=exc.state,
            common=common, facts=dict(exc.detail),
            submission=_submission_after(exc, stopped_at, runner_api)) from exc
    finally:
        client.close()


def _run_wire(client, invocation: Invocation, *, stages: dict, common: dict,
              name: str, manifest_facts: dict, bundle_facts: dict,
              bundle_path: str, bundle_sha: str, study_verb: str,
              executor: str | None, dry_run: bool, package_evidence: bool,
              waiting: bool, wait_deadline: float, max_bytes: int | None,
              evidence_out: str | None, started_at: float, workspace: str,
              runner_api, bundles, time,
              seed_rule_changed: bool = False,
              greedy_rules_refusal: tuple | None = None,
              reading_declared: bool = False,
              panel_rule_changes: list | None = []) -> CLIResult:
    """Stages 3–9: everything that touches the wire or the workspace."""

    # ---- stage 3: what is this runner, and can it do this? -----------------
    info = client.info()
    identity = client.identity(info)
    capabilities = info.get("capabilities")
    if not isinstance(capabilities, dict):
        capabilities = client.capabilities()
    if identity.get("rootLooksLikeSourceCheckout"):
        sys.stderr.write(
            "warning: this runner's artifact root looks like the SteerLab "
            "SOURCE CHECKOUT, not a data workspace — anything it writes lands "
            "in the code repo\n")
    _refuse_unexecutable(stages, study_verb=study_verb, executor=executor,
                         dry_run=dry_run, capabilities=capabilities,
                         identity=identity, common=common)
    if invocation.has("--reread-choices"):
        # An older engine ignores the request and analyzes the stored
        # choices; refused here, before anything is uploaded.
        runner_api.require_reread_support(capabilities, client.base_url)
    from .experiment import sampling
    if seed_rule_changed and not sampling.remote_honors_declared_seed_policy(
            capabilities):
        # An older engine would run a declared derivedSHA256 at one sample
        # per item with the fixed seed list. Swift twin:
        # `SubstrateRouting.declaredSeedPolicySubmissionRefusal`.
        raise _die(
            stages, "capabilities", code=sampling.SEED_POLICY_UNSUPPORTED_CODE,
            reason=sampling.outdated_engine_reason(client.base_url),
            repair=sampling.outdated_engine_repair(), common=common,
            facts={"runnerOffers": {
                "engineVersion": identity.get("engineVersion")}})
    if greedy_rules_refusal and not sampling.remote_has_greedy_rules(
            capabilities):
        # An older engine would refuse a readout-only study at temperature
        # 0 with several seeds or samples per item, after its model load;
        # one that generates sampled text is refused by every engine, and
        # says so in the rule's own words (round 4). Swift twin:
        # `SubstrateRouting.greedyRulesSubmissionRefusal`.
        code, reason, repair = greedy_rules_refusal
        raise _die(
            stages, "capabilities", code=code, reason=reason, repair=repair,
            common=common,
            facts={"runnerOffers": {
                "engineVersion": identity.get("engineVersion")}})
    from .experiment import multi_agent as _multi_agent
    if panel_rule_changes != [] and not _multi_agent.remote_has_panel_answer_routing(
            capabilities):
        # An older engine would pass a thinking seat's reasoning on and
        # ignore the panel's new declarations. Swift twin:
        # `SubstrateRouting.panelAnswerRoutingSubmissionRefusal`.
        raise _die(
            stages, "capabilities",
            code=_multi_agent.PANEL_ANSWER_ROUTING_UNSUPPORTED_CODE,
            reason=_multi_agent.outdated_panel_engine_reason(
                client.base_url, panel_rule_changes),
            repair=sampling.outdated_engine_repair(), common=common,
            facts={"runnerOffers": {
                "engineVersion": identity.get("engineVersion")}})
    from .experiment import prompt_reading
    if reading_declared and not prompt_reading.remote_honors(capabilities):
        # An older engine would ignore the study's promptReading and read its
        # prompts its own way. Swift twin:
        # `SubstrateRouting.promptReadingSubmissionRefusal`.
        raise _die(
            stages, "capabilities", code=prompt_reading.UNSUPPORTED_CODE,
            reason=prompt_reading.outdated_engine_reason(client.base_url),
            repair=prompt_reading.outdated_engine_repair(), common=common,
            facts={"runnerOffers": {
                "engineVersion": identity.get("engineVersion")}})
    runner_facts = {"url": client.base_url,
                    "service": identity.get("service"),
                    "engineVersion": identity.get("engineVersion"),
                    "root": identity.get("root"),
                    "schedulerMode": capabilities.get("schedulerMode"),
                    "serverRole": capabilities.get("serverRole"),
                    # PRESENCE, never the value. The one thing any document
                    # here may say about the credential.
                    "tokenPresent": bool(client.has_token)}
    _record(stages, "capabilities", STAGE_OK, **runner_facts)
    _note("capabilities", f"{identity.get('service')} "
                          f"{identity.get('engineVersion')} serving "
                          f"{identity.get('root')} "
                          f"(schedulerMode={capabilities.get('schedulerMode')})")

    # ---- stage 4: upload (idempotent; one automatic retry) -----------------
    uploaded = _retry_once(
        lambda: client.upload_run_bundle(bundle_path),
        transport_error=runner_api.RunnerUnreachable, stage="upload")
    staged = uploaded.get("path")
    _record(stages, "upload", STAGE_OK, runnerPath=staged,
            sha256=uploaded.get("localSha256"), bytes=uploaded.get("bytes"))
    _note("upload", f"staged at {staged}; the runner reports the same sha256 "
                    f"{uploaded.get('sha256')}")
    bundle_facts = {**bundle_facts, "runnerPath": staged,
                    "bytes": uploaded.get("bytes")}

    # ---- stage 5: submit (NEVER retried) -----------------------------------
    submit_at = time.time()
    try:
        submission = client.submit_uploaded_bundle(
            remote_path=staged, expected_sha256=bundle_sha, verb=study_verb,
            executor=executor, target_root=invocation.one("--target-root"),
            dry_run=dry_run, dtype=invocation.one("--dtype"),
            device=invocation.one("--device"),
            package_evidence=package_evidence,
            parallel_jobs=_runner_int(invocation, "--parallel", 1) or 1,
            # Read from the invocation, as every other submit field is here;
            # `_run` already refused it for any step but analyze.
            reread_choices=invocation.has("--reread-choices"),
            # Checked in `_run` before anything was built or sent.
            source_path=_source_run(invocation, study_verb, payload=dict(common)))
        if runner_api.job_named(submission) is None:
            # The adapter refuses this itself; held here too, so that no
            # answer reaches the lines below "as job None" whatever carried
            # it (external review 2026-12-18, C5).
            raise runner_api.SubmitOutcomeUnknown(
                runner_api.NO_JOB_NAMED, repair_action="",
                detail={"repeatIsSafe": False, "answeredWithoutJob": True})
    except runner_api.SubmitOutcomeUnknown as exc:
        # The one call in this machine whose failure is genuinely ambiguous:
        # the request was sent, and may have created a job (and on Slurm
        # spent an allocation) before the answer was lost; on a cluster the
        # runner is usually still preparing it (issue #11). Not a failure:
        # `pending`, exit 12. Never retried here; the repair is to LOOK. The
        # repeat it offers is THIS command with every flag it was given: the
        # key is derived from all of them, and from what the study contains,
        # so it matches however often the study is repackaged. A request
        # that was never sent is an ordinary connection failure, and reaches
        # the machine's own handler as `runnerUnreachable`.
        safe = bool(exc.detail.get("repeatIsSafe"))
        again = _same_command(invocation)
        raise _die(
            stages, "submit", code=SUBMIT_OUTCOME_UNKNOWN_CODE,
            state="pending",
            reason=((f"the submit request to {client.base_url} was answered "
                     f"as a success, and {runner_api.NO_JOB_NAMED} — a job "
                     "MAY have been created, and there is no id to follow "
                     "it by, so nothing was retried and nothing more was "
                     "done")
                    if exc.detail.get("answeredWithoutJob") else
                    (f"the submit request to {client.base_url} was sent and "
                     f"never answered ({exc.reason}) — a job MAY have been "
                     "created, and the runner may still be preparing it, so "
                     "nothing was retried")),
            repair=(f"{PROGRAM} runner jobs --runner {client.base_url}  "
                    + ("(the runner answered without naming the job, so look "
                       "for it there). "
                       if exc.detail.get("answeredWithoutJob") else
                       "(look first; the job usually appears within a few "
                       "minutes). ")
                    + (f"If none appears once the runner has finished "
                       f"measuring, run the same command again with the same "
                       f"flags, `{again}`: this runner answers that repeat "
                       "with the job the first request created. A command "
                       "with any flag changed is a new submission."
                       if safe else
                       "This runner does not recognise a repeated "
                       "submission, so a second submit is a second study: "
                       "only if no job appears within a few minutes, run "
                       f"the same command again, `{again}`.")),
            common=common,
            facts={"runBundle": bundle_facts, "retried": False,
                   "repeatIsSafe": safe, "sameCommand": again,
                   **({"answeredWithoutJob": True}
                      if exc.detail.get("answeredWithoutJob") else {})}) from exc

    job_id = submission.get("jobId")
    # Where the job went, recorded in this workspace so the Mac app can import
    # its evidence (or act on it) without a reconnect. Best effort: the job
    # exists whatever happens to this record.
    from .client import job_origins
    job_origins.record_quietly(
        workspace, job_id=job_id, endpoint=client.base_url,
        warn=sys.stderr.write, serving_root=identity.get("root"),
        experiment=submission.get("experiment") or name,
        verb=submission.get("verb") or study_verb, operation="run")
    job_facts = {"id": job_id, "verb": submission.get("verb"),
                 "executor": submission.get("executor"),
                 "dryRun": bool(submission.get("dryRun")),
                 "slurmJobID": submission.get("slurmJobID"),
                 "shardJobIDs": submission.get("shardJobIDs"),
                 "shardsHeld": submission.get("shardsHeld"),
                 "submissionDirectory": submission.get("submissionDirectory")}
    already = submission.get("alreadySubmitted") is True
    notice = runner_api.walltime_notice(submission)
    _record(stages, "submit", STAGE_OK, jobId=job_id,
            verb=submission.get("verb"), executor=submission.get("executor"),
            dryRun=bool(submission.get("dryRun")),
            **({"alreadySubmitted": True,
                "alreadySubmittedNote": submission.get("alreadySubmittedNote")}
               if already else {}),
            **({"walltimeNotice": notice} if notice else {}))
    from .client.job_reads import held_parts_summary
    held = held_parts_summary(submission)   # issue #12
    _note("submit", f"job {job_id} ({submission.get('verb')} on "
                    f"{submission.get('executor')})"
                    + (" — dry run" if submission.get("dryRun") else "")
                    + (" — already submitted; nothing was submitted again"
                       if already else "")
                    + (f"; {held[1]}" if held else ""))
    if notice:
        sys.stderr.write(f"warning: {notice}\n")

    # Each follow-up reaches the runner as this command did: the token file,
    # the CA bundle, and the request budget it was given travel with it
    # (`job_reads.reach`), so a command copied from here runs where nothing
    # is exported. This verb's `--timeout` is how long it WATCHES, and is not
    # one of them; its per-request budget is `--request-timeout`.
    import shlex
    from .client.job_reads import reach
    runner_words = reach(invocation, client.base_url,
                         timeout_flag="--request-timeout")
    # The id is the runner's to give, and these commands are printed to be
    # run: it is one shell word in them, whatever it is.
    job_word = shlex.quote(str(job_id))
    follow_ups = [
        f"{PROGRAM} runner jobs {job_word} {runner_words}",
        f"{PROGRAM} runner evidence {job_word} --out <file.tar.gz> "
        f"{runner_words}",
        f"{PROGRAM} bundle import <file.tar.gz> --sha256 <digest>",
    ]

    # ---- stage 6: wait -----------------------------------------------------
    if not waiting:
        for stage in ("wait", "evidence", "import", "provenance"):
            _record(stages, stage, STAGE_SKIPPED, reason="--no-wait")
        line = (f"submitted {name!r} {study_verb} to {client.base_url} as job "
                f"{job_id} — detached")
        print(line)
        return CLIResult(
            state="pending", message=line, changed=True,
            payload={**common, "job": job_facts, "runner": runner_facts,
                     "runBundle": bundle_facts, "outcome": "detached",
                     "followUps": follow_ups,
                     "stages": _stage_table(stages)},
            next_action=envelope.next_action(
                follow_ups[0],
                detail=("the job is running on the runner and this client "
                        "detached at --no-wait. Watch it, then fetch and "
                        "import its evidence: "
                        + " ; ".join(follow_ups[1:]))))

    _note("wait", f"watching job {job_id} (deadline {int(wait_deadline)}s; "
                  "this client never cancels a remote job)")
    record, disposition = _poll_to_terminal(client, job_id,
                                            deadline=wait_deadline)
    status = str(record.get("status") or "")

    if disposition == "interrupted":
        for stage in ("evidence", "import", "provenance"):
            _record(stages, stage, STAGE_SKIPPED, reason="interrupted")
        _record(stages, "wait", STAGE_SKIPPED, jobId=job_id, status=status,
                reason="interrupted")
        line = (f"detached from job {job_id} [{status}] on interrupt — the "
                "remote job was NOT cancelled")
        print(line)
        _note("wait", "interrupted: detaching, not cancelling")
        return CLIResult(
            state="pending", message=line, changed=True,
            payload={**common, "job": {**job_facts, "status": status},
                     "runner": runner_facts, "runBundle": bundle_facts,
                     "outcome": "interrupted", "cancelled": False,
                     "followUps": follow_ups,
                     "stages": _stage_table(stages)},
            next_action=envelope.next_action(
                follow_ups[0],
                detail=("ctrl-c stops the WATCHING, never the work: this "
                        "client does not kill a job it did not run. The job "
                        "is still on the runner; re-attach with the commands "
                        "above.")))

    if disposition == "deadline":
        raise _die(
            stages, "wait", code=WAIT_DEADLINE_CODE, state="failed",
            reason=(f"job {job_id} was still {status!r} after "
                    f"{int(wait_deadline)}s — this client stopped WATCHING; "
                    "the job was NOT cancelled and is still on the runner"),
            repair=(f"{follow_ups[0]}  (its status and log tail), then "
                    f"{follow_ups[1]} when it completes. Raise --timeout for a "
                    "job this long, or submit with --no-wait and re-attach."),
            common=common,
            facts={"job": {**job_facts, "status": status},
                   "runner": runner_facts, "runBundle": bundle_facts,
                   "cancelled": False, "followUps": follow_ups},
            stage_facts={"jobId": job_id, "status": status,
                         "deadlineSeconds": wait_deadline})

    succeeded = status in JOB_SUCCESS_STATUSES

    # ---- a held merge is a question, never a failed job --------------------
    #
    # A split run whose parts did not all run under one environment stops
    # with every part finished and KEPT, and what its merge waits on written
    # on the record (`result.mergeHeld`, `api/jobs`). The job's status reads
    # `failed`, and answering 70 for it told an agent the run broke: the
    # natural next move is to submit the study again, which is the one thing
    # nobody wants. What is wanted is a person's decision, so this ends the
    # way `runner merge <job-id>` does without its flag: `needsApproval`,
    # exit 11, with what differs in the answer and the accept command as the
    # repair. Nothing is submitted again and nothing is accepted here: the
    # acceptance is `runner merge … --accept-mixed-environment`, typed by
    # whoever decides, for the review this answer names.
    job_result = record.get("result")
    waits = job_result.get("mergeHeld") if isinstance(job_result, dict) else None
    if isinstance(waits, dict) and not succeeded:
        from .experiment import sharding
        review = sharding.review_named(waits)
        needs = sharding.needs_named(waits)
        preview = f"{PROGRAM} runner merge {job_word} {runner_words}"
        accept = (f"{PROGRAM} runner merge {job_word} "
                  f"{sharding.accept_flags(waits)} {runner_words}")
        held_follow_ups = [
            f"{PROGRAM} runner status {job_word} {runner_words}",
            *follow_ups[1:]]
        for stage in ("evidence", "import", "provenance"):
            _record(stages, stage, STAGE_SKIPPED, reason="merge held")
        _note("wait", f"job {job_id}: every part finished, and the merge is "
                      "held for your acceptance — nothing was accepted, and "
                      "nothing was submitted again")
        raise _die(
            stages, "wait", code="mergeNeedsAcceptance", state="needsApproval",
            reason=(f"every part of job {job_id} finished, and its merge is "
                    "held for your acceptance: its shards did not all run "
                    "under one environment — "
                    + sharding.held_account(waits.get("differences"), needs,
                                            waits.get("shardConditions"))
                    + " Nothing was accepted, and nothing was submitted "
                      "again: the parts are kept on the runner, and this is "
                      "yours to decide. With --accept-mixed-environment the "
                      "runner merges the kept shards and records what "
                      "differed and your acceptance in the run and its "
                      "methods."),
            repair=accept, common=common,
            facts={"outcome": "mergeHeld", "jobId": job_id,
                   "job": {**job_facts, "status": status,
                           "error": record.get("error")},
                   "runner": runner_facts, "runBundle": bundle_facts,
                   "mergeHeld": waits, "review": review,
                   "accepted": False, "cancelled": False,
                   "followUps": held_follow_ups},
            stage_facts={"jobId": job_id, "status": status, "mergeHeld": True},
            next_action=envelope.next_action(
                preview,
                # The flag a person adds to that command to accept: named
                # here so a caller surfaces it rather than supplying it.
                missing_permission_flags=[sharding.ACCEPT_FLAG],
                detail=("shows what differs and which conditions each part "
                        "ran; nothing changes without "
                        "--accept-mixed-environment. Once accepted, watch "
                        f"the merge with {held_follow_ups[0]}, then bring "
                        "the evidence home: "
                        + " ; ".join(held_follow_ups[1:]))))

    job_facts = {**job_facts, "status": status,
                 "error": record.get("error"),
                 "runDirectory": (record.get("result") or {}).get(
                     "runDirectory") if isinstance(record.get("result"), dict)
                 else None}
    _record(stages, "wait", STAGE_OK if succeeded else STAGE_FAILED,
            jobId=job_id, status=status)
    _note("wait", f"job {job_id} is terminal: {status}")
    terminal_at = time.time()

    # ---- stages 7–9: evidence comes home, success OR failure ---------------
    #
    # A failed job that packaged partial evidence still gets its bundle
    # fetched: "the data still exists somewhere under /scratch" is not a
    # retention policy. The failure below is loud either way.
    evidence_facts: dict | None = None
    evidence_advisory: dict | None = None
    imported: dict | None = None
    provenance_path: str | None = None
    run_directory: str | None = None
    no_evidence_reason: str | None = None
    evidence_not_ready: dict | None = None

    if not package_evidence:
        no_evidence_reason = "--no-evidence"
    elif dry_run:
        no_evidence_reason = "--dry-run"

    if no_evidence_reason is not None:
        for stage in ("evidence", "import", "provenance"):
            _record(stages, stage, STAGE_SKIPPED, reason=no_evidence_reason)
    else:
        not_ready = runner_api.evidence_not_ready(record)
        conflict = (None if not_ready is not None
                    else runner_api.evidence_conflict(record))
        reference = (None if not_ready is not None or conflict is not None
                     else client.evidence_reference(job_id, record=record))
        # What the record says about the archive it offers that does not
        # stop the import (the run directory and the archive no longer
        # match; a later archive differs from an earlier verified one; a
        # person accepted the run as it stands; an archive could not be
        # compared with the one it replaced): said on stderr, in the document, and in the
        # provenance the import writes (an independent review, 2026-12-19,
        # E5: the import succeeded and said nothing of it).
        evidence_advisory = (_evidence_advisory(record, "import")
                             if reference is not None else None)
        if not_ready is not None or conflict is not None:
            # The record says the run's evidence is not ready: nothing is
            # fetched, the archive it used to name included, and this is not
            # "the job packaged none" (review C2). Or it names one archive
            # under two digests, and a fetch held to either would be a
            # guess (review D5).
            if not_ready is not None:
                evidence_not_ready = _evidence_not_ready(
                    not_ready, job_id=job_id, status=status,
                    fetch_command=follow_ups[1])
                evidence_not_ready["why"] = ("its evidence is not ready: "
                                             + str(not_ready.get("reason")))
                held_code, held_outcome = EVIDENCE_NOT_READY_CODE, "evidenceNotReady"
                held_facts = {"readiness": not_ready.get("state")}
                _note("evidence", f"not ready: {not_ready.get('reason')}")
            else:
                evidence_not_ready = _evidence_conflict(
                    conflict, job_id=job_id, record=record)
                held_code, held_outcome = EVIDENCE_CONFLICT_CODE, "evidenceReferenceConflict"
                held_facts = {}
                _note("evidence", "the record names one archive under two "
                                  "digests: nothing fetched")
            _record(stages, "evidence", STAGE_REFUSED, jobId=job_id,
                    status=status, code=held_code, **held_facts)
            for stage in ("import", "provenance"):
                _record(stages, stage, STAGE_NOT_REACHED)
            if succeeded:
                raise _die(
                    stages, "evidence", code=held_code,
                    state=evidence_not_ready["state"],
                    reason=evidence_not_ready["reason"],
                    repair=evidence_not_ready["repair"], common=common,
                    facts={"job": job_facts, "runner": runner_facts,
                           "runBundle": bundle_facts, "imported": False,
                           "outcome": held_outcome,
                           "followUps": follow_ups,
                           **evidence_not_ready["facts"]},
                    stage_facts={"jobId": job_id, "status": status,
                                 "code": held_code, **held_facts})
        elif reference is None:
            _record(stages, "evidence", STAGE_REFUSED, jobId=job_id,
                    status=status, code=NO_EVIDENCE_CODE)
            for stage in ("import", "provenance"):
                _record(stages, stage, STAGE_NOT_REACHED)
            _note("evidence", "the job packaged none")
            if succeeded:
                raise _die(
                    stages, "evidence", code=NO_EVIDENCE_CODE, state="refused",
                    reason=(f"job {job_id} [{status}] completed and packaged "
                            "no evidence bundle — there is nothing to bring "
                            "home"),
                    repair=(
                        "a job packages evidence when it COMPLETES with "
                        "packageEvidence on AND the verb wrote a run "
                        "directory. `verify` writes none by design, and a dry "
                        "run runs nothing. Submit a verb that produces a run "
                        f"(--verb {DEFAULT_STUDY_VERB}), or inspect what the "
                        f"job did: {follow_ups[0]}"),
                    common=common,
                    facts={"job": job_facts, "runner": runner_facts,
                           "runBundle": bundle_facts,
                           "outcome": "noEvidence"},
                    stage_facts={"jobId": job_id, "status": status})
        else:
            temporary_directory: str | None = None
            # `None` staging in both branches: the adapter mints a unique temp
            # file in the destination's own directory, so two `run`s racing to
            # one `--evidence-out` cannot write each other's bytes (external
            # review, 2026-08-24).
            temp_path = None
            if evidence_out:
                destination = os.path.abspath(os.path.expanduser(evidence_out))
            else:
                import tempfile
                # A temp directory of our own, removed after the import: the
                # archive is a courier, not an artifact, and leaving one in
                # the workspace's runs/ would look like evidence that had not
                # been imported.
                temporary_directory = tempfile.mkdtemp(prefix="steerlab-run-")
                destination = os.path.join(temporary_directory,
                                           os.path.basename(
                                               reference["bundlePath"]))
            try:
                downloaded = _download_evidence(
                    client, reference=reference, destination=destination,
                    temp_path=temp_path, max_bytes=max_bytes)
                evidence_facts = {
                    "sha256": downloaded["sha256"],
                    "bytes": downloaded["bytes"],
                    "runnerPath": downloaded["remotePath"],
                    "verified": True,
                    "archivePath": destination if evidence_out else None,
                    "archiveRetained": bool(evidence_out),
                }
                _record(stages, "evidence", STAGE_OK,
                        sha256=downloaded["sha256"],
                        bytes=downloaded["bytes"],
                        runnerPath=downloaded["remotePath"],
                        archivePath=destination if evidence_out else None)
                _note("evidence", f"{downloaded['bytes']} bytes, outer digest "
                                  f"verified: {downloaded['sha256']}")

                # The importer owns atomic, never-overwriting extraction and
                # the out-of-band outer pin (G3). This composite adds nothing
                # to it and takes nothing away.
                imported = bundles.import_bundle(
                    downloaded["path"], target_root=workspace,
                    expected_sha256=downloaded["sha256"])
                run_id = str((imported.get("bundle") or {}).get("runID") or "")
                run_directory = (os.path.join(workspace, "runs", run_id)
                                 if run_id else None)
                _record(stages, "import", STAGE_OK,
                        targetRoot=imported.get("targetRoot"),
                        files=len(imported.get("extracted") or []),
                        runID=run_id or None, runDirectory=run_directory)
                _note("import", f"{len(imported.get('extracted') or [])} "
                                f"file(s) into {imported.get('targetRoot')}")
                for sentence in (evidence_advisory or {}).get("messages") or []:
                    _note("import", f"about this evidence: {sentence}")
            finally:
                if temporary_directory:
                    import shutil
                    shutil.rmtree(temporary_directory, ignore_errors=True)

    # ---- the outcome, and the stamp ----------------------------------------
    outcome = ("succeeded" if succeeded else "jobFailed")
    if imported is not None:
        provenance = _provenance_document(
            experiment=name, manifest_facts=manifest_facts,
            runner=runner_facts, bundle=bundle_facts, job=job_facts,
            evidence=evidence_facts, outcome=outcome,
            evidence_advisory=evidence_advisory,
            # This client's OWN observations, not the runner's clock: two
            # machines' wall clocks disagree, and a record that mixed them
            # would make its own durations meaningless.
            timestamps={"startedAt": _iso(started_at),
                        "submittedAt": _iso(submit_at),
                        "terminalAt": _iso(terminal_at),
                        "importedAt": _iso(time.time())})
        provenance_path = _write_provenance(run_directory or "", provenance)
        if provenance_path:
            _record(stages, "provenance", STAGE_OK, path=provenance_path,
                    filename=PROVENANCE_FILENAME)
            _note("provenance", f"stamped {provenance_path}")
        else:
            _record(stages, "provenance", STAGE_SKIPPED,
                    reason=("the imported bundle named no run directory"
                            if not run_directory
                            else "already stamped"))

    payload = {**common, "outcome": outcome, "job": job_facts,
               "runner": runner_facts, "runBundle": bundle_facts,
               "evidence": evidence_facts, "imported": imported is not None,
               "importedRunDirectory": run_directory,
               "provenancePath": provenance_path,
               "stages": _stage_table(stages)}
    if evidence_not_ready is not None:
        payload.update(evidence_not_ready["facts"])
    if imported is not None and evidence_advisory is not None:
        payload["evidenceAdvisory"] = evidence_advisory

    # What the import did to the local draft's model revision (an unpinned
    # draft adopts the commit the runner resolved). Said for every study, in
    # the document and as an advisory, because it changes a manifest.
    advisories: list = []
    adoption = (imported or {}).get("revisionAdoption")
    if adoption is not None:
        payload["revisionAdoption"] = adoption
        adoption_note = _adoption_advisory(adoption)
        if adoption_note is not None:
            advisories.append(adoption_note)
            _note("import", adoption_note["detail"])

    if not succeeded:
        # The evidence came home; the RUN still failed, and saying so quietly
        # is how a partial becomes a citation.
        raise _die(
            stages, "wait", code=REMOTE_JOB_FAILED_CODE, state="failed",
            reason=(f"job {job_id} finished {status!r} — "
                    + (f"its evidence was fetched and imported into "
                       f"{run_directory}" if imported is not None
                       else evidence_not_ready["why"]
                       if evidence_not_ready is not None
                       else "it packaged no evidence")
                    + (f"; the runner reported: {record.get('error')}"
                       if record.get("error") else "")),
            repair=(f"read the run's own failure record before citing "
                    f"anything from it: {follow_ups[0]} for the log tail"
                    + (f", and {run_directory} for what the stage did write"
                       if run_directory else "")
                    + ". A partial is evidence about a FAILURE, never a "
                      "result."
                    + (" About its evidence: " + evidence_not_ready["repair"]
                       if evidence_not_ready is not None else "")),
            common=common,
            facts={k: v for k, v in payload.items() if k not in common},
            stage_facts={"jobId": job_id, "status": status})

    line = (f"ran {name!r} {study_verb} on {client.base_url} as job {job_id}: "
            + (f"{status}, evidence imported into {run_directory}"
               if imported is not None
               else f"{status}, no evidence requested"))

    if manifest_facts["status"] == "draft" and imported is not None:
        # A draft's pre-freeze step. The document says what came home and
        # whether freeze will accept it, and the next action is the freeze —
        # not an inspection of a run, which is what a measured run ends on.
        report = _draft_step_report(name, study_verb,
                                    run_directory=run_directory,
                                    runner_url=client.base_url)
        payload.update(report["facts"])
        advisories.extend(report["advisories"])
        line += " — the study is still a draft"
        print(line)
        for entry in advisories:
            print(f"  advisory [{entry['code']}]: {entry['detail']}")
        return CLIResult(message=line, changed=True, payload=payload,
                         advisories=advisories,
                         next_action=report["nextAction"])

    print(line)
    return CLIResult(
        message=line, changed=True, payload=payload, advisories=advisories,
        next_action=(
            _after_frozen_step(name, study_verb, run_directory=run_directory,
                               runner_url=client.base_url)
            if imported is not None else
            envelope.next_action(
                "experiment list",
                detail=("nothing was imported — this invocation asked for no "
                        "evidence"))))


def _after_frozen_step(name: str, study_verb: str, *, run_directory: str | None,
                       runner_url: str) -> dict:
    """The next command after a frozen study's step came home.

    A measured run is read by ``analyze`` — or by ``evaluate`` first, when the
    study declares judges — and both are submissions on this client. Judging
    spends compute or provider credit, so that step asks for a person. Any
    other step ends the round trip; the detail says where its output is.

    (This used to name ``bundle inspect <run directory>``, a verb that reads
    an archive and fails on a directory.)
    """
    from .experiment import experiment_store as store

    home = ("the evidence is in the workspace and the run carries its "
            f"{PROVENANCE_FILENAME} provenance stamp ({run_directory}); the "
            "frozen study was not modified")
    if study_verb != DEFAULT_STUDY_VERB:
        return envelope.next_action("experiment list", detail=home)
    try:
        document = store.load_raw(name)
    except Exception:   # noqa: BLE001 — a hint must never fail the verb
        document = {}
    judged = bool(document.get("judges")) or (
        (document.get("evaluation") or {}).get("kind") == "pairedJudge")
    if judged:
        return envelope.next_action(
            f"run {name} --runner {runner_url} --verb evaluate",
            requires_human=True,
            detail=(f"{home}. This study declares judges: evaluate codes the "
                    "run through them, which spends compute or provider "
                    "credit, so ask the researcher first. Effect sizes follow "
                    "with --verb analyze"))
    return envelope.next_action(
        f"run {name} --runner {runner_url} --verb analyze",
        detail=(f"{home}. analyze computes the paired effect sizes on the "
                "runner that holds the run; it loads no model"))


def _iso(value) -> str | None:
    """An epoch seconds value as the envelope's ISO-8601, or ``None``.

    Reuses ``cli_envelope``'s formatter so a timestamp in a provenance record
    and a timestamp in the document that announced it are the same string
    shape.
    """
    if value is None:
        return None
    try:
        return envelope._iso8601(float(value))
    except (TypeError, ValueError):     # pragma: no cover - defensive
        return None


HANDLERS = {"setup": setup_commands.run, "workspace": bootstrap_commands.run, "science": science_commands.run, "experiment": _experiment, "concept": _concept, "bundle": _bundle,
            "pack": study_assembly.run,
            "design": lambda i: housekeeping_commands.run(i) if housekeeping_commands.handles(i) else design_commands.run(i),
            "agent": lambda i: (authoring_commands.run(i) if i.spec.verb == "list"
                                else agent_creation.run(i) if i.spec.verb == "create"
                                else housekeeping_commands.run(i) if housekeeping_commands.handles(i)
                                else design_commands.run(i)),
            "panel": authoring_commands.run,
            "model": _model,
            "authoring": _authoring_prompt, "runner": _runner, "run": _run,
            "results": results_commands.run}


# --- envelope construction -----------------------------------------------------


#: States a verb RETURNS that are not refusals. ``pending`` is the composite's
#: (and the engine's ``study submit``'s) answer for asynchronous work in
#: flight: ``run --no-wait`` detached, or ctrl-c stopped the WATCHING. It is a
#: success document — no ``error`` — with exit 12, exactly as the engine
#: already answers for the same situation.
SUCCESS_STATES: tuple[str, ...] = ("ready", "okWithAdvisories", "planned",
                                   "running", "pending")


def _envelope_for_result(label: str, outcome: CLIResult):
    if outcome.state in SUCCESS_STATES:
        return envelope.success(
            label, outcome.message, changed=outcome.changed,
            advisories=outcome.advisories, result=outcome.payload or None,
            next_action_=outcome.next_action,
            # `None` for the ordinary case, so `envelope.success` keeps
            # choosing between `ready` and `okWithAdvisories` itself — a verb
            # that hard-set `ready` while carrying advisories would report a
            # clean run it did not have.
            state=(outcome.state if outcome.state != "ready" else None))
    document = envelope.refusal(
        label, code=outcome.code or "refused", gate=outcome.gate,
        reason=outcome.message, repair_action=outcome.repair_action,
        state=outcome.state, result=outcome.payload or None,
        next_action_=outcome.next_action)
    document.changed = outcome.changed
    return document


def _envelope_for_exception(label: str, exc: BaseException):
    """The typed document for a throw, plus the stage table when there is one.

    The translation itself is :func:`_typed_envelope_for_exception` and is
    unchanged by the composite: a ``BundleError`` is still ``bundleRefused``, a
    missing study is still 66. What ``run`` adds — and only ``run`` — is WHERE
    in its machine the throw happened, carried on the exception as
    ``run_stages`` / ``run_failed_stage`` rather than through a second
    translation table. A single verb has one place to fail and owes nobody a
    map; a composite has nine.
    """
    document = _typed_envelope_for_exception(label, exc)
    stages = getattr(exc, "run_stages", None)
    if stages is not None:
        result = dict(document.result or {})
        result.setdefault("stages", stages)
        failed = getattr(exc, "run_failed_stage", None)
        if failed is not None:
            result.setdefault("failedStage", failed)
        document.result = result
    submission = getattr(exc, "run_submission", None)
    if submission is not None:
        result = dict(document.result or {})
        result.setdefault("submission", submission)
        result.setdefault("wrote", list(getattr(exc, "run_wrote", ())))
        document.result = result
    if getattr(exc, "run_changed", False):
        # What `run` had done before it stopped (`_say_what_was_done`): a
        # refusal after a submission is not a command that changed nothing.
        document.changed = True
    return document


def _typed_envelope_for_exception(label: str, exc: BaseException):
    """Translate whatever the modules raised into the shared vocabulary.

    The order is the server dispatch's (``cli._exception_envelope``) and for
    the same reasons: a LIFECYCLE gate first (its ``code`` IS its gate id), a
    FREEZE gate second, a missing file third — 66, because a mistyped
    experiment name is the commonest client mistake and was historically
    indistinguishable from a crash — and only then an untyped failure.

    The one addition is the middle rung the engine does not need: a gate-less
    ``ExperimentStoreError``. On the engine those are unreachable (it has no
    authoring verbs); here they are the authoring rules themselves — the
    alpha-units declaration, a duplicate name, a frozen manifest — and they
    are REFUSALS carrying a repair, not operational failures. Answering 70 for
    them would tell an agent the instrument broke when a rule declined.
    """
    from .experiment import lifecycle_gates

    reason = str(exc)

    if isinstance(exc, ClientRefusal):
        payload = dict(exc.payload)
        # A refusal that carried its own follow-up command puts it in the
        # envelope's `nextAction`, where every other verb's lives — not in a
        # `result` key an agent would have to learn separately.
        carried = payload.pop("nextAction", None)
        return envelope.refusal(
            label, code=exc.code, gate=exc.gate, reason=exc.reason,
            repair_action=exc.repair_action, state=exc.state,
            result=payload or None, next_action_=carried)

    if isinstance(exc, UsageError):
        return envelope.refusal(
            label, code=UsageError.code, reason=exc.reason,
            repair_action=exc.repair_action, state="blocked")

    lifecycle_gate = lifecycle_gates.gate_of(exc)
    if lifecycle_gate:
        return envelope.refusal(
            label, code=lifecycle_gate, gate=lifecycle_gate, reason=reason,
            repair_action=(lifecycle_gates.repair_of(exc)
                           or _UNTYPED_REPAIR))

    freeze_gate = getattr(exc, "gate", None)
    freeze_gates = list(getattr(exc, "gates", ()) or ())
    if freeze_gate:
        from .experiment.experiment_store import FORCED_GATE_IDS
        if freeze_gate in FORCED_GATE_IDS:
            return envelope.refusal(
                label, code="freezeGateFailed", gate=freeze_gate,
                gates=freeze_gates, reason=reason,
                repair_action=(
                    lifecycle_gates.repair_of(exc)
                    or (f"satisfy the '{freeze_gate}' gate, or freeze with "
                        "--force, which records in the frozen study, "
                        "permanently, that the gate was skipped")))

    from .experiment.experiment_store import ExperimentStoreError
    if isinstance(exc, ExperimentStoreError):
        return envelope.refusal(
            label, code=AUTHORING_REFUSED_CODE, reason=reason,
            repair_action=lifecycle_gates.repair_of(exc) or _UNTYPED_REPAIR)

    if isinstance(exc, FileNotFoundError):
        missing = getattr(exc, "filename", None)
        experiment = _experiment_name_in_missing_path(missing)
        if experiment:
            return envelope.refusal(
                label, code="notFound", state="notFound",
                reason=f"experiment '{experiment}' not found in this workspace",
                repair_action=(
                    f"{PROGRAM} experiment list  (the experiments this "
                    "workspace holds), then re-run with a name from it — or "
                    f"create it: {PROGRAM} experiment create <name> --model "
                    "<id>"))
        return envelope.refusal(
            label, code="notFound", state="notFound", reason=reason,
            repair_action=(f"no file at {missing}" if missing else
                           f"check the name against `{PROGRAM} experiment "
                           "list`"))

    from .experiment.bundles import BundleError
    if isinstance(exc, BundleError):
        return envelope.refusal(
            label, code=BUNDLE_REFUSED_CODE, reason=reason,
            repair_action=(
                "the bundle refused itself — read the reason: a digest "
                "mismatch means you have the wrong archive (re-fetch and "
                "re-check --sha256), a member refusal means the archive is "
                "not importable here"))

    if isinstance(exc, ValueError):
        # `authoring._validate_name`, `paths.UnsafeRunSlug` and friends: a
        # malformed INPUT, which was never an operational failure.
        return envelope.refusal(
            label, code=USAGE_CODE, state="blocked", reason=reason,
            repair_action=_UNTYPED_REPAIR)

    return envelope.failure(label, code="verbFailed", reason=reason,
                            repair_action=_UNTYPED_REPAIR)


def _experiment_name_in_missing_path(path: str | None) -> str | None:
    """The experiment name inside ``…/experiments/<name>/experiment.json``.

    Same reading as the engine's ``cli._experiment_name_in_missing_path``: the
    commonest miss by far is a mistyped study name, and Python's own
    ``[Errno 2] No such file or directory: '/…/experiments/typo/…'`` puts an
    absolute path in the document with the name the caller typed nowhere in
    it.
    """
    if not path:
        return None
    parts = [p for p in os.path.normpath(str(path)).split(os.sep) if p]
    if "experiments" not in parts:
        return None
    index = len(parts) - 1 - parts[::-1].index("experiments")
    if index + 1 >= len(parts):
        return None
    candidate = parts[index + 1]
    return candidate.removesuffix(".json") or None


#: What an UNTYPED throw honestly offers. Byte-identical to the engine's
#: ``cli._UNTYPED_REPAIR`` and to the Swift twin in ``ExperimentCLIRunner`` —
#: a client that learned to recognise the sentence on one surface must not
#: meet a paraphrase of it on another.
_UNTYPED_REPAIR = (
    "this was not a typed refusal — read the reason; if it names a file or a "
    "pin, repair that, otherwise the verb failed operationally and the reason "
    "is all there is")


# --- entry point ---------------------------------------------------------------


def _version_result() -> CLIResult:
    from . import __version__
    line = f"{PROGRAM} {__version__} ({ROLE})"
    print(line)
    return CLIResult(
        message=line,
        payload={"version": __version__, "role": ROLE,
                 "program": PROGRAM, "package": "steerlab-server",
                 "engine": envelope.ENGINE,
                 "schemaVersion": envelope.SCHEMA_VERSION})


def main(argv: list | None = None) -> int:
    """One invocation, speaking as the CLIENT from first byte to last.

    The store and policy modules this client shares with the engine compose
    their repairs for whoever is showing them
    (:mod:`steerlab_server.experiment.command_vocabulary`). Declaring the
    speaker here, around the whole invocation, is what makes every refusal
    that leaves this binary name ``steerlab`` verbs — the ones its reader can
    run — and never another client's. It is scoped to the call, so an
    in-process caller is left as it was found.
    """
    from .experiment import command_vocabulary as vocabulary
    with vocabulary.speaking_as(vocabulary.CLIENT):
        return _main(argv)


def _main(argv: list | None = None) -> int:
    """One invocation: parse strictly, resolve the workspace, run the verb, and
    answer in the shared envelope.

    Exactly one JSON document reaches stdout in ``--json`` mode: ``sys.stdout``
    is pointed at ``sys.stderr`` for the duration of the verb (the engine's
    ``_StdoutToStderr``) and the real stream is kept for the envelope.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    json_mode = JSON_FLAG in args
    document_stream = sys.stdout
    #: Whether a workspace was resolved on this invocation. Read by
    #: :func:`_emit`: a refusal raised BEFORE the workspace is known must not
    #: report one. ``envelope.workspace_path()`` answers from
    #: ``STEERLAB_ROOT``, which on a machine that also runs the engine may
    #: name the engine's cache — and a document saying the client authored
    #: into a tree it explicitly declined to guess at is worse than no field.
    resolved = False

    try:
        args, explicit_root = _lift_root(args)
    except ClientRefusal as exc:
        return _emit(_envelope_for_exception(PROGRAM, exc), json_mode, None,
                     document_stream, resolved)

    if not args or args[0] in ("--help", "-h", "help"):
        page = help_text()
        if json_mode:
            sys.stderr.write(page)
            document = envelope.success(
                PROGRAM, f"{PROGRAM} verb surface", result=help_payload())
            return _emit(document, True, None, document_stream, resolved)
        (sys.stdout if args else sys.stderr).write(page)
        return 0 if args else 64

    if args[0] in ("--version", "-V", "version"):
        with envelope._StdoutToStderr() if json_mode else _NullContext():
            outcome = _version_result()
        return _emit(_envelope_for_result("version", outcome), json_mode,
                     None, document_stream, resolved)

    family = args[0]
    if family not in HANDLERS:
        # The whole page is for a person at a terminal. Under --json the
        # refusal below already names every family and `--help`, and writing
        # some twenty kilobytes beside it charges a machine caller for a
        # manual it did not ask for.
        if not json_mode:
            sys.stderr.write(help_text())
        exc = ClientRefusal(
            code=UNKNOWN_VERB_CODE,
            reason=f"{family!r} is not a family of this client",
            repair_action=(f"families: {', '.join(FAMILIES)} — see "
                           f"`{PROGRAM} {HELP_FLAG}`"))
        return _emit(_envelope_for_exception(PROGRAM, exc), json_mode, None,
                     document_stream, resolved)

    try:
        invocation = parse(family, args[1:])
    except (UsageError, ClientRefusal) as exc:
        return _emit(_envelope_for_exception(family, exc), json_mode, None,
                     document_stream, resolved)

    if invocation.help:
        verb = invocation.spec.verb if invocation.spec else None
        page = help_text(family, verb)
        if invocation.json:
            sys.stderr.write(page)
            document = envelope.success(
                invocation.label,
                invocation.spec.purpose if invocation.spec
                else f"{family} verbs",
                result=help_payload(family, verb))
            return _emit(document, True, invocation.out_path,
                         document_stream, resolved)
        sys.stdout.write(page)
        return 0

    label = invocation.label
    try:
        # The workspace is resolved INSIDE the try so its refusal travels in
        # the envelope like every other — an agent that asked for a document
        # must not get prose back on the one path it cannot parse.
        #
        # The `runner` family is the one exception, and only to the REFUSAL:
        # its verbs address a remote engine and name their local paths
        # explicitly, so "which workspace?" is a question they do not ask. A
        # workspace named through --root or $STEERLAB_WORKSPACE is still
        # resolved (the envelope's `workspace` field then says which tree
        # answered); only the "no workspace named" refusal is waived, and
        # nothing else is — a --root pointing at a non-directory still
        # refuses, on every family.
        try:
            if (family, invocation.spec.verb) in (("workspace", "init"), ("setup", "start")):
                if explicit_root is not None:
                    raise ClientRefusal(code="usage", reason="This bootstrap command takes its destination as a positional argument, not --root.", repair_action="steerlab workspace init <directory> --json")
            else:
                invocation.workspace_root = resolve_workspace(explicit_root)
                resolved = True
                _refresh_agent_guide()
        except ClientRefusal as workspace_exc:
            # `workspace guide` joins the workspace-optional families for one
            # verb: it prints text shipped inside this client, so asking for it
            # before a workspace exists is a question, not a mistake.
            if not ((family in WORKSPACE_OPTIONAL_FAMILIES
                     or (family, invocation.spec.verb) == ("workspace", "guide"))
                    and workspace_exc.code == WORKSPACE_UNSET_CODE):
                raise
        invocation.document_stream = document_stream
        with envelope._StdoutToStderr() if invocation.json else _NullContext():
            outcome = setup_commands.run(invocation, root=os.environ["STEERLAB_ROOT"] if resolved else None) if family == "setup" else HANDLERS[family](invocation)
        document = _envelope_for_result(label, outcome)
    except ServeCompleted as served:
        # `runner serve` emitted a STARTUP envelope before it started serving
        # and has now stopped. Its document is already on the stream; a second
        # one here would break the one-document rule the whole surface rests
        # on. Caught ABOVE the blanket handler for exactly that reason.
        return served.exit_code
    except Exception as exc:    # noqa: BLE001 — every throw becomes a document
        document = _envelope_for_exception(label, exc)
    return _emit(document, invocation.json, invocation.out_path,
                 document_stream, resolved)


def _refresh_agent_guide() -> None:
    """One pass of agent-guide upkeep for this invocation.

    The Mac command line refreshes a workspace's ``AGENTS.md`` on any verb when
    its header hash proves nobody has edited it; this is the same rule here,
    so a workspace made by an older client does not keep an outdated guide
    forever. It only ever upgrades, it never creates or touches a file the
    researcher owns, and it says what it did in one ``notice:`` line on stderr.
    A failure is swallowed: guide upkeep must never be why a verb fails.
    """
    try:
        from .client import workspace_bootstrap
        notice = workspace_bootstrap.refresh_agent_guide(os.environ["STEERLAB_ROOT"])
    except Exception:   # noqa: BLE001 — documentation upkeep is never fatal
        return
    if notice:
        sys.stderr.write(f"notice: {notice}\n")


class _NullContext:
    """``contextlib.nullcontext`` without the import — this module's import
    graph is a tested contract, so it keeps its dependencies countable."""

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False


def _emit(document, json_mode: bool, out_path: str | None, stream,
          workspace_resolved: bool = True) -> int:
    """Serialize and return the exit code.

    The code is derived from ``state`` in BOTH modes — see the module
    docstring: unlike ``steerlab-server``, this surface has no historical human
    exit codes to hold still.

    ``workspace_resolved`` clears the optional ``workspace`` field on the
    documents produced before a workspace was named. The envelope omits the
    key when it is empty, which is the contract's own rule ("optional keys are
    omitted, not nulled") and the only honest answer for a refusal whose whole
    content is that no workspace was named.

    Every refusal is ALSO written to stderr, in both modes and from this one
    place. Centralized rather than written at each raise site because the
    failure mode of the per-site version is silence: a refusal on a path
    nobody remembered to print leaves a human with an exit code and no
    sentence, which is the one outcome a typed-refusal surface must not
    produce.
    """
    if not workspace_resolved:
        document.workspace = None
    if document.error:
        repair = document.error.get("repairAction") or ""
        where = "" if document.verb == PROGRAM else f" {document.verb}"
        sys.stderr.write(f"{PROGRAM}{where}: {document.message}\n"
                         + (f"  {repair}\n" if repair else ""))
    envelope.emit(document, json_mode=json_mode, out_path=out_path,
                  stream=stream)
    return document.exit_code


if __name__ == "__main__":      # pragma: no cover - `python -m` entry
    sys.exit(main())
