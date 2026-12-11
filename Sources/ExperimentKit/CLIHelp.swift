import Foundation
import SteeringKit

// =============================================================================
// `--help`, rendered from the declarative verb tables (WP0-AGENT-SURFACE-AUDIT
// §5.3, §7 step 11).
//
// `docs/CLI-REFERENCE.md` recorded "Neither CLI has `--help`. This document is
// the substitute" — which, for an agent driving a shipped binary with no
// checkout to read, is the substitution the wrong way round. The declarative
// tables step 5 built as DATA (`ExperimentCLIParser.specs`) and the ones
// `cluster` has had since Phase C (`ClusterCLIVerb`) make the manual free, and
// generating BOTH `--help` and the reference document's marked regions from the
// same table is what makes them incapable of disagreeing.
//
// Everything in this file is CONTRACT TEXT: neutral, imperative, and readable
// by a caller with no prior context. No institution names, no study names, no
// incident history — those belong in the reference document's prose, which this
// generation deliberately leaves alone.
// =============================================================================

/// How one flag is spelled and what it does, shared by `--help` and the
/// generated reference regions.
///
/// A glossary rather than a field on the spec: the same flag means the same
/// thing on twelve verbs, and thirteen copies of a sentence is thirteen places
/// for it to drift. Where a flag genuinely means something else on one verb
/// — `remote fetch --out` is a download DIRECTORY, not the envelope's file —
/// the verb-qualified key wins.
public enum CLIFlagVocabulary {

    /// What a value flag's argument is called. Boolean flags have none.
    private static let metavars: [String: String] = [
        "--agent": "<name-or-path>",
        "--agent-name": "<name>",
        "--alphas": "<a1,a2,…>",
        "--alpha-units": "<norm|raw>",
        "--battery": "<path>",
        "--band-width": "<k>",
        "--bootstrap-partition": "<partition>",
        "--bundle": "<server-path>",
        "--capability-tolerance": "<ratio>",
        "--casting": "<file.json>",
        "--rows": "<batch.json>",
        "--file-sha256": "<sha256>",
        "--manifest-sha256": "<sha256>",
        "--review-sha256": "<sha256>",
        "--review": "<review>",
        "--sidecar-sha256": "<sha256>",
        "--source-concept": "<concept>",
        "--eval-run": "<run>",
        "--artifact-sha256": "<sha256>",
        "--study-name": "<name>",
        "--study": "<name>",
        "--cell": "<layer>:<alpha>",
        "--choice-prompts": "<path>",
        "--coherence-backstop": "<ratio>",
        "--coherence-floor": "<ratio>",
        "--coherence-ratio": "<ratio>",
        "--concept": "<name>",
        "--control": "<name>",
        "--control-apply-to": "<winner|topK>",
        "--control-margin": "<margin>",
        "--control-top-k": "<k>",
        "--corpus": "<path>",
        "--count": "<n>",
        "--decision": "<text>",
        "--deltas": "<d1,d2>",
        "--demo": "<" + DemoWorkspace.Backend.allCases.map(\.rawValue).joined(separator: "|") + ">",
        "--description": "<text>",
        "--dev-prompts": "<path>",
        "--directory": "<dir>",
        "--endpoint": "<key>",
        "--env-file": "<path>",
        "--env-prefix": "<path>",
        "--experiment": "<name>",
        "--extraction-rendering": "<json>",
        "--file-slug": "<slug>",
        "--executor": "<local|slurm>",
        "--gres": "<spec>",
        "--gpu-type": "<type>",
        "--hash": "<sha256>",
        "--held-out": "<n>",
        "--home": "<dir>",
        "--job-class": "<class>",
        "--job-id": "<id>",
        "--judge-pin": "<judge-name>=<revision>[:<dtype>]",
        "--judges": "<spec>",
        "--layer-fractions": "<f1,f2,…>",
        "--layers": "<L1,L2,…>",
        "--max": "<x>",
        "--max-tokens": "<n>",
        "--method": "<name>",
        "--min": "<x>",
        "--model": "<id>",
        "--name": "<name>",
        "--negative": "<text>",
        "--objective": "<metric>",
        "--ordinal-aggregation": "<name>",
        "--out": "<file>",
        "--parallel": "<n>",
        "--path": "<server-path>",
        "--payload": "<path>",
        "--plan-hash": "<sha256>",
        "--pool-from": "<k>",
        "--positive": "<text>",
        "--reading-position": "<label>",
        "--python-version": "<version>",
        "--prompt": "<text>",
        "--prompt-mode": "<mode>",
        "--prompts": "<path>",
        "--project-neutral": "<k>",
        "--reason": "<text>",
        "--reference": "<concept>",
        "--remote-repo": "<path>",
        "--revision": "<commit>",
        "--root": "<dir>",
        "--run": "<run-dir>",
        "--run-substrate": "<local|server>",
        "--sample-per-condition": "<n>",
        "--sample-seed": "<hex-or-int>",
        "--samples-per-item": "<n>",
        "--seat": "<seat>=<agent-artifact-path>",
        "--seed-policy": "<policy>",
        "--shape": "<contentPair|singleStimulus>",
        "--sha256": "<hex>",
        "--since": "<date>",
        "--site": "<id>",
        "--slots": "<spec>",
        "--source": "<run-dir>",
        "--squeue": "<command>",
        "--system": "<text>",
        "--tail": "<n>",
        "--target": "<rung>",
        "--template-id": "<id>",
        "--temperature": "<t>",
        "--threshold": "<ratio>",
        "--token": "<token>",
        "--url": "<server>",
        "--validation-count": "<n>",
        "--variant": "<server-path>",
        "--verb": "<verb>",
        "--walltime": "<hh:mm:ss>",
    ]

    /// Verb-qualified spellings, for the flags whose ARGUMENT differs.
    private static let verbMetavars: [String: String] = [
        "experiment attach --corpus": "<a,b,c>",
        // The digest `install update-plan` reports as `planSHA256`.
        "install update --expect": "<planSHA256>",
        // From the same closed vocabulary the 64-refusal prints, so help and
        // refusal cannot disagree (gate-5 dry run #2, P3).
        "experiment set-instruments --ordinal-aggregation":
            "<" + ExperimentStore.knownOrdinalAggregations.joined(separator: "|") + ">",
        "experiment set-sampling --prompt-mode":
            "<" + ExperimentStore.knownPromptModes.joined(separator: "|") + ">",
        "experiment set-sampling --seed-policy":
            "<" + ExperimentStore.knownSeedPolicies.joined(separator: "|") + ">",
        "experiment set-sampling --reasoning-effort":
            "<" + ReasoningEffort.vocabulary.joined(separator: "|") + ">",
        "experiment set-sampling --reasoning-max-tokens": "<n>",
        "experiment set-sampling --seeds": "<n>[,<n>…]",
        "remote fetch --out": "<dir>",
        "remote import --out": "<dir>",
        "remote lens-push --adopt": "<path-on-the-site>",
        "science lens-copy --from": "<workspace-dir>",
        "science lens-copy --plan-sha256": "<digest>",
        "results export --out": "<dir>",
        "docs cli-reference --path": "<file>",
        "concept import-chat --positive": "<chat.jsonl>",
        "concept import-chat --negative": "<chat.jsonl>",
        "concept import-chat --validation-pairs": "<n>",
        "concept import-chat --seed": "<n>",
        // The J-lens readout's layer lists accept ranges (20-24) beside
        // single indices, and every pin is a digest or an id.
        "experiment set-jlens-readout --layers": "<l,l-l,…>",
        "experiment set-jlens-readout --top-k-layers": "<l,l-l,…>",
        "experiment set-jlens-readout --fitted-layers": "<l,l-l,…>",
        "experiment set-jlens-readout --lens-sha256": "<sha256>",
        "experiment set-jlens-readout --lens-model": "<model-id>[@<revision>]",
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
    ]

    /// One line per flag. Imperative, and about the effect rather than the
    /// history.
    private static let purposes: [String: String] = [
        "--review-sha256": "External digest of the reviewed pack, workspace and input observations, from pack preview.",
        "--sidecar-sha256": "External SHA-256 of the reviewed vector sidecar, from experiment inspect-artifact.",
        "--source-concept": "Source dataset concept required by this vector artifact, if applicable.",
        "--eval-run": "Evaluation run used to establish the attached artifact's validation provenance, if applicable.",
        "--casting": "JSON file containing reviewed agents or explicit seat assignments.",
        "--rows": "JSON batch containing explicit casting rows and optional requested study names.",
        "--file-sha256": "External SHA-256 of the reviewed design file, from design inspect.",
        "--manifest-sha256": "External SHA-256 of the reviewed study file, from experiment manifest.",
        "--artifact-sha256": "External SHA-256 of the reviewed agent or vector file, from the corresponding inspection.",
        "--study-name": "Requested new study name; an occupied name receives a suffix reported in the result.",
        "--study": "Named source study whose reviewed saved settings update the design.",
        "--accept-mixed-environment":
            "Accept that this split run's shards ran under different software "
            + "or hardware, and merge them: the engine records what differed, "
            + "which conditions each shard ran, and the acceptance in the run "
            + "and its methods. The researcher's decision; without it, remote "
            + "merge shows what would be accepted and sends nothing.",
        "--review":
            "The review an acceptance is for: the name remote merge prints in "
            + "its accept command for what it showed. With it, the acceptance "
            + "is for that and nothing else; when the merge waits on something "
            + "else by then, nothing is sent and the answer shows what it "
            + "waits on now.",
        "--agent": "The promoted agent the policy perturbs.",
        "--agent-name": "Name the minted variant artifact.",
        "--allow-bootstrap": "Authorize the bootstrap step to run.",
        "--allow-controller-start":
            "Authorize submitting a controller job, where the last one recorded did not end before serving.",
        "--allow-open-auth-terminal": "Authorize opening the authentication Terminal.",
        "--allow-push": "Authorize deploying the server payload.",
        "--allow-unverified-epoch":
            "Accept a legacy run that carries no experiment-hash stamp.",
        "--alpha-units": "Whether alpha is denominated by the residual-stream norm.",
        "--alphas":
            "The sweep's dose ladder, ascending, in residual-norm units above "
            + "0 (0 is the baseline cell every sweep runs anyway).",
        "--band-width": "Layers per slot.",
        "--battery": "The capability battery every swept cell is scored on.",
        "--baseline": "Declare the explicit no-intervention arm.",
        "--bootstrap-partition": "Scheduler partition the bootstrap job runs in.",
        "--brief":
            "Return a short index instead of the full catalog: method and "
            + "operation ids, titles, one line of purpose each, and the "
            + "catalog hash.",
        "--bundle": "The bundle path, as an alternative to the positional.",
        "--capability-tolerance": "Allowed capability drop against baseline.",
        "--cell": "Override the sweep-selected cell, loudly.",
        "--check": "Compare the committed document with the tables; refuse on drift.",
        "--choice-prompts": "The hashed choice-prompt file the objective scores.",
        "--coherence-backstop": "Absolute distinct-2 no cell may fall below.",
        "--coherence-floor": "Absolute distinct-2 floor (the legacy rule).",
        "--coherence-ratio": "Coherence floor as a fraction of the baseline's distinct-2.",
        "--concept": "The concept this data is for; also names its destination.",
        "--control": "Attach a matched control condition to this arm.",
        "--control-apply-to": "Which swept cells the control runs against.",
        "--control-margin": "Margin the winner must beat its control by.",
        "--control-top-k": "How many cells topK covers.",
        "--corpus": "The neutral corpus the norms are measured on.",
        "--count": "How many rows the prompt asks for.",
        "--decision": "The decision each choice row puts to the model.",
        "--deltas": "Perturbation deltas around the anchor cell (default 0.2).",
        "--demo": "Open a verified copy of the Demo Workspace for this backend "
            + "instead of an empty workspace: mlx (this Mac, quick start), mps "
            + "(this Mac, full capabilities), or cuda (another machine).",
        "--description": "Free text stored on the manifest.",
        "--dev-prompts": "The dev split the sweep generates on.",
        "--directory":
            "The folder the link goes in (default ~/.local/bin).",
        "--dry-run": "Print what would be submitted and submit nothing.",
        "--endpoint":
            "The record-level parsed-value key the endpoint rules read "
            + "(default parsedMonths).",
        "--env-file": "Path of the environment file the bootstrap step installs.",
        "--env-prefix": "Remote path prefix for the created environment.",
        "--executor":
            "Where the server runs the job. Omitted: the server's own executor "
            + "(slurm on a cluster), except analyze and verify, which load no "
            + "model and run on the controller.",
        "--experiment": "The draft study the compiled scenario is pinned into.",
        "--extraction-rendering":
            "How the stimulus reaches the model: '{\"mode\": \"chatTemplate\"}' "
            + "or '{\"mode\": \"raw\"}' (the default, and what absent means). "
            + "A chat-template rendering may add '\"voice\": \"assistant\"' — "
            + "the stimulus as the model's own output — which this engine "
            + "refuses and the python-hf-transformers engine runs.",
        "--file-slug":
            "Name the compiled scenario file (default: the study's name).",
        "--follow":
            "Keep printing the log as it grows, until interrupted. Not with --json.",
        "--force":
            "Skip the evidence gates and stamp the manifest freezeForced, "
            + "with the skipped gates in forcedGatesSkipped, permanently.",
        "--gpu": "Also dispatch one Metal kernel, to prove the shaders load.",
        "--gres": "Scheduler GPU resource request.",
        "--gpu-type": "One of the site's declared GPU types for this managed job; omitted means the site default. The type is bound into planSHA256.",
        "--hash": "Expected artifact hash of the variant.",
        "--held-out": "Trailing rows marked split \"test\" — they decide the reader's sign.",
        "--help": "Print this surface and run nothing.",
        "--home": "Materialize the layout here instead of ~/SteerLab.",
        "--job-class": "Narrow the preview to one scheduler job class.",
        "--job-id": "Name the scheduler job explicitly instead of the recorded one.",
        "--json": "Print exactly one machine-readable envelope on stdout.",
        "--judge-pin":
            "Pin one LOCAL judge's revision (and optionally dtype), keyed by "
            + "judge name; repeat per judge. Freeze requires both of any "
            + "local judge naming a model other than the study model.",
        "--judges": "Judge panel: <name>:<kind>[:<model>[:<provider>]], comma-separated.",
        "--layer-fractions":
            "The sweep's layer axis as depths in [0, 1], ascending — the "
            + "portable form, resolved against whatever model is loaded.",
        "--layers":
            "The sweep's layer axis as absolute block indices, ascending — "
            + "converted to depths against the pinned model, which something "
            + "must already have been extracted for.",
        "--materialize-env":
            "Install the env file rendered from the site profile (the default).",
        "--max": "Upper bound of the outOfRange keep-window.",
        "--max-tokens": "Maximum tokens to generate (default 512).",
        "--method": "Extraction recipe for the named concepts.",
        "--min": "Lower bound of the outOfRange keep-window.",
        "--model": "The model id.",
        "--name": "Names the file the delivered data lands at.",
        "--negative": "What the negative pole IS — a second considered position, never the absence of the first.",
        "--no-control": "Omit the control condition.",
        "--no-materialize-env":
            "Let the bootstrap script synthesize its own env file from built-in "
            + "constants instead.",
        "--objective": "The sweep's selection metric.",
        "--open-auth-terminal": "Authorize opening the authentication Terminal.",
        "--ordinal-aggregation": "How ordinal readouts are aggregated.",
        "--out": "Write the same document to this file.",
        "--parallel":
            "Fan a Slurm run out across N GPU jobs (sent only when N > 1, "
            + "the executor is slurm, and the verb shards; the envelope "
            + "echoes what was sent and why not). Parts the cluster's job "
            + "limit refuses are held by the server and submitted as slots "
            + "free (`shardsHeld`, and a note on stderr); a part refused for "
            + "any other reason fails the submit, which exits nonzero.",
        "--path": "The server-side path, as an alternative to the positional.",
        "--payload": "Local directory pushed as the server payload.",
        "--plan-hash": "The reviewed plan this apply is allowed to run.",
        "--pool-from": "Read from token K onward instead of the last token.",
        "--positive": "What the positive pole IS, in a sentence or two.",
        "--reading-position":
            "Where the residual stream is read, by name: 'last content token', "
            + "'content offset 2', 'mean content from token 0', 'offset from "
            + "end 3', … (the legacy spelling of one of them is --pool-from; "
            + "declaring both is refused).",
        "--python-version": "Python version the remote environment is built with.",
        "--project-neutral":
            "Legacy pooled projection — draft-only and verification-blocked.",
        "--prompt": "The user turn to send.",
        "--prompt-mode": "How the prompt is rendered (default chatAssistant).",
        "--prompts": "Override the pinned task-prompt file (pin-checked when frozen).",
        "--reason": "Why the manual cell was chosen; recorded on the certificate.",
        "--redact": "Strip usernames and home paths so the report can be shared.",
        "--redenominate": "Also rewrite the artifact's norm units.",
        "--reference": "designatedReference only: the concept subtracted from the target.",
        "--refresh": "Also run the read-only remote validation before reporting.",
        "--remote-repo": "Remote path the payload is deployed to.",
        "--replace":
            "Repoint an existing link that points at another copy of SteerLab. A "
            + "file or link that is not SteerLab's is never replaced.",
        "--reread-choices":
            "Read every stored choice again with the current choice parser, for "
            + "this analysis only; the run is never changed.",
        "--revision": "Pin the model commit.",
        "--root": "Act on this install root instead of the running binary's own.",
        "--run": "The source run directory; absent, the newest completed run.",
        "--run-substrate": "Which engine's validate and battery evidence the gates read.",
        "--sample-per-condition":
            "Code a seeded, stratified subsample of this many records per "
            + "condition instead of the whole source run — the per-condition "
            + "n a power computation produces. Requires --sample-seed (a "
            + "subsample nobody can redraw is not evidence); per-response "
            + "coding only; an n above a condition's population refuses "
            + "rather than clamping. On a study that DECLARES its design "
            + "(experiment set-evaluation-sampling) this flag is a "
            + "cross-check, not an override: a value that differs from the "
            + "declaration refuses.",
        "--sample-seed":
            "The 64-bit seed the subsample is drawn with (decimal, or hex "
            + "with or without 0x), so anyone holding the seed and the source "
            + "run can redraw exactly these records. Requires "
            + "--sample-per-condition, and is stamped into the coding report "
            + "and the run config beside the derivation rule.",
        "--samples-per-item":
            "Responses per (condition, prompt) under the derivedSHA256 seed "
            + "policy (the fixed list runs one per listed seed) — 1 clears to "
            + "the default.",
        "--seed-policy":
            "How per-record sampling seeds are chosen above temperature 0: "
            + "derivedSHA256 derives one per (condition, prompt, sample) for "
            + "samples-per-item samples, at any count; manifestSeeds (the "
            + "default) runs each item once per listed seed (\"\" clears the "
            + "declaration).",
        "--seat":
            "Seat one agent artifact; repeat per seat. Unnamed seats stay baseline.",
        "--sha256": "Expected digest of the downloaded bundle.",
        "--since":
            "Only consider run directories stamped at or after this day or "
            + "instant.",
        "--site": "Name the server through the saved site registry.",
        "--slots": "Arm slots: <concept>:<layer>:<alpha>[:add|ablate], comma-separated.",
        "--source":
            "The server-side run directory the measurement verb reads "
            + "(default: the newest run under the study's own name). The one "
            + "spelling every surface uses — `bundle execute --source`, "
            + "`study submit --source` — and what makes a renamed "
            + "duplicate's evaluate reach its donor's run: a duplicate has "
            + "no runs under its own name, so without this the job dies at "
            + "discovery, before the measurement-drift tolerance can rule. "
            + "The server refuses an unreadable directory at SUBMIT time, "
            + "not on the compute node.",
        "--squeue": "Command that queries the scheduler's queue.",
        "--shape": "Which reader contrast the rows carry: content pair or single stimulus.",
        "--strip": "Strip the variant's interventions before generating.",
        "--system": "System text prepended to the turn.",
        "--tail":
            "Print the job's last N log lines (1 to 1000) and the tails of its "
            + "own scheduler output, then exit, instead of following the log.",
        "--target": "The lifecycle rung to reach (default connected).",
        "--template-id": "The task template the reader fit will use; every row declares it.",
        "--temperature": "Sampling temperature.",
        "--threshold": "Minimum cosine below which the comparison refuses.",
        "--token": "Bearer token for --url; --site reads it from the Keychain instead.",
        "--retry-refused-walltime":
            "Resume a split run that stopped after a day of refusals that gave "
            + "no reason at the walltime they refused (the one its status "
            + "names, even if an earlier --walltime set it), on purpose: right "
            + "when the cause was the cluster's job limit and slots have freed. "
            + "Without it, such a Resume is refused.",
        "--url": "Name an unmanaged server by URL.",
        "--validation-count": "How many held-out probe rows the prompt asks for.",
        "--variant": "The server-resident variant to generate through.",
        "--verb": "The explicit operation the submitted job runs; required for low-level submission.",
        "--walltime":
            "Scheduler wall-time request. On `remote resubmit` it OVERRIDES "
            + "the rendered script's own limit for the continuation — on the "
            + "scheduler's command line (flag beats header), so the script "
            + "itself is still re-submitted byte-for-byte. On `remote "
            + "science-plan`/`science-submit` it is the managed job's own "
            + "limit (HH:MM:SS, at most the site cap), bound into planSHA256; "
            + "omitted, an operation with a calibrated estimate gets a "
            + "backfill-sized default and everything else the site default.",
        "--write": "Rewrite this engine's marked regions in place.",
    ]

    private static let verbPurposes: [String: String] = [
        "science input-plan --lens-reference":
            "Refer to each lens the request names by its copy in the site's lens "
            + "library, and leave the lens file out of the plan.",
        "science package --lens-reference":
            "Refer to each lens the request names by its copy in the site's lens "
            + "library, and leave the lens file out of the archive. The input plan "
            + "must have been reviewed with the same flag.",
        "science lens-copy --from": "The folder of the workspace that holds the lens.",
        "science lens-copy --plan-sha256":
            "The planSHA256 the review showed. With it the lens is copied; without "
            + "it the copy is reviewed and nothing is written.",
        "remote lens-push --adopt":
            "The path, on the site, of a copy of the lens's converted file placed "
            + "there with the site's own transfer tool. The site checks it against "
            + "the lens's hash and keeps it; nothing is uploaded.",
        "concept import-chat --positive":
            "Chat-format JSONL whose assistant replies express the concept: "
            + "one {\"messages\": [user, assistant]} object per line.",
        "concept import-chat --negative":
            "The matching chat file whose replies do not: row i answers the "
            + "same user prompt as row i of --positive.",
        "concept import-chat --validation-pairs":
            "Hold out this many pairs as validation.jsonl instead of using "
            + "them for extraction (requires --seed).",
        "concept import-chat --seed":
            "The seed the held-out pairs are drawn with, 0 to "
            + "\(ChatConceptImport.maximumSeed); recorded in provenance.json.",
        "experiment attach --corpus": "Extra corpus members for emotionGrandMean.",
        "install version --check":
            "Ask GitHub once now, whatever the app's automatic-checks setting, the way "
            + "Check for Updates… does in the app.",
        "install update --expect":
            "The planSHA256 install update-plan reported for the plan the researcher "
            + "approved; a plan that changed since is refused.",
        "install update --yes":
            "Say that the researcher approved that plan. Without it nothing is "
            + "downloaded or replaced.",
        // The J-lens readout. The lens pins are typed here because this
        // engine never reads a lens record; the Python client's --dry-run
        // prints all of them with this verb's spelling (result.macCommand).
        "experiment set-jlens-readout --layers":
            "The source layers the readout reads (required), as indices or "
            + "ranges such as 20-24.",
        "experiment set-jlens-readout --top-k":
            "Record the k highest-scoring tokens at each armed layer, 0 to 50 "
            + "(default 0, none). Each top-k layer costs a full-vocabulary "
            + "projection per generated token.",
        "experiment set-jlens-readout --top-k-layers":
            "Read the top-k at these armed layers only (default: every armed "
            + "layer).",
        "experiment set-jlens-readout --watchlist":
            "Token ids whose scores are recorded at every armed layer, at most "
            + "64. Needs no full-vocabulary projection.",
        "experiment set-jlens-readout --no-companion":
            "Leave out the logit-lens companion, the same readout without the "
            + "lens, which halves the cost and removes the control.",
        "experiment set-jlens-readout --qualification":
            "Pin this passing qualification of the lens for the study's "
            + "runtime. Freeze needs one.",
        "experiment set-jlens-readout --tokenizer-hash":
            "The study model's tokenizer hash, as the Python client prints it. "
            + "Without it, tokenizerHash and configHash are not pinned.",
        "experiment set-jlens-readout --lens-sha256":
            "The lens tensor's SHA-256 (source.tensorSHA256 in its lens.json; "
            + "required to declare).",
        "experiment set-jlens-readout --lens-model":
            "The model the lens was fitted on, with @<revision> when the lens "
            + "records one (required to declare).",
        "experiment set-jlens-readout --fitted-layers":
            "The lens's fitted source layers (sourceLayers in its lens.json; "
            + "required to declare).",
        "experiment set-jlens-readout --max-armed-layers":
            "Raise or lower the armed-layer ceiling (engine default 8).",
        "experiment set-jlens-readout --max-observations":
            "Raise or lower the whole-study observation ceiling (engine "
            + "default 2,000,000).",
        "experiment set-jlens-readout --max-trace-bytes":
            "Raise or lower the whole-study trace-size ceiling in bytes "
            + "(engine default 2 GiB).",
        "experiment set-jlens-readout --max-full-vocab-projections":
            "Raise or lower the whole-study compute ceiling (engine default "
            + "200,000 full-vocabulary projections).",
        "experiment set-jlens-readout --keep-tokens":
            "Also set recordTokenIDs, so the exact sampled tokens are kept and "
            + "the run can be replayed exactly.",
        "experiment set-jlens-readout --dry-run":
            "Check, pin, and price the readout, and write nothing.",
        // The prompt reading (issue #6): read by the Python engine.
        "experiment set-prompt-reading --single-pass":
            "Read every prompt in one pass.",
        "experiment set-prompt-reading --chunk-tokens":
            "Read a long prompt in chunks of this many tokens (1 or more). "
            + "Needs --above-tokens.",
        "experiment set-prompt-reading --above-tokens":
            "Chunk only prompts longer than this many tokens (0 or more), and "
            + "never a prompt shorter than one chunk.",
        "experiment set-prompt-reading --clear":
            "Remove the declaration; the engine's device default applies again.",
        "experiment set-prompt-reading --dry-run":
            "Check the reading and say what would be declared, and write nothing.",
        // A compiled panel binds the STUDY's model and sampling settings, so
        // these three default from the target manifest and, when given,
        // overwrite it — the manifest stays the one place they are decided.
        "panel compile --model":
            "Override the study's base model before casting (default: the "
            + "manifest's).",
        "panel compile --temperature":
            "Override the study's temperature before casting (default: the "
            + "manifest's).",
        "panel compile --max-tokens":
            "Override the study's max tokens before casting (default: the "
            + "manifest's).",
        "experiment set-sweep-grid --max-tokens":
            "Tokens generated per swept cell (default 80) — the grid's cost "
            + "multiplier, not the study's generation length.",
        // The TOP-LEVEL sampling fields, disambiguated from the sweep grid's
        // per-cell budget and `panel compile`'s pre-cast overrides.
        "experiment set-sampling --temperature":
            "The study's sampling temperature (default 0 = greedy, so every "
            + "run repeats exactly; above 0, either engine samples each record "
            + "with its own seed).",
        "experiment set-sampling --max-tokens":
            "Maximum tokens generated per record (default 512) — the study's "
            + "generation length, not the sweep grid's per-cell budget.",
        "experiment set-sampling --prompt-mode":
            "How the prompt is rendered (default chatAssistant; \"\" clears "
            + "the declaration).",
        "experiment set-sampling --reasoning-effort":
            "The reasoning effort the chat template is rendered with (default "
            + "off; the legacy qwenThinkingEnabled true meant xhigh). A non-off "
            + "value needs --reasoning-max-tokens and a model with a thinking "
            + "mode; off retires the budget.",
        "experiment set-sampling --reasoning-max-tokens":
            "The reasoning block's own token cap, counted up to </think>; "
            + "--max-tokens is then the answer budget, counted from the token "
            + "after it. Required beside a non-off --reasoning-effort, refused "
            + "beside off.",
        "experiment set-sampling --seeds":
            "The fixed seed list, replacing the one the study has: "
            + "comma-separated whole numbers, order kept, each seed once. Under "
            + "the fixed list each item runs once per seed; at temperature 0 "
            + "every seed gives the same response, so list one.",
        "experiment create --model": "The model this experiment is pinned to (required).",
        "vectors backfill-norms --model": "Load this model for the measurement.",
        "vectors mirror-poles --concept":
            "The mirrored pole's concept name (required) — it must differ from "
            + "the source's, because the negated direction points at the "
            + "opposite pole.",
        "vectors mirror-poles --output-name":
            "File name for the new artifact inside its run directory "
            + "(default: the mirrored concept name).",
        "remote fetch --out": "Download into this directory (default `.`).",
        "remote import --out": "Download into this directory (default .steerlab-downloads).",
        "results export --out":
            "Write the export into this new or empty folder (default: a new "
            + "folder under the workspace's exports/). A folder inside runs/ "
            + "is refused.",
        "results export --run":
            "The run directory to export; absent, the newest completed run, "
            + "with its newest analysis (one of its current records first) and evaluation.",
        "results report --out":
            "Write the page to this file (default: reports/<study>/<run>/report.html "
            + "in the workspace). A file inside runs/ is refused.",
        "results report --run":
            "The run directory to show; absent, the newest completed run, with its "
            + "newest analysis (one of its current records first) and evaluation.",
        "docs cli-reference --path": "The document to read or rewrite.",
        "cluster controller start --allow-controller-start":
            "Accepted and ignored: typing this verb IS the authorization.",
        "cluster bootstrap plan --replace-env-file":
            "Plan to replace the environment file already on the site with the "
            + "profile's render, instead of keeping it. The plan shows the "
            + "difference, its hash covers the installed file, and the old file "
            + "is kept beside the new one.",
        "cluster sites export --out": "Write the profile to this file.",
        "cluster sites import --force":
            "Replace a site the registry already holds (default: refuse).",
        "cluster import --dry-run":
            "Print the classification, what would transfer, what is still in "
            + "progress, and the purge-eligibility report; transfer and write "
            + "nothing.",
        "cluster import --reimport-drifted":
            "For every directory refused as drifted, also bring the cluster's "
            + "copy home beside it as <name>-reimport (a new directory; the "
            + "local one is never rewritten).",
        "install stamp --revision":
            "Record this source revision in the stamp (the build's git SHA).",
    ]

    /// `--method <name>`, or `--force` for a valueless flag.
    public static func spelling(_ flag: String, verb: String? = nil, takesValue: Bool)
        -> String
    {
        guard takesValue else { return flag }
        return "\(flag) \(metavar(flag, verb: verb))"
    }

    /// The argument's placeholder. `<value>` is the honest fallback for a flag
    /// nobody has glossed yet — never an invented shape.
    public static func metavar(_ flag: String, verb: String? = nil) -> String {
        if let verb, let named = verbMetavars["\(verb) \(flag)"] { return named }
        if let verb, verb.hasPrefix("playground "), let named = playgroundFlags[flag]?.metavar {
            return named
        }
        return metavars[flag] ?? "<value>"
    }

    /// The flag's one line, or empty when it has none.
    public static func purpose(_ flag: String, verb: String? = nil) -> String {
        if let verb, let named = verbPurposes["\(verb) \(flag)"] { return named }
        if let verb, verb.hasPrefix("playground "), let named = playgroundFlags[flag]?.purpose {
            return named
        }
        return purposes[flag] ?? ""
    }

    /// The `playground` family's flags. One table for the family, because its
    /// verbs share them and several of the names (`--agent`, `--mode`,
    /// `--from`, `--model`) mean something else on other families' verbs. A
    /// verb-qualified entry above still wins.
    private static let playgroundFlags: [String: (metavar: String?, purpose: String)] = [
        "--site": (nil, "The engine of a saved cluster site. Its token is read from the Keychain."),
        "--url": (nil, "A workbench engine by address. Its token is read from the Keychain item for that address, or from STEERLAB_AUTH_TOKEN; it is never typed."),
        "--local": (nil, "The Python engine the app started on this Mac for this workspace. It is found through the workspace, and this command never starts one."),
        "--allow-gpu-session": (nil, "Authorize starting a GPU session, which spends allocation on the cluster."),
        "--gres": ("<spec>", "The scheduler's GPU request for the session, for example gpu:A100:1; omitted, the site's own default."),
        "--partition": ("<partition>", "The scheduler partition for the session; omitted, the site's own default."),
        "--walltime": ("<hh:mm:ss>", "The session's time limit; omitted, the site's own default."),
        "--idle-minutes": ("<n>", "How long the session may sit idle before it ends itself; omitted, the site's own default."),
        "--memory": ("<size>", "The session's memory request, as the scheduler spells it; omitted, the site's own default."),
        "--cpus": ("<n>", "The session's CPU count; omitted, the site's own default."),
        "--allow-download": (nil, "Authorize a load that downloads the model into the engine's cache first. Without it the engine is told to load from its cache alone. An engine that cannot say what is in its cache, or cannot be told to load without downloading, needs it for every load."),
        "--revision": ("<commit>", "The model commit to load or to answer with. `say` answers only where the model is loaded at that revision. Not with --agent, which carries its own."),
        "--dtype": ("<dtype>", "The precision to load the weights in: auto (the default), bfloat16, float16, or float32 (bf16, fp16, fp32). A model that is already loaded at the same revision in another precision is not loaded a second time."),
        "--transcript": ("<name>", "The transcript: a name for a file in the workspace's playground/ folder, or a path inside that folder. `say` and `seed` create it when it is not there."),
        "--text": ("<text>", "The turn's text. Whitespace at its two ends is not kept, because the engine does not show it to the model."),
        "--text-file": ("<file>", "Read the turn's text from a UTF-8 file, for a long or multi-line turn."),
        "--continue": (nil, "Continue the last assistant turn from where it stops, instead of answering a user turn."),
        "--agent": ("<name>", "Steer with an agent the engine holds, by its name or its path there."),
        "--vector": ("<artifact>", "Start a steering cell with this vector: its path on the engine (runs/<run>/<name>) or its concept. Repeat the cell's flags for another cell."),
        "--layer": ("<n|all>", "The layer of the cell that the last --vector started. An ablation also takes `all`, for every layer."),
        "--strength": ("<s>", "The cell's strength, as a multiple of the residual norm at its layer; for an ablation, the fraction of the direction removed (1 removes all of it). No cap applies here."),
        "--mode": ("<add|ablate>", "Whether the cell adds its vector (the default) or removes its direction."),
        "--centering": ("<neutralMean|none>", "For an ablation: remove the direction after centering it on the vector's stored neutral mean (default none)."),
        "--band-width": ("<k>", "How many layers each added cell covers: an odd number, the cell's layer and the same number of layers on each side (default 1)."),
        "--model": ("<id>", "The model that answers; needed only when more than one model is loaded. With `seed`, the model whose chat template the turn order is checked against."),
        "--system": ("<text>", "The system prompt for this turn."),
        "--temperature": ("<t>", "Sampling temperature (default 0, or the agent's own). Above 0 a turn cannot be generated again exactly, because the engine takes no seed here."),
        "--max-tokens": ("<n>", "Maximum tokens to generate (default 512)."),
        "--prompt-mode": ("<chatAssistant|rawCompletion>", "How the transcript is rendered for the model (default chatAssistant, or the agent's own)."),
        "--thinking": (nil, "Let the model think before it answers, where the model has a thinking switch."),
        "--role": ("<user|assistant>", "Who the added turn speaks as."),
        "--turn": ("<n>", "The turn to change, counted from 1."),
        "--from": ("<n>", "The last turn the new transcript keeps, counted from 1."),
        "--to": ("<name>", "The new transcript's name. A file that is already there is never replaced."),
    ]
}

/// Renders one verb's (or one family's) declared surface.
public enum ExperimentCLIHelp {

    /// The binary's name in every synopsis line.
    public static let program = "steerlab-cli"

    /// Every family the declarative table covers, in reading order.
    public static let families: [String] = {
        var seen: Set<String> = []
        return ExperimentCLIParser.specs.compactMap { spec in
            seen.insert(spec.namespace).inserted ? spec.namespace : nil
        }
    }()

    /// The verbs of one family, in table order.
    public static func specs(inFamily family: String) -> [ExperimentCLIVerbSpec] {
        ExperimentCLIParser.specs.filter { $0.namespace == family }
    }

    /// `steerlab-cli experiment attach <name> <concept>… [--method <name>] …` —
    /// the one-line synopsis, flags in sorted order so the rendering is stable.
    public static func synopsis(
        _ spec: ExperimentCLIVerbSpec, includeProgram: Bool = true,
        includeSharedFlags: Bool = true
    ) -> String {
        var parts: [String] = []
        if includeProgram { parts.append(program) }
        parts.append(spec.label)
        if !spec.positional.isEmpty { parts.append(spec.positional) }
        for flag in orderedFlags(spec) {
            // The reference document lists the three shared agent flags once
            // per region rather than on all thirty-nine lines; `--help` prints
            // them, because a caller reading one page has no region note.
            if !includeSharedFlags, Self.sharedFlags.contains(flag),
                !(flag == ExperimentCLIParser.outFlag && spec.ownsOutFlag)
            {
                continue
            }
            let takesValue = takesValue(flag, spec: spec)
            let spelling = CLIFlagVocabulary.spelling(
                flag, verb: spec.label, takesValue: takesValue)
            parts.append(
                spec.requiredFlags.contains(flag) ? spelling : "[\(spelling)]")
        }
        return parts.joined(separator: " ")
    }

    /// The flags every agent-path verb carries.
    public static let sharedFlags: Set<String> = [
        ExperimentCLIParser.helpFlag, ExperimentCLIParser.jsonFlag,
        ExperimentCLIParser.outFlag,
    ]

    /// Every flag the verb accepts, sorted, `--help` included. The shared agent
    /// flags are part of the surface: a caller cannot be expected to know that
    /// `--json` is universal but `--out` is not.
    public static func orderedFlags(_ spec: ExperimentCLIVerbSpec) -> [String] {
        spec.declaredFlags
    }

    public static func takesValue(_ flag: String, spec: ExperimentCLIVerbSpec) -> Bool {
        if spec.valueFlags.contains(flag) { return true }
        if spec.booleanFlags.contains(flag) { return false }
        return flag == ExperimentCLIParser.outFlag
    }

    /// A sentence every help page of one family carries: what holds for the
    /// whole family, said where a caller reading one verb's page meets it.
    public static let familyNotes: [String: String] = [
        "playground":
            "Exploratory: nothing this family writes is a study's evidence. Its "
            + "transcripts stay in the workspace's playground/ folder, and steering "
            + "strengths are free here."
    ]

    /// One verb's `--help` page.
    public static func text(for spec: ExperimentCLIVerbSpec) -> String {
        var lines: [String] = ["usage: " + synopsis(spec)]
        if !spec.purpose.isEmpty { lines.append(""); lines.append(spec.purpose) }
        if let note = familyNotes[spec.namespace] { lines.append(""); lines.append(note) }
        let flags = orderedFlags(spec)
        if !flags.isEmpty {
            lines.append("")
            lines.append("flags:")
            let spellings = flags.map {
                CLIFlagVocabulary.spelling(
                    $0, verb: spec.label, takesValue: takesValue($0, spec: spec))
            }
            let width = min(spellings.map(\.count).max() ?? 0, 34)
            for (spelling, flag) in zip(spellings, flags) {
                var purpose = CLIFlagVocabulary.purpose(flag, verb: spec.label)
                if spec.requiredFlags.contains(flag) {
                    purpose = purpose.isEmpty
                        ? "Required." : purpose + "  (required)"
                }
                if purpose.isEmpty {
                    lines.append("  " + spelling)
                } else {
                    let padding = String(
                        repeating: " ", count: max(2, width + 2 - spelling.count))
                    lines.append("  " + spelling + padding + purpose)
                }
            }
        }
        lines.append("")
        lines.append(exitCodeLine)
        return lines.joined(separator: "\n") + "\n"
    }

    /// One family's `--help` page: every verb it owns, with its purpose.
    ///
    /// A family that IS one verb (`init`) has no roster to print — the verb
    /// page is the family page, and printing a one-row table with an empty
    /// verb name would be a worse answer to the same question.
    public static func familyText(for family: String) -> String {
        if let bare = ExperimentCLIParser.bareSpec(namespace: family) {
            return text(for: bare)
        }
        let specs = specs(inFamily: family)
        guard !specs.isEmpty else {
            return "usage: \(program) <verb> …\n  families: "
                + families.joined(separator: " | ") + "\n"
        }
        var lines = ["usage: \(program) \(family) <verb> …", ""]
        if let note = familyNotes[family] { lines += [note, ""] }
        let width = min(specs.map { $0.verb.count }.max() ?? 0, 22)
        for spec in specs {
            let padding = String(
                repeating: " ", count: max(2, width + 2 - spec.verb.count))
            lines.append("  " + spec.verb + padding + spec.purpose)
        }
        lines.append("")
        lines.append(
            "\(program) \(family) <verb> --help prints one verb's arguments.")
        lines.append(exitCodeLine)
        return lines.joined(separator: "\n") + "\n"
    }

    // MARK: The top-level page

    /// One line of `steerlab-cli --help`: how the entry is typed and what it
    /// is for. A table rather than a string literal because the audit's drift
    /// finding D8 WAS that literal — it omitted `panel` and `vectors`, and an
    /// unlisted family is indistinguishable from an absent one to a caller
    /// with no checkout to read.
    public struct TopLevelEntry: Sendable {
        public let synopsis: String
        public let purpose: String

        public init(synopsis: String, purpose: String) {
            self.synopsis = synopsis
            self.purpose = purpose
        }
    }

    /// Global flags: the ones that are read before any verb sees the argument
    /// list, and so belong to no family.
    public static let globalFlags: [TopLevelEntry] = [
        .init(
            synopsis: "--workspace <dir>",
            purpose: "Data workspace root (precedence: --workspace > "
                + "STEERLAB_WORKSPACE env > app-persisted choice > the code checkout)."),
        .init(
            synopsis: "--version",
            purpose: "Print this build's version and install layout, and whether a "
                + "newer SteerLab release is out (the same report as `install version`)."),
        .init(
            synopsis: "--help",
            purpose: "Print this page. `<family> --help` lists a family's "
                + "verbs; `<family> <verb> --help` prints one verb's arguments."),
        .init(
            synopsis: "--json",
            purpose: "Declared on every agent-path verb: exactly one envelope "
                + "on stdout, every diagnostic on stderr."),
    ]

    /// Every family the binary dispatches, in reading order. The families the
    /// declarative table covers are generated from it; the three that live
    /// outside it — `cluster` has its own table, and `artifacts`, `serve`,
    /// `--config` are not on the agent path — are declared here, and
    /// `topLevelNamesEveryDispatchedFamily` is what stops that list rotting.
    /// (`panel` joined the table with `panel compile`, open-issues §18.)
    public static let topLevelEntries: [TopLevelEntry] = [
            .init(
                synopsis: "init [--home <dir>]",
                purpose: "Create the home layout's Workspaces/ and Sites/."),
            .init(
                synopsis: "workspace init | inspect | handoff | guide …",
                purpose: "Create a workspace, get the first steps for a coding assistant, or read its guide."),
            .init(synopsis: "setup start | inspect | plan | apply | repair …",
                purpose: "First-run readiness and reviewed client setup."),
            // Third, because it is where a new study starts: the interview
            // comes before any `experiment` verb.
            .init(
                synopsis: "authoring study <intent> | prompt <kind> …",
                purpose: "The study interview (start here), and generation prompts for missing study data."),
            .init(
                synopsis: "concept import-chat <name> …",
                purpose: "Create a concept from paired chat-format files."),
            .init(
                synopsis: "experiment <verb> <name> …",
                purpose: "The study lifecycle."),
            .init(
                synopsis: "results export <study> [--run <run-dir>] [--out <dir>]",
                purpose: "Export a run's results as tables, transcripts, a methods summary, and a codebook."),
            .init(
                synopsis: "results report <study> [--run <run-dir>] [--out <file>]",
                purpose: "Write a run's results as one readable page to open in a browser or send."),
            .init(synopsis: "pack preview | apply | export …", purpose: "Review and import study packs, or export text inputs and dependency names."),
            .init(synopsis: "agent list | inspect <path> | create <name> | delete <path>", purpose: "Make an agent by hand, or inspect local agents for reviewed attachment."),
            .init(synopsis: "design list | inspect | describe | instantiate | batch | save | update …", purpose: "Inspect, save and revise designs, or create studies from reviewed castings."),
            .init(
                synopsis: "playground start | status | load | say | seed | edit | branch | show | stop …",
                purpose: "Exploratory: load a model, steer it, and converse, on a cluster "
                    + "site or this Mac. Never a study's evidence."),
            .init(
                synopsis: "data check <experiment> | custody <run-id> | verify-custody <receipt-sha256>",
                purpose: "Study-data readiness and local evidence custody."),
            .init(
                synopsis: "vectors <verb> …", purpose: "Vector artifacts."),
            .init(
                synopsis: "remote <verb> (--site <id> | --url <server>)",
                purpose: "Cluster client."),
            .init(synopsis: "cluster <verb> …", purpose: "Cluster lifecycle."),
            .init(
                synopsis: "install version | update-plan | update | link | stamp | verify",
                purpose: "This build's identity and whether a newer release is out, a "
                    + "reviewed update of the app, its link on your PATH, and the "
                    + "integrity of its install."),
            .init(
                synopsis: "science list [--brief] | guide <method> | operation <operation>",
                purpose: "Shared method guidance and supported execution interfaces."),
            .init(
                synopsis: "docs cli-reference [--check | --write]",
                purpose: "Regenerate the reference document."),
            .init(
                synopsis: "panel <verb> …",
                purpose: "Panel scenarios and seat casting."),
            .init(
                synopsis: "model plan | install | capabilities | set-capability …",
                purpose: "Local model preparation and chat-template capabilities."),
            .init(
                synopsis: "artifacts audit [--json]",
                purpose: "Vector-sidecar audit."),
            .init(
                synopsis: "serve [--port N]",
                purpose: "The loopback web front end."),
        .init(
            synopsis: "--config <path.json>",
            purpose: "Smoke-test / toy-concept tasks."),
    ]

    /// `steerlab-cli --help`, and the body of the generated `swift-global`
    /// region.
    public static var topLevelText: String {
        var lines = [
            "usage: \(program) [--workspace <dir>] <family> <verb> … "
                + "[--help] [--json]",
            "",
        ]
        let width = min(
            topLevelEntries.map(\.synopsis.count).max() ?? 0, 44)
        for entry in topLevelEntries {
            let padding = String(
                repeating: " ", count: max(2, width + 2 - entry.synopsis.count))
            lines.append("  " + entry.synopsis + padding + entry.purpose)
        }
        lines.append("")
        lines.append("global flags:")
        let flagWidth = min(globalFlags.map(\.synopsis.count).max() ?? 0, 22)
        for flag in globalFlags {
            let padding = String(
                repeating: " ", count: max(2, flagWidth + 2 - flag.synopsis.count))
            lines.append("  " + flag.synopsis + padding + flag.purpose)
        }
        lines.append("")
        lines.append(exitCodeLine)
        return lines.joined(separator: "\n") + "\n"
    }

    /// The state vocabulary, in one line, on every page — an agent reading a
    /// help page is about to read an exit code.
    public static let exitCodeLine =
        "exit codes: 0 ok · 64 malformed invocation · 65 refused · 66 not found "
        + "· 70 failed  (--json: the envelope's `state` is authoritative)"

    /// The same page as data, for `--json`. A machine caller should not have to
    /// parse the columns a human reads.
    public static func payload(for spec: ExperimentCLIVerbSpec) -> [String: JSONValue] {
        var flags: [JSONValue] = []
        for flag in orderedFlags(spec) {
            let takesValue = takesValue(flag, spec: spec)
            var entry: [String: JSONValue] = [
                "flag": .string(flag),
                "takesValue": .bool(takesValue),
                "purpose": .string(CLIFlagVocabulary.purpose(flag, verb: spec.label)),
            ]
            if takesValue {
                entry["value"] = .string(
                    CLIFlagVocabulary.metavar(flag, verb: spec.label))
            }
            flags.append(.object(entry))
        }
        var page: [String: JSONValue] = [
            "verb": .string(spec.label),
            "purpose": .string(spec.purpose),
            "positional": .string(spec.positional),
            "synopsis": .string(synopsis(spec)),
            "flags": .array(flags),
        ]
        if let note = familyNotes[spec.namespace] { page["note"] = .string(note) }
        return page
    }

    /// The family page as data.
    public static func familyPayload(for family: String) -> [String: JSONValue] {
        if let bare = ExperimentCLIParser.bareSpec(namespace: family) {
            return payload(for: bare)
        }
        var page: [String: JSONValue] = [
            "family": .string(family),
            "verbs": .array(
                specs(inFamily: family).map { spec in
                    .object([
                        "verb": .string(spec.label),
                        "purpose": .string(spec.purpose),
                        "synopsis": .string(synopsis(spec)),
                    ])
                }),
        ]
        if let note = familyNotes[family] { page["note"] = .string(note) }
        return page
    }
}
