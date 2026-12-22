# CLI reference — `steerlab-cli` (Swift) and `steerlab-server` (Python)

Complete, code-derived reference for both engines' command lines. Every flag
below was read out of the dispatch code, not remembered:

- Swift: `Sources/steerlab-cli/main.swift` — the CLI's dispatch lives in that
  one file and calls into `ExperimentKit`/`SteeringKit`. The exception is the
  `cluster` namespace (§3.9), whose parsing, serialization, and orchestration
  live in `ExperimentKit/ClusterCLI*.swift` so the wizard and the CLI cannot
  become two cluster implementations.
- Python: `Server/steerlab_server/cli.py`, plus `api/submissions.py`,
  `api/executors.py`, `api/app.py`, `experiment/bundles.py` and
  `experiment/sharding.py` for the behavior behind the flags.

A **third** command line, the cross-platform `steerlab` **client**, is §1.4. It
is a different product from the Swift `steerlab-cli` — a smaller verb surface
and no model loading — and the generated regions below do not cover it.

**Both CLIs have `--help`** (2026-08-18): `steerlab-cli experiment freeze
--help`, `steerlab-server study submit --help`, `steerlab-cli cluster ensure
--help`, and the family form (`steerlab-cli experiment --help`). It runs
nothing and exits 0, and under `--json` the page comes back inside the envelope
as data. See §7.7 for what is and is not covered.

**The marked regions of this document are generated** from the same declarative
verb tables `--help` renders from — `<!-- GENERATED:<id> BEGIN -->` …
`<!-- GENERATED:<id> END -->`, `swift-*` from the Swift tables and `server-*`
from the Python one. Do not hand-edit inside a marker: run
`steerlab-cli docs cli-reference --write` and
`steerlab-server docs cli-reference --write`, then commit. A drifted region
fails `CLIReferenceGenerationTests.generatedRegionsMatchCommittedDocument`
(Swift) and `test_cli_reference_regions_match` (Python). Everything outside the
markers is hand-written prose and is the document's real value — keep it in sync
by hand.

Scope: what the commands do and what they refuse. Not the study workflow — see
`docs/CONDUCTING-A-STUDY.md` for the order to run things in, and §7 below for
the known gaps and traps.

---

## 1. Orientation

### 1.1 Invocation

```bash
# Swift — build with xcodebuild first (SwiftPM cannot build the Metal shaders).
# CLANG_COVERAGE_MAPPING=NO: without it the auto-generated scheme instruments
# even plain builds with coverage (the binary then sheds default.profraw files).
xcodebuild build -skipMacroValidation -scheme steerlab-cli \
  -destination 'platform=macOS' CLANG_COVERAGE_MAPPING=NO \
  -derivedDataPath .deriveddata.nosync
DYLD_FRAMEWORK_PATH=.deriveddata.nosync/Build/Products/Debug \
  .deriveddata.nosync/Build/Products/Debug/steerlab-cli <verb> …

# Python — console script, or the module (identical entry point)
Server/.venv.nosync/bin/steerlab-server <verb> …
Server/.venv.nosync/bin/python -m steerlab_server.cli <verb> …
```

### 1.2 Which engine does what

Both engines implement the same artifact model and most of the same verbs, but
they are not interchangeable:

| Capability | Swift `steerlab-cli` | Python `steerlab-server` |
|---|---|---|
| Authoring (create/attach/freeze/duplicate) | yes | **no** — verify/read only; authoring is the HTTP API or the app |
| extract / validate / sweep / run | yes (MLX, seeded sampling) | yes (PyTorch/HF, seeded sampling) |
| analyze / evaluate / rescore-style | yes | yes |
| `pipeline` (chained stages) | **no** | yes |
| Cluster ops (Slurm, jobs, bundles) | client only (`remote …`) | yes (server-side) |
| Cluster *lifecycle* (auth, push, bootstrap, controller, tunnel, connect) | yes (`cluster …`, §3.9) | **no** — it is the Mac's job to reach the cluster, not the cluster's |
| LoRA fine-tuning | **no** (adapters are a server-native `hf-peft-lora` artifact) | yes (`finetune …`, §5.5; evidence-grade training is a Slurm job) |
| J-lens reading instruments | **no** (server-side by rule; the app renders lens artifacts) | yes (`jlens …`, any model with a published lens) |
| Web server | `serve` (loopback only, no `--host`) | `serve` (host configurable) |

Vectors do **not** transfer between engines: re-extract and re-validate on the
substrate a study runs on. `vectors compare` (both CLIs, key-identical JSON) is
the parity check.

### 1.4 The `steerlab` client (preview)

There is a **third** command line, new and not yet covered by the generated
regions of this document: `steerlab`, a cross-platform Python client that
**authors a local workspace** and **hands hash-pinned bundles to a runner** —
`Server/steerlab_server/client_cli.py`, installed by the same package as
`steerlab-server`. It is the Phase-1b + Phase-2 + Phase-3 + Phase-5 deliverable
of the portability program; `docs/PORTABILITY-CONTRACTS.md` §7–§10 are its
reference, and this note exists so a reader of *this* document is not left
believing there are only two.

**`steerlab` and `steerlab-cli` are two products, not two spellings.** The
Swift `steerlab-cli` is the Mac instrument — workspace bootstrap and the whole
measured lifecycle (§3). The Python `steerlab` is this client — authoring, the
bundle round trip, and `run`. Both create workspaces (`workspace init`), but neither answers the other's
lifecycle verbs: there is no `steerlab experiment extract`, no
`steerlab cluster …`, and typing one is a `64`, not a fallback. Nothing in this
section asks you to run a Swift verb under `steerlab`.

Each says which one it is, and the two answers are unmistakable:

| you typed | a correct install answers |
|---|---|
| `steerlab-cli --version` | the install report, ending in **7/7 resource families resolved** |
| `steerlab --version` | `steerlab <version> (client)` — one line, no resource families |

If `steerlab --version` prints a resource-family report, the name on that PATH
is a leftover symlink or shim to the Swift CLI. Remove it: the console script
owns the spelling.

**Platforms.** The client is the portable half, and one verb is not:

| | macOS | Linux | Windows |
|---|---|---|---|
| authoring (`experiment`, `concept`, `bundle package`/`inspect`/`import`) | yes | yes | untested |
| driving a remote runner (`runner …` except `serve`, and `run`) | yes | yes | untested |
| **executing locally** (`runner serve`, the `[runner]` extra) | yes | yes | **no — refused** |
| the Mac lifecycle (`steerlab-cli`: extract/validate/sweep/run/analyze, `cluster …`) | Apple silicon only | — | — |

**Windows is out of scope.** It is not tested, not supported, and no part of it
is promised. The client is pure Python and imports nothing platform-specific on
its authoring path, so in principle authoring, freezing, packaging and remote
submission are the half that could work there — but "in principle" is the whole
claim, and no CI proves it. `runner serve` refuses on Windows by name
(`runnerPlatformUnsupported`) rather than starting an engine whose local
execution path is not supported on that platform; that refusal is behaviour and
stays. A downstream user who wants Windows support is welcome to add it on
their own clone; this project spends no effort in that direction.

What it is, in one table:

| | `steerlab` (client) | `steerlab-server` (engine) |
|---|---|---|
| authors a workspace | **yes**, the local one | no — it redirects every authoring verb (`macAuthorityVerb`, a historical machine code: the rule is client-authority, not Mac-authority) |
| loads a model / executes verbs | no | yes |
| talks to a runner | **yes** (`runner …`, Phase 2) | it *is* the runner |
| starts a local runner | **yes** (`runner serve`, Phase 3 — it launches the engine) | — |
| runs a study end to end | **yes** (`run <experiment>`, Phase 5 — one command, evidence comes home) | it executes what it is handed |
| needs torch | no — the whole authoring lifecycle is torch-free | yes |

```bash
pip install -e Server                     # the client alone — no torch
export STEERLAB_WORKSPACE=~/SteerLab/Workspaces/<study>   # or: --root <dir>
steerlab experiment create <name> --model <id>
steerlab concept import <concept> --file <stimuli.jsonl>
steerlab experiment attach <name> <concept>
steerlab experiment declare-condition <name> <arm> \
    --slots <concept>:<layer>:<alpha> --alpha-units norm
steerlab experiment verify <name>
steerlab experiment freeze <name>
steerlab bundle package <name>            # hand the bundle to an engine
```

Everything above speaks `--json` and answers in the **same envelope** the two
engines share (§7.7's vocabulary, §4 of the contracts document) — same states,
same exit codes, same `error.code` / `error.repairAction`. Verb families:
`experiment` (create, attach, detach, declare-condition, remove-condition,
set-sweep-grid, set-protocol, set-system-prompt, set-parser,
set-instrument-scope, set-jlens-readout, set-prompt-reading,
set-evaluation-sampling, pin-revision,
set-style-taxonomy, pin-sae-candidates, duplicate, rename, delete,
verify, freeze, list, inspect, import-prompts, inspect-artifact, attach-artifact,
pin-rubric, acknowledge-custom-code — show a study's intervention-policy custom code and,
with `--sha256`, record that you trust it; `pack apply`, `bundle import` and
`attach-agent` print the notice, and `run` will not send a step that executes
the study's agents until the code is acknowledged),
`pack` (preview, apply, export), `concept` (import; import-chat — a new
concept from two row-aligned chat-format files, with the same flags, refusals,
and output bytes as `steerlab-cli concept import-chat`, §3.3),
`bundle` (package, inspect, import),
`model` (capabilities — show the chat-template capability record, §4.4;
set-capability — override one detected field with a reason; this client holds
no tokenizer, so probing is `steerlab-server model capabilities --probe` or
`steerlab-cli model capabilities --probe`),
`authoring prompt <kind>` (§3.12's emitter, identical bytes to the Mac's —
its file destination is spelled `--out-file` here, because this client lifts
`--out` before the family is chosen), `runner` (below — including `runner
serve`, which starts a managed local runner), `run` (the composite, below),
plus `--version`. `steerlab <family>
--help` prints the roster; the workspace comes from `--root` or
`$STEERLAB_WORKSPACE` and there is **no default** — except for the `runner`
family, which addresses a remote engine and names its local paths explicitly,
so it runs without one (a named workspace is still honoured and still reported
in the envelope), and `authoring`, whose template registry falls back to the
shipped copy so a caller who named no study still gets the shipped prompt. That
shipped copy travels inside the wheel, so a `pip install` with no checkout
beside it renders exactly the same bytes.
`run` is not an exception: it reads a study out of a workspace and imports
evidence back into it, so it requires one.

#### Reviewed client study assembly, designs and interviews

The client authors its local workspace using the same pack format as the Mac.
See [the complete client journey](PYTHON-STUDY-ASSEMBLY-WORKFLOW.md) for result
fields, reviewed writes, refusal repairs and the distinction from run bundles.
The command table below is checked against the declared client verb specs.

<!-- BEGIN CLIENT-STUDY-ASSEMBLY -->

```text
steerlab setup start <directory> [--create]
steerlab setup inspect
steerlab setup plan [--release <value>] [--runtime <value>]
steerlab setup apply --expect <value> --yes [--release <value>] [--runtime <value>]
steerlab setup repair --expect <value> --yes [--release <value>] [--runtime <value>]
steerlab workspace init <directory> [--demo <mlx|mps|cuda>] [--no-git]
steerlab workspace inspect
steerlab workspace handoff
steerlab workspace guide [<topic>]
steerlab runner science-call <operation> --action <value> --request <value> --runner <url> [--ca-bundle <path>] [--timeout <seconds>] [--token-file <path>]
steerlab runner science-stage <server-archive-path> --runner <url> --sha256 <digest> [--ca-bundle <path>] [--timeout <seconds>] [--token-file <path>]
steerlab runner lens-push <lensID> --runner <url> [--adopt <path-on-the-site>] [--ca-bundle <path>] [--timeout <seconds>] [--token-file <path>]
steerlab runner lens-status <lensID> --runner <url> [--ca-bundle <path>] [--timeout <seconds>] [--token-file <path>]
steerlab runner science-export <job-id> --runner <url> [--ca-bundle <path>] [--timeout <seconds>] [--token-file <path>]
steerlab runner science-fetch <job-id> --runner <url> [--ca-bundle <path>] [--timeout <seconds>] [--token-file <path>]
steerlab runner cleanup-plan <job-id> --receipt-sha256 <value> --runner <url> [--ca-bundle <path>] [--timeout <seconds>] [--token-file <path>]
steerlab runner cleanup-apply <job-id> --confirm-removal --plan-sha256 <value> --receipt-sha256 <value> --runner <url> [--ca-bundle <path>] [--timeout <seconds>] [--token-file <path>]
steerlab runner science-plan <request.json> --runner <url> [--ca-bundle <path>] [--gpu-type <type>] [--timeout <seconds>] [--token-file <path>] [--walltime <value>]
steerlab runner science-submit <request.json> --plan-sha256 <value> --runner <url> [--ca-bundle <path>] [--gpu-type <type>] [--timeout <seconds>] [--token-file <path>] [--walltime <value>]
steerlab runner resubmit <job-id> --runner <url> [--ca-bundle <path>] [--timeout <seconds>] [--token-file <path>] [--walltime <value>] [--retry-refused-walltime]
steerlab runner reconcile --runner <url> [--ca-bundle <path>] [--timeout <seconds>] [--token-file <path>]
steerlab runner recovery <job-id> --runner <url> [--ca-bundle <path>] [--timeout <seconds>] [--token-file <path>]
steerlab runner recover <job-id> --confirm-owner-exited --reason <value> --review-token <value> --runner <url> [--ca-bundle <path>] [--timeout <seconds>] [--token-file <path>]
steerlab science evidence-analyze <path>
steerlab science policy-list
steerlab science policy-inspect <path>
steerlab science policy-review <settings.json>
steerlab science policy-publish <settings.json> --plan-sha256 <value>
steerlab science policy-attach-review <settings.json>
steerlab science policy-attach <settings.json> --plan-sha256 <value>
steerlab science measurements-review <experiment> --settings <value>
steerlab science measurements-save <experiment> --plan-sha256 <value> --settings <value>
steerlab science probe-list
steerlab science probe-inspect <path>
steerlab science corpus-preview <spec.json>
steerlab science corpus-publish <preview-id> --destination <value> --plan-sha256 <value>
steerlab science artifact-plan <description.json>
steerlab science artifact-import <description.json> --plan-sha256 <value>
steerlab science sae-check <roster-path>
steerlab science sae-show <qualification-path>
steerlab science sae-pin-plan <roster-path> --experiment <value>
steerlab science sae-pin <roster-path> --experiment <value> --plan-sha256 <value>
steerlab science interview <operation>
steerlab science draft <operation> --answers <value>
steerlab science publish <operation> --answers <value> --destination <value> --plan-sha256 <value>
steerlab science input-plan <request.json> [--lens-reference]
steerlab science package <request.json> --archive <value> --plan-sha256 <value> [--custom-code-sha256 <value>] [--lens-reference]
steerlab science lens-copy <lensID> --from <workspace-dir> [--plan-sha256 <digest>]
steerlab science import <archive.tar.gz> --sha256 <digest>
steerlab science custody
steerlab science verify-custody <receipt-sha256>
steerlab science report <run-folder-or-report.json> [--out <file>]
steerlab science list [--brief]
steerlab science guide <method>
steerlab science operation <operation>
steerlab pack preview <file>
steerlab pack apply <file> --review-sha256 <digest>
steerlab pack export <study>
steerlab experiment inspect <name>
steerlab experiment import-prompts <name> --file <path> --manifest-sha256 <digest>
steerlab experiment inspect-artifact <path>
steerlab experiment attach-artifact <name> <concept> --artifact <runs/<run>/<name>> --artifact-sha256 <digest> --manifest-sha256 <digest> --sidecar-sha256 <digest> [--eval-run <run-dir>] [--source-concept <concept>]
steerlab experiment pin-rubric <name> <rubric> --manifest-sha256 <digest> [--judge-pin <value>] [--judges <value>]
steerlab design expand <name> --casting <value> --file-sha256 <value> --mode <value>
steerlab authoring study <intent>
steerlab design list
steerlab design inspect <name>
steerlab design describe <name> --description <text> --file-sha256 <value>
steerlab design save <study> --manifest-sha256 <digest> [--description <text>] [--name <value>]
steerlab design update <name> --file-sha256 <value> --manifest-sha256 <digest> --study <value>
steerlab design instantiate <name> --casting <value> --file-sha256 <value> [--study-name <value>]
steerlab design batch <name> --file-sha256 <value> --rows <value>
steerlab agent inspect <path>
steerlab agent list
steerlab experiment attach-agent <study> --artifact <runs/<run>/<name>> --artifact-sha256 <digest> --manifest-sha256 <digest> [--replace <value>]
steerlab experiment set-pipeline <study> --file <path> --manifest-sha256 <digest>
steerlab panel list
steerlab panel inspect <path>
steerlab panel check <file>
steerlab panel import <file> --file-sha256 <value>
steerlab panel compile <path> --casting <value> --experiment <value> --file-sha256 <value> --manifest-sha256 <digest>
steerlab agent create <name> --model <id> --revision <commit> [--adapter <value>] [--adapter-sha256 <value>] [--band-width <k>] [--centering <value>] [--layer <value>] [--mode <value>] [--prompt-mode <value>] [--reason <value>] [--reasoning-effort <value>] [--review-sha256 <digest>] [--strength <value>] [--system-prompt-file <value>] [--vector <value>] [--vector-sha256 <value>]
steerlab experiment rename <name> <new-name> [--manifest-sha256 <digest>] [--yes]
steerlab experiment delete <name> [--manifest-sha256 <digest>] [--yes]
steerlab design rename <name> <new-name> [--file-sha256 <value>] [--yes]
steerlab design delete <name> [--file-sha256 <value>] [--yes]
steerlab agent delete <path> [--artifact-sha256 <digest>] [--yes]
steerlab model plan <modelID> --runner <url> [--ca-bundle <path>] [--revision <commit>] [--timeout <seconds>] [--token-file <path>]
steerlab model install <modelID> --plan-sha256 <value> --runner <url> [--ca-bundle <path>] [--revision <commit>] [--timeout <seconds>] [--token-file <path>]
steerlab model status <job-id> --runner <url> [--ca-bundle <path>] [--timeout <seconds>] [--token-file <path>]
steerlab model cancel <job-id> --runner <url> [--ca-bundle <path>] [--timeout <seconds>] [--token-file <path>]
steerlab results export <study> [--out <dir>] [--run <run-dir>]
steerlab results report <study> [--out <file>] [--run <run-dir>]
steerlab results check-choices <study> [--run <run-dir>]
```

All commands accept `--json`; `--out` writes the envelope, except on `results export`, where it names the folder the export is written into, and on `results report` and `science report`, where it names the page. Workspace init takes its destination positionally; other commands accept `--root <directory>`.

<!-- END CLIENT-STUDY-ASSEMBLY -->

`authoring study` emits the same research interview as the app and Mac CLI and
writes nothing. Design castings name reviewed agent paths/hashes or explicit
baseline seats; `design batch` reports each row and preserves successful drafts
when another row refuses. File digests are external reviews. Both clients expose
`portableContentHash` and `portableHashAlgorithm`; the Mac's additional
`contentHash` retains its historical encoding. See
[the full design/interview workflow](PYTHON-DESIGN-INTERVIEW-WORKFLOW.md).


#### The `runner` family (Phase 2)

Handing a frozen study to an engine and bringing the evidence home. Every verb
that *addresses* a runner takes `--runner <url>`; none of them authors
anything. (`runner serve`, added in Phase 3 and documented after this table,
is the one that *becomes* a runner instead — it takes no `--runner`.)

```bash
export STEERLAB_RUNNER_TOKEN=…                # or: --token-file <path>
steerlab runner capabilities --runner http://127.0.0.1:8080
steerlab runner upload runs/…/study.run-bundle.tar.gz --runner <url>
steerlab runner submit --runner <url> \
    --bundle-path <the path upload printed> \
    --bundle-sha  <the digest upload printed> \
    --verb run [--executor local|slurm] [--target-root <dir>] [--dry-run] \
    [--source runs/<run>]                     # with --verb analyze or evaluate
steerlab runner jobs [<job-id>] [--cancel] --runner <url>
steerlab runner status <job-id> --runner <url>
steerlab runner logs <job-id> [--follow | --tail <n>] --runner <url>
steerlab runner evidence <job-id> --out <file.tar.gz> --runner <url>
steerlab bundle import <file.tar.gz> --sha256 <digest>   # the separate step
steerlab runner lens-push <lensID> --runner <url>        # a lens, sent once
steerlab runner lens-status <lensID> --runner <url>
```

| verb | route(s) it speaks | notes |
|---|---|---|
| `runner capabilities` | `GET /api/info` (+ `GET /api/capabilities` as fallback) | the runner's `engineVersion`, its artifact root, its devices and capability snapshot. Warns when the runner's root looks like a source checkout |
| `runner upload <bundle>` | `POST /api/bundles/upload` | streams the archive; **refuses** if the runner reports a different sha256 than the client computed. Prints the staged path and the digest — the two things `submit` wants. The runner's capabilities are read first. Only when they report no lens library is the archive opened, and a request archive that refers to a lens (`science package --lens-reference`, for a request that names one) is then not sent: `lensLibraryUnavailable`/65, before a byte goes. A request that names no lens goes to any engine, whichever way it was packaged. The wait for the runner's answer, while it inspects the archive, is an hour unless `--timeout` says otherwise. An upload the runner refuses as too large (413) says that a lens can be sent once with `lens-push` and referred to |
| `runner lens-push <lensID>` | `GET /api/capabilities`, `GET /api/lens-library/{sha}`, `POST …/begin`, `PUT …/parts/{n}`, `POST …/complete`, `POST /api/lens-library/register` | sends a workspace lens's converted file to the runner's lens library once, filed under its SHA-256. The file is verified against the hash its import recorded, then sent in parts that follow its layers, each with its own hash and none larger than the runner's `lensLibrary.partMaxBytes`. Only the parts the runner lacks are sent, so the verb can be run again after an interruption; when the runner already holds the bytes nothing is uploaded and the record is still registered. `--adopt <path-on-the-site>` asks the runner to check and keep a copy already on it (`POST /api/lens-library/adopt`), for a site that forbids HTTP transfer. A runner with no lens library is `lensLibraryUnavailable`/65. A refusal from the runner's lens-library routes is reported as the runner gave it: its `code`, its sentence, and its repair. Any of the calls above that gets no answer (a lost connection, or a failure on the runner), the capability read among them, is `lensUploadInterrupted`/70, and its repair is to run the command again, which sends only what the runner still lacks. Each part is hashed as it is read, a block at a time; a file that changed since it was checked stops the upload (`lensRefused`/65). A number in the record that is not finite is sent as null, and `recordNonFiniteNumbers` counts them |
| `runner lens-status <lensID>` | `GET /api/capabilities`, `GET /api/lens-library/{sha}`, `GET /api/jlens/lenses/{lensID}` | reads only: whether the runner's library holds the lens's bytes (`held`), the parts of an upload in progress (`receivedParts`), and whether the runner has the lens's record (`siteRecord`: `registered`, `absent`, `different`, or `unknown` on a runner from before this release, which refuses that read). When the library has an entry under the lens's hash that a newer SteerLab wrote, which this engine cannot use, the result carries `newerEntry: true` and the message says so in place of "does not hold". A read that gets no answer (a lost connection, or a failure on the runner) is `lensStatusUnanswered`/70, and its repair is to run the command again |
| `runner submit` | `POST /api/bundles/inspect`, then `POST /api/studies/submit-bundle` | `--bundle-sha` is checked against the runner's own inspect of `--bundle-path` **before** anything is submitted. Without `--executor`, `analyze` and `verify` are sent as `local` and every other verb sends none, so the runner's own executor applies. Reports the job id, the runner's identity, and the digest |
| `runner jobs [<id>]` | `GET /api/jobs`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/cancel` | `--cancel` needs an id — this client will not cancel a runner's whole queue |
| `runner status <id>` | `GET /api/jobs/{id}/status` | one read that returns: the scheduler's view in fixed fields, records written so far, and how the job ended, as `result.response` — the same document as the Mac's `remote status` (§3.8). Checks `cluster.jobStatus` first: an older runner is `jobStatusUnsupported`/65, an id that is not a job id `usage`/64 |
| `runner logs <id>` | `GET /api/jobs/{id}` (`logTail`), `GET /api/jobs/{id}/stream` with `--follow`, `GET /api/jobs/{id}/log-tail` with `--tail <n>` | the default is a **tail** and says so; `--follow` streams until the job is terminal; `--tail <n>` (1–1000) returns the last n controller lines and the tails of the job's own scheduler output files. `--tail` and `--follow` together are `usage`/64 |
| `runner evidence <id> --out <file>` | `GET /api/bundles/download` | downloads to a **unique** temp file beside `--out` (`--temp` overrides), verifies the outer sha256 the job record reported, then commits with a **no-overwrite** primitive — a destination that appears mid-download is a `destinationExists` refusal, never a replacement. An explicit `--temp` path is created **exclusively**: a file already there is a `tempPathExists` refusal, not a truncation. **Does not import** — it prints the exact `steerlab bundle import … --sha256 …` |

The commit is `link` + `unlink`, which cannot overwrite and has no window in
which a partial file wears the destination's name. One stated residual: on a
filesystem without hardlinks (FAT/exFAT, some network mounts) the client falls
back to an `O_EXCL` reservation and copies into it, so the destination is
visible — empty, then partial — while the copy runs. It still cannot overwrite
anything, and a failed copy removes it again; a reader who must be certain has
the outer digest.

The staging file is reached by **descriptor**, never by name, from the moment
it is reserved: the reservation's handle is what the download writes through
and what the digest is read back through, so the staging path cannot be
swapped for a symlink and made to truncate its target. The one step that must
still take a name is the `link` itself, and it is checked rather than trusted —
the published file's inode is compared with the descriptor's, and a mismatch is
a `stagingPathHijacked` refusal with the fresh link removed again. A second
writer that gets into the staging file after the last chunk is a
`stagedBytesChanged` refusal. Neither creates the destination.

Connection flags, identical on all six: `--runner <url>`, `--token-file
<path>`, `--timeout <seconds>`, `--ca-bundle <path>`. A `--runner` URL must
be plain `http`/`https` with a host and nothing else: embedded credentials
(`user:pass@`), query strings, fragments, and a port that is not a number in
1–65535 are all refused (`runnerURLRefused`) — URL userinfo would otherwise
flow into provenance and diagnostics, where bearer-token scrubbing cannot see
it. **These refusals name the category, never the value.** A token typed into
`?token=…` or `#token=…` is not echoed back into the envelope, the log line, or
your shell history; if one was, treat it as exposed and rotate it.

#### `runner serve` — this machine as a managed local runner (Phase 3)

```bash
# From a checkout (the package is not yet published to PyPI):
pip install -e "Server[runner]"           # client + engine, one distribution
steerlab runner serve                     # loopback, token mode, foreground
```

`runner serve` is the one verb in the family that does **not** address a
runner: it becomes one. It starts the engine's own service — `python -m
steerlab_server.cli serve`, unchanged, as a subprocess on the same interpreter
— on `127.0.0.1`, in **token mode always**, under a **runner-owned root**, and
prints the URL, the token file's path, and the exact invocation that uses it:

```
runner: http://127.0.0.1:59640
  runner root: ~/Library/Application Support/SteerLab/local-runner  (RUNNER-OWNED — not a workspace)
  token file:  …/local-runner/runner.token  (minted; the VALUE is never printed)
  reach it with:
    steerlab runner capabilities --runner http://127.0.0.1:59640 --token-file …/runner.token
```

| | |
|---|---|
| flags | `--runner-root <dir>`, `--port <n>`, `--timeout <seconds>` — and deliberately no `--runner`, no token flag of any spelling, no `--host` |
| bind | `127.0.0.1` only. Serving to a network is `steerlab-server serve`'s decision, where the posture refusals that gate a non-loopback bind live (§2.3) |
| port | `--port <n>`, else a free ephemeral one, picked and printed. `--port` is **bind-tested before the engine starts**: a collision is a typed refusal naming the port, never a child that dies a moment after the parent claimed success |
| auth | token mode, always. A 0600 token file is minted under the runner root (reused across restarts, announced if its mode is loose). The **value** is never printed or put in any document |
| lifetime | foreground; v1 has no daemon management. ctrl-c (or SIGTERM) stops the engine too, with a one-line summary |
| executor | `local`. An inherited `STEERLAB_EXECUTOR=slurm` cannot make a laptop sbatch |

**The runner root, per platform** (override with `--runner-root <dir>`) — and
the platforms are the two that can serve:

| platform | default |
|---|---|
| macOS | `~/Library/Application Support/SteerLab/local-runner` |
| Linux / BSD | `$XDG_DATA_HOME/steerlab/local-runner` (default `~/.local/share/steerlab/local-runner`) |
| Windows | — `runner serve` is refused there; Windows is out of scope (see the platform table above) |

It holds `runner.token`, the artifact tree (`prompts/`, `experiments/`,
`runs/`) and `.steerlab/` (the job database). All of it is a **cache**: delete
the whole directory and nothing a workspace holds goes with it.

**Why it is never your workspace.** Local and remote execution use the
identical bundle round trip — upload → submit → evidence → import — and there
is no privileged localhost path into the client workspace. So
`runner serve --runner-root <a workspace>` is a **typed refusal**
(`runnerRootIsWorkspace`), and so is nesting either way. A runner rooted in the
workspace could read and write it directly, which no remote runner can do, and
a study that "worked" against one would prove nothing about a study that has to
travel. (The Mac app's local **workbench** — interactive serving of a live
workspace — is a different service role and is unaffected.) The full ruling and
the tests that pin it: `docs/PORTABILITY-CONTRACTS.md` §9.

**`--json` is envelope-then-stream.** Because the verb finishes only when it is
stopped, `--json` emits **one** startup envelope on stdout the moment the
engine answers `/api/info` — `state: ready`, with `url`, `port`, `runnerRoot`,
`tokenFile`, `tokenFilePresent`, `authMode`, `enginePID` — and everything after
that is diagnostics on **stderr**, the engine's own log lines included. Every
other verb's document is a completion envelope; this one's is a startup
envelope, and the difference is why an agent can start a runner and use it in
the same script.

A light install (`pip install steerlab-server`, no extras) refuses this verb by
name — `runnerExtraMissing`, with `pip install 'steerlab-server[runner]'` as
the repair — **before** anything starts. Authoring, packaging and talking to a
*remote* runner keep working without the extra; only serving one yourself needs
it.

Five traps worth knowing before you rely on it:

- `declare-condition --alpha-units norm|raw` is **required** of every arm
  with slots — the same refusal, word for word, that the Mac gives (§3.3, G6).
  A `--baseline` without it stamps `norm` on both clients.
- `experiment verify`, `experiment freeze` and `bundle package` used to import
  torch (gap **G7**), so a torch-free install could author and declare but not
  freeze. **Closed:** the SAE latent *declared* surface moved to the torch-free
  `steering.sae_latent_schema`, and a bare `pip install -e Server` now runs the
  whole authoring lifecycle. `[runner]` is for *executing*.
- **There is no `--token` flag, on any runner verb, deliberately.** argv is
  readable by every process on a shared login node. The token comes from
  `$STEERLAB_RUNNER_TOKEN` or `--token-file <path>` (a path, not a secret), and
  it is never written into the workspace or into any envelope — documents carry
  only the presence boolean `tokenPresent`. Note the variable is the
  **client's**, not the engine's `STEERLAB_AUTH_TOKEN`.
- **`runner submit` is not idempotent — never retry it blindly.** It creates a
  job and, on Slurm, spends an allocation. A timeout there means "run `runner
  jobs`", not "submit again". Upload and evidence-download *are* safe to retry.
  Nothing in this family retries anything on its own.
- **`--out` on `runner evidence` (and on `bundle package`) is the verb's
  argument, not the envelope's destination.** Every other verb uses `--out
  <file>` to write the JSON document; on these two the declaration wins, so
  `--out` names the archive. Get the document from stdout under `--json`.

#### `run` — the composite (Phase 5)

The six acts above, as one command. `--wait` is the **default**, because
waiting is the point:

```bash
steerlab run <experiment> --runner <url>                 # the whole round trip
steerlab run <experiment> --runner <url> --verb sweep --executor slurm
steerlab run <experiment> --runner <url> --no-wait       # submit and detach
```

A frozen study in your workspace becomes verified evidence in your workspace.
It **composes** the verbs above and reimplements none of them, so every refusal
you can meet is one of theirs, and `run --help` is the only place the flag list
is authoritative.

| # | stage | what it does | typical refusal |
|---|---|---|---|
| 1 | `load` | loads the study, checks it is **frozen** (a draft is accepted for `--verb validate` and `--verb extract`, the steps before freeze), re-verifies every pin, and for the measured run checks that task prompts are pinned | `experimentNotFrozen` (65) · `pinDrift` (65, with `error.gate`) · `missingPrerequisite` (65) |
| 2 | `package` | packages the run bundle locally, records its sha256 | `bundleRefused` (65) |
| 3 | `capabilities` | asks the runner whether it can execute **this verb on this executor** — *before* anything is uploaded | `runnerCannotExecute` (65), with `result.runnerOffers` |
| 4 | `upload` | streams the archive; the digest must agree across the socket | `uploadDigestMismatch` (65) |
| 5 | `submit` | submits with `--verb` / `--executor` and the submit endpoint's pass-throughs, and a submission key | `submitOutcomeUnknown` (`pending`, 12) |
| 6 | `wait` | polls `GET /api/jobs/{id}` to a terminal status | `waitDeadlineExceeded` (70) · `remoteJobFailed` (70) · `mergeNeedsAcceptance` (`needsApproval`, 11) |
| 7 | `evidence` | downloads the job's bundle and verifies its outer digest | `evidenceNotPackaged` (65) · `evidenceNotReady` (65, or `pending`, 12, while the runner is trying again) · `evidenceReferenceConflict` (65) · `evidenceDigestMismatch` (65) |
| 8 | `import` | verify-and-extract into your workspace with the out-of-band pin | `bundleRefused` (65) |
| 9 | `provenance` | stamps `runs/<runID>/remote-execution.json` | — |

`result.stages` carries **all nine rows, always**, each with a `state` (`ok`,
`skipped`, `refused`, `failed`, `notReached`) and the facts that stage
produced. A failure names `result.failedStage`. In human mode each transition
prints one `run[<stage>]: …` line on **stderr**.

**What became of the job is said in every answer.** `result.submission.state`
is one of five. `submitted`: this command created the job in
`result.submission.jobId`. `alreadySubmitted`: the runner answered with the
job an earlier, identical command created, and created none. `notSubmitted`:
no request to create a job was sent, so a repeat creates the first.
`refused`: the request was sent and the runner answered it with a refusal or
an error that names no job (the answer is the envelope's `error`). `unknown`:
the request was sent and its answer was lost, the runner answered a success
that names no job, or the command was interrupted while the request was
unanswered, so look before repeating. `result.wrote` names the
stages that finished and left something behind: `package` (a bundle in the
workspace), `upload` (a copy on the runner), `submit` (a job this command
created), `evidence`, `import`, and `provenance`. `changed` is true when
`result.wrote` is not empty or the submission is `unknown`, on a refusal as
on a result. Decide whether a repeat is safe from `result.submission`, never
from `changed` alone. An interrupt during any other stage before the wait
ends the command with no document, as before.

| flag | meaning |
|---|---|
| `--runner <url>` | required. Where to execute |
| `--token-file <path>`, `--ca-bundle <path>` | as everywhere else; still **no `--token`** |
| `--verb <run\|sweep\|validate\|…>` | default `run`. The submit route's vocabulary |
| `--executor <local\|slurm>` | default: `local` for `analyze` and `verify`, which load no model; for every other verb, whatever the runner is configured for (`client_cli.default_executor`, the same rule as the Mac's `remote submit-bundle`) |
| `--dry-run` | prepare, schedule nothing. Accepted against any runner |
| `--target-root`, `--dtype`, `--device`, `--parallel` | pass-throughs, exactly as `runner submit` exposes them |
| `--no-evidence` | do not package or fetch evidence (stages 7–9 `skipped`) |
| `--no-wait` | detach right after submit |
| `--timeout <seconds>` | **the WAIT deadline**, default 24 h — see the trap below |
| `--request-timeout <seconds>` | the per-HTTP-request budget (what `--timeout` means on the `runner` verbs). Absent, an ordinary request gets a minute and the submit an hour, because the runner answers it only after measuring every task prompt |
| `--evidence-out <file.tar.gz>` | keep the downloaded archive at this path. Without it the archive is a courier: temp directory, imported, removed |
| `--max-bytes <n>` | the download size cap |

**Detaching, and re-attaching by hand.** `--no-wait` — and ctrl-c during the
wait, and `--timeout` expiry — all **detach**. None of them cancels the remote
job, ever; this client does not kill work it did not do. `--no-wait` and ctrl-c
answer `pending` (exit **12**, a success document with no `error` — the same
state the engine's `study submit` answers for asynchronous work in flight);
`--timeout` expiry answers `waitDeadlineExceeded` (70) and says the job is
still running. All three put the three commands that finish the job by hand in
`result.followUps`, runnable as printed:

```bash
steerlab runner jobs <id> --runner <url>
steerlab runner evidence <id> --out <file.tar.gz> --runner <url>
steerlab bundle import <file.tar.gz> --sha256 <digest>
```

**Evidence comes home from a failure too.** A job that fails after producing
partial output still gets its bundle fetched, verified, imported and stamped —
and the envelope is `remoteJobFailed` (70) carrying the runner's own error
sentence, because a partial is evidence about a *failure*, never a result.

**A held merge is a question, not a failure.** With `--parallel`, a split run
whose parts did not all run under one environment finishes every part, keeps
them, and holds the merge for your acceptance (§5.3). `run` then ends
`mergeNeedsAcceptance` (`needsApproval`, exit `11`), not `remoteJobFailed`:
nothing broke, and submitting the study again is not the repair. The answer
says what differs and which conditions each part ran, and carries
`result.mergeHeld`, `result.review`, `result.job`, and `result.runner`. Its
`repairAction` is the accept command for the review it showed
(`steerlab runner merge <id> --accept-mixed-environment --review <review>
--runner <url>`), and its `nextAction` is the read-only preview
(`steerlab runner merge <id> --runner <url>`), with
`nextAction.missingPermissionFlags` naming `--accept-mixed-environment`.
`run` never adds that flag and never submits again: an agent should put the
question to the person it is working for. Stages 7–9 are `skipped` with the
reason `merge held`; once the merge is accepted and the job has succeeded,
`result.followUps` brings the evidence home.

**A printed command reaches the runner the way yours did.** The commands
these answers print (the preview, the acceptance, the watch, and the
follow-ups above) carry the `--token-file`, the `--ca-bundle`, and the request
timeout you gave, quoted for a shell, so a copied command runs where nothing
is exported. They name where the token is and never what it is; a token from
`$STEERLAB_RUNNER_TOKEN` is in no command. `run`'s own `--timeout` is how long
it watches a job and is not carried; its `--request-timeout` is printed as the
runner verbs' `--timeout`.

**Provenance is additive.** `runs/<runID>/remote-execution.json` records the
runner's URL and `engineVersion`, the bundle sha256, the job id, the submitted
verb and executor, the timestamps and the outcome. Nothing under `experiments/`
is written — not the manifest, not `pinned/`, not any hash. The bearer token
appears nowhere in it; only `runner.tokenPresent`. Schema and rationale:
`PORTABILITY-CONTRACTS.md` §10.7.

Four traps specific to this verb:

- **`--timeout` means the WAIT deadline here, and the per-request budget on the
  `runner` verbs.** The divergence is deliberate — a caller of a composite is
  thinking about how long the whole thing may take — and the other meaning
  keeps its own spelling, `--request-timeout`, so neither has to be guessed.
- **`submit` is never retried, and only `submit`.** Upload and evidence
  download each get one automatic retry on a transport error (both are
  idempotent). A submit that was sent and never answered leaves
  `submitOutcomeUnknown` — `pending`, exit 12, not a failure (public issue
  #11): the runner may still be preparing the job. The repair says to run
  `runner jobs`, names this command with every flag it was given
  (`result.sameCommand`), and says whether a repeat is recognised on this
  runner (`result.repeatIsSafe`, from `cluster.submissionKey`). Every submit
  carries a submission key derived from what the study contains (its files'
  digests, never its packaging time) and from every flag, so the same command
  with the same flags carries the same key however often it repackages, and a
  runner that recognises it answers that repeat with the job the first
  request created. A changed flag is a new submission. Only a submit known
  to have been sent is unknown: one that was never sent (the connection was
  refused, or timed out before it was made) is the ordinary
  `runnerUnreachable` (70), and a success answer the client cannot read is
  unknown. The Mac client reads the same three cases the same way, from the
  request's own network timings.
- **`--verb verify` legitimately brings nothing home.** `verify` writes no run
  directory, so it packages no evidence, and the machine ends at a typed
  `evidenceNotPackaged` (65) rather than pretending. Same for `--dry-run`,
  which reports stages 7–9 as `skipped`.
- **A finished job whose evidence is not ready is said to be that.** A
  runner's record can say whether a verified archive of the run is ready
  (`result.evidenceReadiness`). When it says the evidence is not ready,
  `run` and `runner evidence` fetch nothing, whatever archive the record
  names, and answer `evidenceNotReady`, with the record's own reason and
  repair and with `result.evidenceReadiness` (its `state`, `reason`,
  `affectedFiles`, `repair`, and the archives it lists as `withheld`). The
  state `retrying` is `pending` (12): the runner's last attempt to write the
  archive did not finish and it tries again on its own, so fetch the
  archive later with `runner evidence`. It can stay `pending`; the record's
  `retry` block says when the next attempt is due. Every other state is a
  refusal (65) that a person repairs on the runner's machine. In both cases
  the run is on the runner, `run`'s `result.submission` still names the
  job, and nothing calls for a new submission. A failed job whose evidence
  is not ready stays `remoteJobFailed` (70) and carries the same
  `result.evidenceReadiness`. A record from an engine that does not write
  `evidenceReadiness` is read as before.
- **What a record says about evidence it offers comes home with it.** A
  record can offer its archive and still say something about it: the
  server's run directory and that archive no longer match (`discrepancy`),
  the archive is a later one that lacks, or holds with other bytes, files
  an earlier verified archive held (`departsFromVerified`), a person
  accepted the run as it stands (`acceptedAsItStands`), an archive put at
  the recorded path in place of one the record named was taken without
  being compared with it (`replacementNotCompared`), or held every file the
  record listed and files the list did not name (`gainedSinceRecorded`),
  or an archive the record named before is no longer on the server
  (`unavailableEvidenceBundles`). The two notes of a replacement are the
  run's history: each names the archive it is about, and both can be on
  one record. None of it stops the
  import, and the exit stays `0`. `run` and `runner evidence` say it in
  `result.evidenceAdvisory`: its `kinds`, in that order, the `files` the
  record names (relative to the run directory, sorted), one sentence for
  each kind in `messages`, and the facts for each kind under its own name.
  Every list is capped at 200, with its true count beside it (`filesCount`,
  and each note's own count), and every name and sentence taken from the
  record is made safe to print on one line (a control, line-breaking, or
  direction-changing character, or a lone surrogate, is shown as `?`). Where the record's note cannot
  be read at all, there is no advisory, one stderr line says so, and the
  import goes ahead. In human mode each sentence is a
  `run[import]: about this evidence: …` line (`run[evidence]: …` for
  `runner evidence`) on stderr. `run` also writes `evidenceAdvisory` into
  `runs/<runID>/remote-execution.json`, so it is still there when the
  workspace is opened again. Where the record says nothing, the key is
  absent. The Mac app shows the same sentences with an import, keeps them
  in the automatic import's ledger, and shows them again under the job's row
  in Server Jobs when the workspace is opened again
  (`docs/EVIDENCE-CUSTODY.md`, "What an import says about the evidence").
- **An archive is its path and its digest together.** A record can name its
  archive in more than one place. Where it says the evidence is ready, the
  archive fetched is the one that account names, held to the account's own
  digest, whatever a reference left elsewhere on the record says. Where a
  record names one path under two digests and nothing on it says which,
  `run` and `runner evidence` fetch nothing and answer
  `evidenceReferenceConflict` (65), with the path and the digests in
  `result.evidenceConflict`. The repair is on the runner's machine:
  `steerlab-server bundle evidence <run-dir>` checks the archive against
  the run and brings the record into line with what is on disk. The run is
  on the runner, and nothing calls for a new submission.

**Do not carry a `~/.local/bin/steerlab` symlink or shim to the Swift CLI on a
machine that has this client.** `AGENTS.md` step 1 now tells the installing
agent to give the Swift CLI its own name, `steerlab-cli`, and to leave this
spelling to the console script; keeping both means `steerlab` means two
different things on two machines, which is exactly the failure §1.4 exists to
prevent.

### 1.3 Traps at a glance

Read §7 before a cluster session. The short list:

1. `steerlab-server study submit <exp>` requires an explicit `--verb`.
2. `steerlab-cli remote submit-bundle` also requires `--verb`, before resolving
   a site or credentials. HTTP study submission requires the `verb` body field.
3. ~~`steerlab-cli remote` defaults to `--url http://127.0.0.1:8000`, but both
   `serve` verbs default to port **8080**.~~ **Fixed 2026-08-18:** `remote`
   now defaults to `http://127.0.0.1:8080`, the port every server surface
   serves. The default client and the default server meet.
4. `--shard k/K` on `bundle execute` is the RAW knob and **nothing merges its
   partials**. The merging fan-out has three entry points — `study submit
   --parallel N` (2026-08-07), `steerlab-cli remote submit-bundle --parallel
   N` (2026-08-28, §3.8), and `parallelJobs` on
   `POST /api/studies/submit-bundle` — and in all three the merge is
   performed by a **running** `steerlab-server serve`, not by the submitting
   process. See §5.3.
5. `--parallel N` on `study submit` **refuses** on a verb or executor that
   cannot shard; the bundle paths (`remote submit-bundle --parallel`, the
   API's `parallelJobs`) **degrade with a note** in the same situation. Same
   rules, different answer, on purpose (§5.1). The Swift client says which it
   did: the envelope echoes `parallelJobsRequested` /
   `parallelJobsEncoded` / `parallelJobsSuppressedBecause` (§3.8).
5a. **A fan-out that meets the cluster's job limit holds its remaining
   parts** (issue #12). The parts already accepted keep running; the rest are
   held by SteerLab (`pending` shard records carrying `result.held`), and the
   running controller submits them, in order, as slots free. The submit
   succeeds and says so: `shardsHeld` in the response, and a `note:` on
   stderr. A part refused for any other reason cancels the parts already
   submitted, fails the parent, and fails the submit: the routes answer it
   as an error, `study submit` exits 1, and both clients exit nonzero. An
   engine older than this answered that case as a success, so against one,
   verify the shard jobs in the queue rather than trusting the exit code.
   Stagger submissions at a site that caps queued jobs per user (§3.8, §5.3).
6. GPU type is chosen by **`--gres`** (`--gres A100` → `gpu:A100:1`), not by
   any `--gpu`/`--gpu-type` flag; unset, it falls back to the site profile's
   `STEERLAB_SLURM_GRES`. There is no other lever (§5.1).
7. `experiment pipeline` and `experiment judge-worker` are implemented on the
   Python CLI but absent from its printed verb list.
8. Most malformed env vars degrade silently to their default. `steerlab-server
   profile show` is the only way to see what actually took effect. The one
   exception is `STEERLAB_AUTH_MODE` at `serve` time: a value that is not
   `none`/`token`/`external` is announced and the secure default applies
   (§2.3) — a typo there must not buy an open server.
9. `steerlab-cli cluster ensure` with no `--allow-…` flag returns
   **`needsApproval` (exit 11)** and names the flag it wants. That is the
   design, not a failure — every remote side effect is authorized separately
   (§3.9.4).
10. `steerlab-server finetune train <config>` trains **in this process**, with
    no preflight, no checkpoint flag, and no auto-resubmit. The evidence-grade
    path is `finetune submit <request>` / `POST /api/finetune/submit` →
    `finetune execute <job-dir>` on a Slurm node (§5.5); so is
    `/api/finetune/train`'s daemon route, which refuses `evidenceGrade: true`
    outright. `submit` takes the **camelCase wire request**; `plan`/`train`
    take the **snake_case resolved config**. Handing one to the other is
    refused by name.
11. `cluster` and `remote` disagree about `--json` on purpose: `cluster` emits
    exactly one versioned envelope and exits with a state-derived code (0/10/
    11/12/13/64/70); `remote` prints raw server JSON and exits 0/1. Do not
    parse one like the other.

---

## 2. Environment variables

Both engines resolve their artifact root from the environment before any verb
runs. Getting this wrong silently points `prompts/`, `experiments/` and `runs/`
at the wrong tree, which is why the server prints its resolved root at startup.

**The two engines use different root variables**: Python reads
`STEERLAB_ROOT`, Swift reads `STEERLAB_WORKSPACE`. Set both to the same
directory when you want the engines to share one tree.

### 2.1 Roots

| Variable | Engine | Default | Effect |
|---|---|---|---|
| `STEERLAB_ROOT` | Python | **current working directory** | Artifact root. `--root <dir>` on any verb exports it before anything imports the app. Mutable at runtime via `POST /api/workspace/switch`, subject to the workspace-switch policy. |
| `STEERLAB_WORKSPACE` | Swift | see precedence below | Data workspace root. Read **once** per process. |
| `STEERLAB_METADATA_ROOT` | Python | `<root>/.steerlab` | Holds `jobs.sqlite` and the GPU-session discovery record. `profile validate` **fails** if it is not writable. (The Swift provisioner's remote default is `~/.steerlab` — the two differ.) |
| `STEERLAB_RUN_ROOT` | Python | `<root>/runs` | Where run directories land. Unset on a `cluster` profile is a `profile validate` **fail**. |
| `STEERLAB_ASSET_ROOT` | Python | none | Inherited into Slurm children. Unset on `cluster` is a `warn`. |
| `STEERLAB_ARCHIVE_ROOT` | Python | none | Archive location. |
| `STEERLAB_NODE_CACHE_ROOT` | Python | none | Becomes a Slurm child's default `HF_HOME`. |
| `STEERLAB_LENS_LIBRARY_ROOT` | Python | `<metadata root>/lens-library` on a runner-role engine that runs its work on its own machine (`steerlab runner serve`); none on a workbench-role engine, on a Slurm deployment, or inside a scheduler job | The site's lens library: where the engine keeps converted lens files, once each, under their SHA-256, outside any workspace (`lens-push`, `--lens-reference`). A site profile sets it from `constraints.storageRoots.lensLibrary`. Name permanent storage with room for several gigabytes per lens, never scratch that is purged. Set and empty means none. `steerlab runner serve` sets its engine's other roots itself and honours this one as its shell declares it: a folder, or empty for no library. `profile validate` says whether a declared folder can be written, and `lensLibrary.available` in the capabilities is true only when it can. |
| `STEERLAB_JOBS_DB` | Python | `<metadata root>/jobs.sqlite` | Job store path. |
| `STEERLAB_WORKSPACE_PARENT` | Python | none | When set, `/api/workspace/switch` may only select roots beneath it. |

Swift precedence (`WorkspaceRoot`, `Sources/ExperimentKit/WorkspaceStore.swift`):
the command line's `--workspace <dir>` → `STEERLAB_WORKSPACE` → the app's
override → UserDefaults `SteerLabWorkspaceRoot` (only if the directory still
exists) → the compiled-in seed root (the code checkout; dev/test fallback).
`--workspace` outranks the variable from 0.9.17 (earlier builds let the
variable win, so a variable left over from another workspace silently beat the
flag). The app's own switching still ranks below the variable, so the app's
workspace switcher reports "pinned by STEERLAB_WORKSPACE — switch by
relaunching without it" rather than pretending a switch would stick.

Python precedence: `--root <dir>` → `STEERLAB_ROOT` → cwd. `--root` is popped
globally before dispatch and the directory must exist (`--root '<path>' is not
a directory`, exit 64). `serve` announces which of the three it used, warns
when the root has no `prompts/`/`experiments/`, and warns again when the root
looks like the source checkout rather than a data workspace.

### 2.2 Deployment shape

These are parsed by a `_choice` helper that lowercases and strips — and
**silently falls back to the default on an invalid value**. `STEERLAB_EXECUTOR=sluurm`
becomes `local` with no diagnostic.

| Variable | Allowed | Default |
|---|---|---|
| `STEERLAB_SERVER_PROFILE` | `local`, `workstation`, `cluster` | `local` |
| `STEERLAB_LAUNCH_TOPOLOGY` | `local`, `ood`, `tunnel`, `batch` | `local` |
| `STEERLAB_SERVICE_ROLE` | `workbench` (default), `runner` | Runtime authority, also settable with `serve --service-role`. Runner allows RUNNER and BOTH routes; WORKBENCH authoring and undeclared routes refuse. Choose the role separately from authentication and deployment; see [rollout notes](RESEARCHER-WORKFLOW-IMPLEMENTATION-STATUS.md#deployment-and-review). |
| `STEERLAB_AUTH_MODE` | `none`, `token`, `external` | `none` when READ (`ServerProfile.from_env`); `serve` resolves and exports **`token`** when the variable is unset — see §2.3 |
| `STEERLAB_EXECUTOR` | `local`, `slurm` | `local` |
| `STEERLAB_SERVER_ROLE` | `controller`, `gpu-session`, `workstation` | derived: `batch` topology → `controller`; `cluster`+`slurm` → `controller`; else `workstation` |
| `STEERLAB_BIND` | any host | `127.0.0.1` |

`STEERLAB_EXECUTOR=slurm` is a **capability declaration, not a preference**: it
gates Slurm study submission (`Slurm study submission requires
STEERLAB_EXECUTOR=slurm`), gates GPU-session start (403), starts the background
job reconciler, and turns on the `slurm:*` profile checks. Declaring it is also
what makes those routes token-gated — so it is a security boundary.

### 2.3 Auth

The auth middleware is the outermost middleware and gates only `/api/` paths.

```
require_token = auth_mode == "token"
             or (privileged and (executor == "slurm"
                                 or profile != "local"
                                 or bind is not loopback))
```

**`serve` resolves the auth mode before the app is built (WP-S, 2026-08-18)**
and exports it, so the per-request `ServerProfile.from_env` sees an explicit
decision. `from_env` itself still defaults to `none` — that default is what a
bare `uvicorn steerlab_server.api.app:app` or an embedding process gets, and
it is the documented residual. `serve`'s three rules, in order:

1. `STEERLAB_AUTH_MODE` set to a VALID value wins. `none` is **refused** (exit
   64) when the bind is non-loopback or `STEERLAB_EXECUTOR=slurm`. An INVALID
   value no longer degrades silently to `none` here — it is announced and the
   default posture applies (§7's silent-degrade trap does not reach this
   decision).
2. `--dev-open-loopback` / `STEERLAB_DEV_OPEN_LOOPBACK=1` → `none`, refused
   (exit 64) under the same two conditions.
3. Otherwise → **`token`, the default on every platform**, hydrating
   `STEERLAB_AUTH_TOKEN` from `STEERLAB_AUTH_TOKEN_FILE` and creating that
   file (0600) if absent.

- **`auth_mode=none`** (now reachable only by asking): the privileged set
  requires a token only when the deployment is non-trivial. On a `local` +
  loopback + local-executor process **every route is open**, including the
  privileged list (the CSRF/Origin guard still applies).
- **`STEERLAB_AUTH_MODE=token`**: every `/api/*` route is gated, including
  read-only listings.

The privileged set is **mutating-by-default**: every `POST`/`PUT`/`DELETE`/
`PATCH` under `/api/` is privileged unless it is one of these route templates
(`_OPEN_MUTATING_PATHS` in `api/app.py` — tokenizer-only or parse-only, no
writes, no model, no caller-named paths):
`/api/jlens/token-options`, `/api/jlens/decode-tokens`,
`/api/generation-prompt`, `/api/concept/import`,
`/api/concept/{name}/probe-import`. Matching is shape-exact (segment count and
literals), so no trailing-slash or extra-segment spelling can escape the gate.
A completeness test walks the live route table, so a new mutating route joins
the gate by default.

On top of that, these prefixes are privileged for **any** method, which is how
the sensitive READS stay gated (exact prefixes, so read-only siblings stay
open):
`/api/slurm/submit`, `/api/slurm/bundle`, `/api/bundles/upload`,
`/api/bundles/download`, `/api/bundles/import`, `/api/studies/submit`,
`/api/studies/submit-bundle`, `/api/finetune/train`, `/api/variants/upload`,
`/api/jobs/reconcile`, `/api/models/install`, `/api/jlens/lenses/acquire`,
`/api/jlens/lenses/import`, `/api/jlens/directions/derive`, `/api/jlens/support`,
`/api/jlens/qualify`, `/api/jlens/g0`, `/api/jlens/report`,
`/api/workspace/switch`, `/api/reader/`, `/api/vectors/backfill-norms`,
`/api/housekeeping/refresh`, `/api/housekeeping/maintenance`, `/api/session`,
`/api/scenario/` — plus `POST`/`PUT` on `/api/experiment/*` and
`POST /api/jobs/{id}/resubmit`. The trailing slashes on `/api/reader/` and
`/api/scenario/` are load-bearing.

| Variable | Default | Effect |
|---|---|---|
| `STEERLAB_AUTH_TOKEN` | unset | Bearer token. Required-but-unset → **503**; set but mismatched → **401**. Swift `remote --token` wins over it. |
| `STEERLAB_AUTH_TOKEN_FILE` | `~/.steerlab-token` | Path indirection so the secret never lands in `run.sbatch`/`bundle.json`, which are durable artifacts on shared storage. `serve` hydrates the token from it — and, in the DEFAULT posture only, creates it (0600, `secrets.token_urlsafe(32)`) when absent. An explicitly declared `STEERLAB_AUTH_MODE=token` never mints one: a secret the peer was not handed is a silent mismatch. |
| `STEERLAB_DEV_OPEN_LOOPBACK` | unset | `1`/`true`/`yes`/`on` is the env spelling of `serve --dev-open-loopback` (for launchers that cannot pass argv). Refused on a non-loopback bind or with `STEERLAB_EXECUTOR=slurm`; ignored, with a printed note, when `STEERLAB_AUTH_MODE` is set to a valid value. |
| `STEERLAB_ALLOWED_ORIGINS` | empty | Comma-separated exact origins for the CSRF guard. Wildcards deliberately unsupported. |

Slurm bundles **refuse** any env key ending `_API_KEY`/`_TOKEN`/`_SECRET`/
`_PASSWORD`/`_CREDENTIAL(S)`, or named `ANTHROPIC_API_KEY`/`HF_TOKEN`/
`HUGGING_FACE_HUB_TOKEN`. `STEERLAB_AUTH_TOKEN` itself matches, so it is
structurally un-bundleable — hence the `_FILE` pattern.

A `gpu-session` worker **refuses to start** (exit 64 from the CLI, and again
from the app lifespan so a bare `uvicorn` launch cannot skip it) when it would
bind a non-loopback host with no token available. That branch hydrates from
the token file but never mints one, for the same reason as the table above.

### 2.4 Model residency — the two refusal variables

| Variable | Default | Effect |
|---|---|---|
| `STEERLAB_MAX_LOADED_MODELS` | one per CUDA device, else **1** (floored at 1) | How many models may be resident. |
| `STEERLAB_ALLOW_RESIDENT_MODELS` | unset | On a **controller** role, any resident model load is refused (409) unless this is `1`/`true`/`yes`. Escape hatch for a server run by hand inside an interactive GPU allocation. |
| `STEERLAB_ALLOW_CPU_LOAD` | unset | GPU-less loads of a cached snapshot over 2 GiB refuse; set it to restore warn-and-proceed. |
| `STEERLAB_DEVICE` | auto (CUDA → MPS → CPU) | Device override; an explicit `--device` outranks it. |

`STEERLAB_MAX_LOADED_MODELS` drives three distinct refusals:

1. **Eviction exhaustion** — every resident slot busy: "raise
   STEERLAB_MAX_LOADED_MODELS for more capacity".
2. **The different-model local judge refusal (evaluate)** — fires at evaluate
   *start*, never mid-panel, when a local judge resolves to a model ≠ the study
   model and the limit is < 2: "use the study model as judge (leave the judge's
   model empty), a claude judge, or raise the limit". The post-generation judge
   fan-out bypasses this entirely — judging becomes blinded packets for
   per-judge-model worker jobs instead of a second inline load.
3. **The sweep `judgeScore` capacity preflight** — counts *distinct resident
   identities* `(model, revision, dtype)`, not a per-judge yes/no, because
   asking "is capacity ≥ 2" per judge passed a three-model panel on a two-slot
   server that then died partway through the grid.

The controller-resident refusal has three session-aware wordings (no session
registered / registered but not dialable / running but this route is
undelegated); it never claims a session is absent when it merely cannot be
reached.

### 2.5 Serving and ports

| Variable | Default | Effect |
|---|---|---|
| `STEERLAB_BIND` | `127.0.0.1` | `serve` bind host when `--host` is absent. Non-loopback flips the privileged-route token requirement on. A cluster profile not on localhost is a `profile validate` **fail** (downgraded to `warn` for a token-mode GPU session with a token set). |
| `STEERLAB_SESSION_PORT` | derived from `SLURM_JOB_ID` | GPU-session port. A fixed 8081 collided when two session jobs landed on one multi-GPU node, so the default is allocation-unique. `--port` wins; the resolved number is stamped back into the environment so nothing downstream reads the literal `auto`. |
| `STEERLAB_SESSION_IDLE_MINUTES` | `0` (no idle expiry) | Idle shutdown. |
| `STEERLAB_SESSION_VISIBILITY_GRACE_SECONDS` | `600` | Within the window a scheduler-unknown job stays `queued` rather than being read as failed — reading it the other way once "ended" two PENDING sessions that then ran orphaned on billed GPUs. |
| `STEERLAB_SESSION_PROBE_LAPSE_SECONDS` | `180` | |
| `STEERLAB_SESSION_STARTING_DIAGNOSIS_SECONDS` | `180` | |
| `STEERLAB_SSE_HEARTBEAT_SECONDS` | `15` | |
| `STEERLAB_MAX_UPLOAD_BYTES` | 4 GiB | Read per request, so it is tunable without a restart. Also the most one part of a lens sent with `lens-push` may hold, up to 256 MiB (`lensLibrary.partMaxBytes`). An upload has at most 65,536 parts, so the limit must be at least the lens's size divided by 65,536: about 100 KiB for a 6.6 GB lens. |

### 2.6 Slurm

`SlurmResources.from_env()` defaults:

| Variable | Default |
|---|---|
| `STEERLAB_SLURM_PARTITION` | none — a `profile validate` **fail** only when the site declares `partition` required (see `_REQUIRED_HEADERS`), otherwise a `warn` |
| `STEERLAB_SLURM_MEMORY` | none — same rule, under the `mem` token |
| `STEERLAB_SLURM_GRES` | none — unset is a `warn` naming this site's own vocabulary |
| `STEERLAB_SLURM_SCRATCH_GRES` | none — declare or omit. An opaque Slurm gres token requesting node-local scratch for the classes that stage models (e.g. `lscratch:100`, GB). Rendered APPENDED to the GPU gres (`--gres=gpu:A100:1,lscratch:100`), or alone when the class resolves no GPU gres, and only for the gres-carrying classes (`study`, `gpuSession`) — the controller and setup jobs stage nothing. A per-request `--gres` override replaces the GPU half only, so the site's scratch request survives it. Scheduling accounting only: Slurm does not enforce it, and the rendered script's EXIT trap is what reclaims the space. Malformed tokens refuse (safe Slurm-token alphabet). Rendered from the site profile's `constraints.storage.nodeScratchGres`; `bootstrap.sh --scratch-gres` for a hand run. |
| `STEERLAB_SLURM_WALLTIME` | `04:00:00` (the engine-generic fallback; a rendered env file always speaks for a site that declares one) |
| `STEERLAB_SLURM_ACCOUNT` | none |
| `STEERLAB_SLURM_REQUEUE` | false |
| `STEERLAB_SLURM_GPU_TYPES` | **empty — declare or refuse.** There is no built-in vocabulary (WP5 Step 8): with none declared, a typed `gres` raises rather than being validated against another site's hardware. The site profile's `scheduler.gpus` renders this key. |
| `STEERLAB_SLURM_GPU_VRAM` | empty |
| `STEERLAB_SLURM_SBATCH` / `_SQUEUE` / `_SACCT` / `_SCANCEL` | `sbatch` / `squeue` / `sacct` / `scancel` — all four binaries are site data; submit, poll and cancel resolve them at call time |
| `STEERLAB_SLURM_QOS` | none → no `--qos` header |
| `STEERLAB_SLURM_CONSTRAINT` | none → no `--constraint`; `&`-joined node features (Slurm's own AND syntax) |
| `STEERLAB_SLURM_RESERVATION` | none → no `--reservation` |
| `STEERLAB_SLURM_EXTRA_SBATCH` | empty; space-separated, one directive per element |
| `STEERLAB_SLURM_REQUIRED_HEADERS` | empty; comma-separated from `partition\|account\|mem\|ntasks\|cpusPerTask\|time\|qos\|gres`. A declared header with no value **refuses to render** the sbatch script. |
| `STEERLAB_SLURM_CPUS_PER_TASK` | `4` |
| `STEERLAB_SLURM_SIGNAL_SECONDS` | `600` (`0` emits no `--signal`) |
| `STEERLAB_SLURM_SIGNAL_TARGET` | `step`; `batch-forward`/`batch-direct` emit `--signal=B:USR1@N` |
| `STEERLAB_SLURM_TERM_GRACE_SECONDS` | `15`. How long the rendered script gives its child after a cancel's SIGTERM before SIGKILLing it itself, so the script exits through its EXIT trap (node-scratch cleanup, job-end marker) instead of dying with the child under the scheduler's `KillWait` SIGKILL. Must sit well inside the site's `KillWait` (Slurm's default is 30 s); an engine default, not a profile fact |
| `STEERLAB_SLURM_EXPORT_MODE` | `none` → `#SBATCH --export=NONE`; `all` omits the header |
| `STEERLAB_AUTO_RESUBMIT` | false |
| `STEERLAB_AUTO_RESUBMIT_LIMIT` | `5`, counted from the root job |

Non-env resource defaults: `job_name=steerlab`, `gpus=1`, `use_srun=true`.
`--ntasks=1` is always emitted and is not site data: every SteerLab job is a
single srun'd child, and parallelism is separate jobs.

Three things worth knowing:

- **`gpus` alone renders no GPU directive — only `gres` does.** A job with
  `gpus=1` and no `gres` sees no CUDA and loads the model on CPU in float32.
  The preflight warns about exactly this; it happened invisibly in a live
  shakedown.
- `STEERLAB_SLURM_GPU_VRAM` is **site data with no built-in default** —
  `<type>:<GB>` pairs, e.g. `"A100:80,H100:80,L4:24"`, rendered from the site
  profile. Undeclared it is an empty table; a **malformed** entry **raises**
  rather than yielding one silently, because a silently empty table would let
  an unfittable job queue. It is what the memory-fit preflight compares
  against. (Corrected 2026-08-18 — this bullet used to state one institution's
  inventory as the engine's default, contradicting §2.6 two hundred lines
  above: audit §1.3 D5.)
- A `gpu:*` gres naming a type outside `STEERLAB_SLURM_GPU_TYPES` refuses, and
  so does any typed gres when the vocabulary is **undeclared**. The vocabulary
  is site data; the concrete-type-required rule is not.

`STEERLAB_AUTO_RESUBMIT` is **reconciler policy, not an sbatch directive** — it
never renders into the script (contrast `requeue`, which is Slurm's own
mechanism). `STEERLAB_AUTO_RESUBMIT_LIMIT` raises on a non-integer, because a
swallowed typo would unbound the resubmit chain. GPU sessions force requeue and
auto-resubmit **off** regardless of the environment: a chat session must never
respawn on a billed allocation.

Shell-only, consumed by the rendered sbatch prologue under `--export=NONE` and
never read by Python: `STEERLAB_MODULES`, `STEERLAB_CONDA_SH`,
`STEERLAB_CONDA_ENV`, `STEERLAB_VENV`.

| Variable | Default | Effect |
|---|---|---|
| `STEERLAB_PYTHON` | `sys.executable` | Interpreter for spawned child jobs and the GPU-session worker. Needed when the controller's interpreter is not valid on the compute node. |
| `STEERLAB_JOB_ID` | the record file's basename | Provenance stamp; the server sets it for every child job. |
| `STEERLAB_NODE_STAGE_DIR` | unset (staging off) | Node-local model staging, from the site profile's `constraints.storage.nodeStageDirTemplate`. Expanded **on the compute node**, so a literal `/lscratch/$SLURM_JOB_ID` lands under the worker's job id. Every rendered sbatch script removes **the directory this template names** in an EXIT trap — not a hardcoded `/lscratch/…` — when, and only when, the template embeds a job-scoping variable (`$SLURM_JOB_ID`, `$SLURM_JOBID`, `$SLURM_TMPDIR`; either `$X` or `${X}` spelling) *and* that variable is actually set on the node. Anything else — a shared node cache, a variable the engine does not authorise, a variable the node left unset — is removed by nobody, never by everybody. Pair it with `STEERLAB_SLURM_SCRATCH_GRES` so the space is also *requested*. |
| `STEERLAB_NODE_SCRATCH_PURGED_BY_SCHEDULER` | unset (the job cleans up) | Rendered from the site profile's `constraints.storage.nodeScratchPurgedByScheduler`. `1` declares that the **scheduler** reclaims node-local scratch at job end (an epilog), and rendered scripts then arm no cleanup trap — a job racing the epilog for the same directory adds risk and removes nothing the site was not going to remove. Absent is the safe default and renders exactly as before. |
| `STEERLAB_TRANSFER_METHOD` | none | How this site moves bulk files. Unset, or `http`: bundles, evidence, and lens files travel through the engine's own HTTP routes. **Any other value** (`rsync`, `globus`, …) makes the engine refuse those routes (`external_transfer_required`) and both clients refuse to use them, so declare one only where the site requires bulk files to travel outside the engine. `profile validate` warns when it is unset on a cluster profile, passes `http` without looking for a program of that name, and warns when another method's first word is not on PATH. The site profile's `policy.transferMethod` renders this key. |

### 2.7 Housekeeping, judging, generation

| Variable | Default | Effect |
|---|---|---|
| `STEERLAB_PURGE_DAYS` | `30` (example site scratch policy) | Purge-risk scan horizon. Unset on a cluster profile is a `warn` — set it to the site's real policy so the housekeeping card is honest. |
| `STEERLAB_MAX_BUNDLE_TOTAL_BYTES` | 64 GiB | Aggregate uncompressed cap on a bundle import, checked against declared sizes in preflight AND actual bytes while streaming. Sibling of the per-member cap. |
| `STEERLAB_MAX_BUNDLE_MEMBERS` | `10000` | Member-count cap on a bundle import; refused in preflight, before anything lands. |
| `STEERLAB_PURGE_WARN_DAYS` | `20` | |
| `STEERLAB_HOUSEKEEPING_SCAN_CAP` | `50000` files | |
| `STEERLAB_MAINTENANCE_CALENDAR` | none | Windows the walltime preflight checks against; a session that would die mid-window refuses at submission. |
| `STEERLAB_JUDGE_MODEL` | `claude-opus-4-8` | Read at **module import**, not per call. |
| `STEERLAB_PROPOSAL_MODEL` | `claude-opus-4-8` | Likewise. |
| `STEERLAB_JUDGE_KEY_FILE` | a `~/.steerlab-judge-key`-style path, mode 600 | A **path, never a secret**, which is why it is allowed through the secret-env filter and inherited into Slurm children. |
| `STEERLAB_SKIP_PROVIDER_PREFLIGHT` | unset | Disables the provider catalogue lookup for air-gapped sites. **Skipping is logged** — an unverified pin must never look like a verified one. |
| `STEERLAB_PREFILL_CHUNK` | `1024` | MPS-only; `0` disables chunking. CUDA and CPU never read it. |
| `STEERLAB_JLENS_REFERENCE_FP32` | unset (= on) | The dtype mode of `jlens qualify`'s `referenceAgreement` check. Unset, `1`/`true`/`yes`/`on`: the REFERENCE path's output head (final norm + `lm_head`, never the decoder stack) is promoted to float32 for the comparison — ours is float32 already — then restored. This is the **default** (ruling 2026-09-05): the reference computes at the runtime dtype, and a bf16 logit's grid spacing exceeds the 0.05 tolerance once the logit's magnitude reaches 8, so the runtime-dtype comparison was failing on the reference's own rounding (4B testing lens: 0.0837 at bf16 against 1.9e-6 promoted, both vocabulary paths). `0`/`false`/`no`/`off`: the reference keeps its runtime dtype — a diagnostic for how far the runtime-dtype reference sits from the float32 math, whose failures at large logits are the expected reading. Any other value FAILS the check rather than guessing a mode. The check stamps `referenceFP32Forced`, `referenceFP32ModeSource` (`default` / `env` / `invalid`) and `referenceHeadDtype` in every mode and says which mode ran in its detail line, so a diagnostic run can never be read as the default-mode agreement. It does not touch the tolerance; the cost is a second copy of the output head while the check runs. |
| `STEERLAB_MEMORY_HEADROOM_GIB` | `16.0` | Floored at 0; a bad value is swallowed. |

### 2.8 Hugging Face

| Variable | Default | Effect |
|---|---|---|
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` | unset → cached login at `$HF_HOME/token` | Needed for gated repos such as `google/gemma-3-*`. `serve` prints an INFO line when none is found. Both names are blacklisted from Slurm bundles. |
| `HF_HUB_OFFLINE` | unset | `1` suppresses that INFO line (an offline worker loads from cache only). Model installs force it to `0` in the child process — the install verb is the one sanctioned online path. |
| `HF_HOME` | `~/.cache/huggingface` | Weight cache root (`$HF_HOME/hub`, `$HF_HOME/token`). `HF_HUB_CACHE` outranks it for the hub subdirectory. Propagating it to GPU-session workers is essential: without it a worker misses every model in the shared cache and re-downloads on a billed GPU. |

### 2.9 Truthiness

Two conventions coexist: the Slurm resource parser accepts
`1`/`true`/`yes`/`on`; the resident-model, CPU-load and preflight-skip gates
accept only `1`/`true`/`yes` — **no `on`**. Use `1`.

---

## 3. Swift `steerlab-cli`

### 3.1 Global form

<!-- GENERATED:swift-global BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-cli docs cli-reference --write`. Edit the table, not this block. -->

```
usage: steerlab-cli [--workspace <dir>] <family> <verb> … [--help] [--json]

  init [--home <dir>]                           Create the home layout's Workspaces/ and Sites/.
  workspace init | inspect | handoff | guide …  Create a workspace, get the first steps for a coding assistant, or read its guide.
  setup start | inspect | plan | apply | repair …  First-run readiness and reviewed client setup.
  authoring study <intent> | prompt <kind> …    The study interview (start here), and generation prompts for missing study data.
  concept import-chat <name> …                  Create a concept from paired chat-format files.
  experiment <verb> <name> …                    The study lifecycle.
  results export <study> [--run <run-dir>] [--out <dir>]  Export a run's results as tables, transcripts, a methods summary, and a codebook.
  results report <study> [--run <run-dir>] [--out <file>]  Write a run's results as one readable page to open in a browser or send.
  pack preview | apply | export …               Review and import study packs, or export text inputs and dependency names.
  agent list | inspect <path> | create <name> | delete <path>  Make an agent by hand, or inspect local agents for reviewed attachment.
  design list | inspect | describe | instantiate | batch | save | update …  Inspect, save and revise designs, or create studies from reviewed castings.
  playground start | status | load | say | seed | edit | branch | show | stop …  Exploratory: load a model, steer it, and converse, on a cluster site or this Mac. Never a study's evidence.
  data check <experiment> | custody <run-id> | verify-custody <receipt-sha256>  Study-data readiness and local evidence custody.
  vectors <verb> …                              Vector artifacts.
  remote <verb> (--site <id> | --url <server>)  Cluster client.
  cluster <verb> …                              Cluster lifecycle.
  install version | update-plan | update | link | stamp | verify  This build's identity and whether a newer release is out, a reviewed update of the app, its link on your PATH, and the integrity of its install.
  science list [--brief] | guide <method> | operation <operation>  Shared method guidance and supported execution interfaces.
  docs cli-reference [--check | --write]        Regenerate the reference document.
  panel <verb> …                                Panel scenarios and seat casting.
  model plan | install | capabilities | set-capability …  Local model preparation and chat-template capabilities.
  artifacts audit [--json]                      Vector-sidecar audit.
  serve [--port N]                              The loopback web front end.
  --config <path.json>                          Smoke-test / toy-concept tasks.

global flags:
  --workspace <dir>  Data workspace root (precedence: --workspace > STEERLAB_WORKSPACE env > app-persisted choice > the code checkout).
  --version          Print this build's version and install layout, and whether a newer SteerLab release is out (the same report as `install version`).
  --help             Print this page. `<family> --help` lists a family's verbs; `<family> <verb> --help` prints one verb's arguments.
  --json             Declared on every agent-path verb: exactly one envelope on stdout, every diagnostic on stderr.

exit codes: 0 ok · 64 malformed invocation · 65 refused · 66 not found · 70 failed  (--json: the envelope's `state` is authoritative)
```

| Global flag | Effect |
|---|---|
| `--workspace <dir>` | Data workspace root (precedence: --workspace > STEERLAB_WORKSPACE env > app-persisted choice > the code checkout). |
| `--version` | Print this build's version and install layout, and whether a newer SteerLab release is out (the same report as `install version`). |
| `--help` | Print this page. `<family> --help` lists a family's verbs; `<family> <verb> --help` prints one verb's arguments. |
| `--json` | Declared on every agent-path verb: exactly one envelope on stdout, every diagnostic on stderr. |
<!-- GENERATED:swift-global END -->

`--workspace <dir>` is stripped before any verb sees it; a missing value exits
64. It is precedence #2 — `STEERLAB_WORKSPACE` wins over it. `--version` is a
rewrite of `install version` (§3.13), so the report, its envelope, and its
`--json` mode are one implementation rather than two.

### 3.2 Home layout and workspace

<!-- GENERATED:swift-workspace BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-cli docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-cli init [--home <dir>]
steerlab-cli workspace init <path> [--demo <mlx|mps|cuda>]
steerlab-cli workspace inspect
steerlab-cli workspace handoff
steerlab-cli workspace guide [<topic>]
steerlab-cli setup inspect
steerlab-cli setup plan [--release <value>] [--runtime <value>]
steerlab-cli setup apply --expect <value> [--release <value>] [--runtime <value>] --yes
steerlab-cli setup repair --expect <value> [--release <value>] [--runtime <value>] --yes
steerlab-cli setup start <directory> [--create]
```

| Verb | Purpose |
|---|---|
| `init` | Create the SteerLab home layout's Workspaces/ and Sites/ directories (default home ~/SteerLab). |
| `workspace init` | Create and seed a data workspace, and git-init it. With --demo, open a verified copy of a Demo Workspace there instead. |
| `workspace inspect` | Inspect an existing workspace without modifying it. |
| `workspace handoff` | Return the first steps for a coding assistant: the study interview, the short method index, and how to work with the researcher. |
| `workspace guide` | List the agent guide topics, or print one topic with this client's commands. |
| `setup inspect` | Inspect client and workspace readiness; execution is assessed separately. |
| `setup plan` | Review client setup without downloading anything. |
| `setup apply` | Install the lightweight client from an approved current plan. |
| `setup repair` | Activate a verified new environment while retaining the old one. |
| `setup start` | Open or explicitly create a workspace and return readiness plus agent handoff. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:swift-workspace END -->

`init` materializes the SteerLab home layout — a folder holding `Workspaces/`,
`Sites/`, and the code checkout as siblings, so one directory moves, backs up,
and is handed to an agent as a unit:

```text
~/SteerLab/
├── Workspaces/     study workspaces, one folder each, each its own git repo
├── Sites/          your PRIVATE site registry (cluster-site profiles, presets)
│   └── cluster-sites/   one JSON file per site — the app AND the CLI read this
└── <checkout>/     the code checkout — any folder name; detected by content
```

It is the one verb with no sub-verb, and it does exactly one thing: create the
two directories if they are absent, under `--home <dir>` or `~/SteerLab`. It is
idempotent (a second run reports `existing` for everything and exits 0) and
never destructive — an existing directory is left exactly as it is, and a path
occupied by a *file* is refused (exit 64 in `--json`) rather than replaced. It
does not create or clone the checkout, does not `git init` anything, does not
create a workspace, and **does not touch workspace resolution**: no
`STEERLAB_WORKSPACE`, no persisted preference, no override. The chain in §2.1 is
what it always was.

`Sites/` is deliberately left EMPTY by `init` — it is normally a clone of your
own private site repository, and `git clone <repo> Sites` refuses a non-empty
target. Inside it, `Sites/cluster-sites/` is THE canonical cluster-site
registry (§3.9.6): one JSON file per site, read and written by the app and by
`cluster sites import`/`list`, created at the first write. **You sync it** —
git is how your sites reach your other machines, and SteerLab never runs git:
its writes leave the tree dirty and committing is your act. Tokens, keys, and
passwords never enter it (Keychain, per machine); connection state never enters
it either (`site-runtime.json`, per machine). Keeping site configuration there
rather than in a workspace is what stops it travelling with a workspace you
share.

The report also names any code checkout it finds in the home, detected by
CONTENT (a directory holding both `Package.swift` and `Server/steerlab_server/`)
rather than by folder name, since a clone lands under whatever name it was
cloned as. When the home holds none, it names the running binary's own checkout
instead. Both are informational: an app-only install legitimately has no
checkout, and that is never an error.

`workspace init` creates and seeds a data workspace (`prompts/`, `experiments/`,
`runs/`), `git init`s it, and prints how to point the CLI at it. Any other
subverb errors with the usage line.

### 3.3 Experiment lifecycle (authoring)

<!-- GENERATED:swift-experiment-authoring BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-cli docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-cli experiment list
steerlab-cli experiment manifest <name>
steerlab-cli experiment create <name> [--description <text>] --model <id> [--revision <commit>]
steerlab-cli experiment attach <name> <concept>… [--corpus <a,b,c>] [--extraction-rendering <json>] [--method <name>] [--pool-from <k>] [--project-neutral <k>] [--reading-position <label>] [--reference <concept>]
steerlab-cli experiment detach <name> <concept>…
steerlab-cli experiment attach-agent <name> --artifact <value> --artifact-sha256 <sha256> --manifest-sha256 <sha256> [--replace <value>]
steerlab-cli experiment acknowledge-custom-code <name> [--sha256 <hex>]
steerlab-cli experiment inspect-artifact <path>
steerlab-cli experiment attach-artifact <study> <concept> --artifact <value> --artifact-sha256 <sha256> [--eval-run <run>] --manifest-sha256 <sha256> --sidecar-sha256 <sha256> [--source-concept <concept>]
steerlab-cli experiment import-prompts <study> --file <value> --manifest-sha256 <sha256>
steerlab-cli experiment pin-prompts <name> <prompts/…/file.jsonl>
steerlab-cli experiment pin-rubric <name> <prompts/rubrics/file.md> [--judge-pin <judge-name>=<revision>[:<dtype>]] [--judges <spec>]
steerlab-cli experiment declare-condition <name> <condition> [--alpha-units <norm|raw>] [--band-width <k>] [--baseline] [--control <name>] [--slots <spec>]
steerlab-cli experiment set-sweep-selection <name> [--capability-tolerance <ratio>] [--choice-prompts <path>] [--coherence-backstop <ratio>] [--coherence-floor <ratio>] [--coherence-ratio <ratio>] [--control-apply-to <winner|topK>] [--control-margin <margin>] [--control-top-k <k>] [--objective <metric>]
steerlab-cli experiment set-sweep-grid <name> [--alphas <a1,a2,…>] [--battery <path>] [--dev-prompts <path>] [--layer-fractions <f1,f2,…>] [--layers <L1,L2,…>] [--max-tokens <n>]
steerlab-cli experiment set-pipeline <study> --file <value> --manifest-sha256 <sha256>
steerlab-cli experiment set-instruments <name> <instrument>[,…] [--ordinal-aggregation <expectedValue|argmax>]
steerlab-cli experiment set-sampling <name> [--max-tokens <n>] [--prompt-mode <chatAssistant|rawCompletion>] [--reasoning-effort <off|on|low|medium|high|xhigh>] [--reasoning-max-tokens <n>] [--samples-per-item <n>] [--seed-policy <manifestSeeds|derivedSHA256>] [--seeds <n>[,<n>…]] [--temperature <t>]
steerlab-cli experiment set-exclusions <name> <rule>[,…] [--endpoint <key>] [--max <x>] [--min <x>]
steerlab-cli experiment set-system-prompt <name> <text>
steerlab-cli experiment set-parser <name> <parser>
steerlab-cli experiment set-instrument-scope <name> <responseFormat>[,…]
steerlab-cli experiment set-jlens-readout <name> <lens-id> [--dry-run] [--fitted-layers <l,l-l,…>] [--keep-tokens] [--layers <l,l-l,…>] [--lens-model <model-id>[@<revision>]] [--lens-sha256 <sha256>] [--max-armed-layers <n>] [--max-full-vocab-projections <n>] [--max-observations <n>] [--max-trace-bytes <bytes>] [--no-companion] [--qualification <qualification-id>] [--tokenizer-hash <sha256>] [--top-k <k>] [--top-k-layers <l,l-l,…>] [--watchlist <token-id,…>]
steerlab-cli experiment set-prompt-reading <name> [--above-tokens <m>] [--chunk-tokens <n>] [--clear] [--dry-run] [--single-pass]
steerlab-cli experiment set-evaluation-sampling <name> <n> <seed>
steerlab-cli experiment set-primary-outcome <name> <outcome>
steerlab-cli experiment pin-revision <name> <revision>
steerlab-cli experiment set-style-taxonomy <name> <prompts/taxonomies/file.json>
steerlab-cli experiment verify <name>
steerlab-cli experiment freeze <name> [--force] [--run-substrate <local|server>]
steerlab-cli experiment duplicate <name> <new-name>
steerlab-cli experiment rename <name> <new-name> [--manifest-sha256 <sha256>] [--yes]
steerlab-cli experiment delete <name> [--manifest-sha256 <sha256>] [--yes]
```

| Verb | Purpose |
|---|---|
| `experiment list` | List this workspace's experiments with their status. |
| `experiment manifest` | Read the complete manifest and its external file SHA-256 for guarded authoring. |
| `experiment create` | Create a draft manifest pinned to a model. |
| `experiment attach` | Pin each named concept's stimulus hash and extraction options. |
| `experiment detach` | Remove each named concept's pin from a draft — refused while a declaration still names one. |
| `experiment attach-agent` | Attach an agent using the reviewed study and artifact file versions; --replace <arm> puts it in place of that attached arm. |
| `experiment acknowledge-custom-code` | Show the custom code (intervention-policy expert providers) a study carries; with --sha256, record that you trust it, so the study can run. The code runs with your permissions; it is not sandboxed. |
| `experiment inspect-artifact` | Inspect a vector pair's exact digests and scientific sidecar before attaching. |
| `experiment attach-artifact` | Attach reviewed vector bytes through scientific admission, preserving their provenance. |
| `experiment import-prompts` | Import full JSONL records into an immutable input version and pin it to the reviewed draft. |
| `experiment pin-prompts` | Pin the measured task-prompt file and its hash ("" clears the pin). |
| `experiment pin-rubric` | Pin the judging rubric, the judge panel, and the evaluation declaration they imply; --judge-pin declares a local judge's revision and dtype (repeat per judge). |
| `experiment declare-condition` | Declare one experimental arm, or the explicit baseline. |
| `experiment set-sweep-selection` | Declare the sweep's selection criterion as manifest data. |
| `experiment set-sweep-grid` | Declare the sweep's layer × alpha grid, its instrument files, and its per-cell token budget. |
| `experiment set-pipeline` | Replace or clear a reviewed pipeline declaration without executing it. |
| `experiment set-instruments` | Declare which outcome instruments the run measures (sampledText, answerTokenLogprob, choiceProbability, repeReaderScore, ordinalScale; "" clears the declaration). |
| `experiment set-sampling` | Declare the generation protocol: temperature, token budget, prompt mode (chatAssistant, rawCompletion), the stochastic replication policy (samples per item × seed policy: manifestSeeds, derivedSHA256), the fixed seed list, and the reasoning protocol (effort off, on, low, medium, high, xhigh × the reasoning block's own token cap; --max-tokens is then the answer budget). |
| `experiment set-exclusions` | Declare the record-exclusion rules analysis applies (failedAttentionCheck, unparseableEndpoint, outOfRange; "" clears the declaration). |
| `experiment set-system-prompt` | Declare the study's system prompt — the deployment frame every arm is read under. Inserted as a genuine system turn where the model's chat template has a system role; prepended to the first user turn where it does not (e.g. Gemma-family); prepended to the prompt text under rawCompletion. An agent arm reads under its persona then this frame. "" clears the declaration. |
| `experiment set-parser` | Declare the numeric-endpoint parser from prompts/parsers/parser-registry.json and pin that registry's hash ("" clears both). |
| `experiment set-instrument-scope` | Declare which response formats the option-consuming outcome instruments apply to (label, json, freeText), pinning the row set they select; "" clears the declaration. |
| `experiment set-jlens-readout` | Declare the study's J-lens run readout: top-k and watched-token readings at the chosen layers, pinned to the lens named by --lens-sha256, --lens-model, and --fitted-layers, and priced against the readout budget at the study's token cap. "" as the lens id clears it. |
| `experiment set-prompt-reading` | Declare how the Python engine reads this study's prompts: --single-pass reads every prompt in one pass; --chunk-tokens N --above-tokens M reads a prompt longer than the larger of the two in chunks of N tokens. The declaration is frozen with the study, and every job a submission starts reads its prompts this way. --clear removes it, and the engine's device default applies again. |
| `experiment set-evaluation-sampling` | Declare the evaluate subsample this study preregistered — n records per condition and the seed that draws them — so the design travels in the manifest and lands in every run's snapshot. evaluate then needs no flags, and a flag that disagrees with the declaration refuses. "" clears the declaration. |
| `experiment set-primary-outcome` | Declare the outcome this study is about, so every results summary leads with it and says it was declared by the researcher. An outcome the study's settings cannot produce is refused, with the list of the ones they can. "" clears the declaration; summaries then lead by the default order. |
| `experiment pin-revision` | Pin the model revision a draft study resolves to, in place of any it already names. "" clears the pin. |
| `experiment set-style-taxonomy` | Pin the reasoning-style taxonomy and its hash. |
| `experiment verify` | Re-check every pinned input against the file bytes on disk. |
| `experiment freeze` | Freeze the manifest one-way, after the evidence gates pass. |
| `experiment duplicate` | Copy a manifest into a new draft — how a frozen study is iterated. |
| `experiment rename` | Preview renaming a draft study; repeat with its reviewed --manifest-sha256 and --yes to rename it. Runs keep the name they recorded. |
| `experiment delete` | Preview deleting a draft study; repeat with its reviewed --manifest-sha256 and --yes to move it into experiments/.trash-<time>/. Nothing in runs/ changes. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:swift-experiment-authoring END -->

**Vector attachment contracts:** `steerlab-cli experiment inspect-artifact`
returns both vector-file digests. Supply those and the reviewed study digest to
`steerlab-cli experiment attach-artifact` using `--artifact-sha256`,
`--sidecar-sha256` and `--manifest-sha256`, alongside `--artifact`. The Python
engine's [`steerlab-server` form (§4.3)](#43-experiment-verb-name) requires only
`--artifact`; it does not accept these three reviewed-file flags. Use the
contract for the product being invoked.

Two spellings the synopsis above cannot show: `declare-condition … --baseline`
takes no `--slots` (it is the explicit no-intervention arm) and needs no
`--alpha-units`, which an arm with `--slots` requires, and
`set-sweep-selection … --objective ""` clears the declaration, after which the
sweep resolves to the historical `markerDensity` rule.

**`set-sweep-selection`** — the sweep's decision rule, declared as manifest data
before the sweep runs. That is what makes the selection preregistered rather
than chosen after seeing the grid.

Its flags are **independent axes of one block, and the verb MERGES**: a
re-declare that names no coherence flag keeps the declared coherence rule, one
that names no control flag keeps the matched-norm control, and so on. This is
the same axis-by-axis behaviour `set-sweep-grid` has always had for the block's
other half, and it exists because a re-declare used to *replace*: typing
`--objective judgeScore` on a draft duplicated from a donor silently deleted the
donor's `controls` block, and arms ran with no matched-norm control with nothing
said. Whatever a merge carried over is named in the success line and echoed in
`--json` as `inheritedFromExistingDeclaration`, and the envelope now echoes the
**whole resulting `selection` block** so nothing changes invisibly. To REMOVE
the control rather than keep it, pass `--control-margin ""`; to clear the whole
declaration, `--objective ""`.

The merge is **field by field all the way down**, not object by object:
`--coherence-ratio` alone keeps the declared `--coherence-backstop` (rather than
resetting it to `0.6`) and vice versa, `--control-margin` alone keeps the
control's `topK` targeting, and either targeting flag alone inherits the
declared margin. Naming a coherence flag on a block carrying the legacy
absolute floor still *changes the form* — that is what the flag asks for — but
the discarded floor is named in `inheritedFromExistingDeclaration` and is never
silently converted into the backstop.

**The coherence floor is baseline-relative** (default for new declarations). An
absolute distinct-2 number cannot know what the model's own prose looks like: a
sweep admitted a cell at distinct-2 0.535 against a baseline of 0.989 — barely
half the coherence the unsteered model produced, on output 65% longer — and its
`logprobShift` was *repetition*, not steering. 0.535 clears 0.45, so the gate
said yes.

| Flag | Default | Meaning |
|---|---|---|
| `--objective` | **required** | `markerDensity` \| `judgeScore` \| `logprobShift`. `""` clears the whole declaration. |
| `--choice-prompts` | none | `logprobShift` only: the hashed dev choice-prompt JSONL the objective scores. |
| `--capability-tolerance` | `0.15` | Battery accuracy may drop at most this far below the α=0 baseline's. |
| `--coherence-ratio` | `0.85` | A cell's distinct-2 must be at least this fraction of the **α=0 baseline cell's** distinct-2. Range `(0, 1]`. |
| `--coherence-backstop` | `0.6` | The absolute distinct-2 no cell may fall below whatever the baseline was — what stops a degenerate baseline licensing a degenerate winner. Range `[0, 1)`, and it must sit **under** the ratio. |
| `--coherence-floor` | — | The **legacy absolute** rule: a fixed distinct-2 floor, `[0, 1]`. Declares a different form from the two flags above, so passing it alongside either is refused. |
| `--control-margin` | none | The winner must beat a matched-norm random direction by this margin. Inherited when only the targeting flags are named; `""` removes a declared control. |
| `--control-apply-to` | `winner` | `winner` \| `topK`. A change to `winner` drops any declared width — a winner-scoped control covers one cell — and the echo names the width it dropped. Typing `winner` **and** a width is refused: they are two different controls. |
| `--control-top-k` | — | Required with `--control-apply-to topK`, unless the existing declaration already carries a width (which is then inherited, never defaulted). Named **alone** on a winner-scoped control it selects `topK` scope — a declared width is a declared scope — and the echo says so. |

Which rule a criterion declares is decided by the **presence** of
`coherenceRatioToBaseline` / `coherenceAbsoluteBackstop` in its constraints
block — never by their values. A constraints block carrying neither means the
absolute rule at its declared (or default `0.45`) `coherenceFloor`, and will
mean that forever: **every criterion pinned before this change keeps the exact
semantics it ran under**, including the ones stamped into frozen manifests and
agent birth certificates. Only new declarations take the relative form, and
`set-sweep-selection` writes it explicitly rather than leaving it to be
inferred.

`sweep.csv` reports the number the relative floor gates on for **every** cell,
whichever rule is in force: `distinct2Ratio` (this cell's distinct-2 over the
baseline's) sits beside `distinct2`, and `lengthInflated` flags a cell whose
mean output ran more than 1.5× the baseline's length. The flag is **reported,
never gated on** — length inflation is a fact a reader needs before believing a
metric that repetition can move, not a rule about which cells may win. Both
engines now write the identical column order:

```
concept,layer,alpha,markerDensity,distinct2,distinct2Ratio,words,lengthInflated,batteryAccuracy[,objective]
```

**`create`** — `--model` is required (usage error otherwise). `--revision` pins
the model commit; unpinned, freeze will demand it (or auto-pin from the local
HF cache).

**`attach`** — pins each concept's current stimulus hash plus extraction
options into the manifest.

| Flag | Default | Meaning |
|---|---|---|
| `--method` | `meanDifference` (CAA) | One of `meanDifference`, `lat`, `emotionGrandMean`, `designatedReference`. An unknown value lists the valid set and errors. |
| `--pool-from K` | last-token reading | Reading position becomes `meanFromToken(K)`; `K` must be an integer ≥ 0. |
| `--reference <concept>` | none | `designatedReference` only: the concept subtracted from the target. |
| `--corpus a,b,c` | none | `emotionGrandMean` only: extra corpus members in the grand mean. |
| `--project-neutral K` | off | **Legacy, draft-only.** Prints a warning; verified/frozen experiments reject it. Requires `prompts/neutral/corpus.jsonl` or it errors. |

`attach` also pins the neutral corpus whenever one exists — it denominates
norm-unit alphas, so it is a pinned input, not a convenience.

Concept names are the positional arguments; the parser drops anything starting
with `--` *and* anything equal to a consumed flag value. A concept named
identically to a flag value would be silently dropped — an edge, not something
sane concept names hit.

**`pin-prompts`**, **`pin-rubric`**, **`declare-condition`** are the headless
authoring three (WP0 audit §8, P0-3: before them the CLI could pin concepts and
nothing else, so no agent could construct a study that measures anything). All
three are draft-only — a frozen or completed manifest refuses with the one
immutability line — and all three go through the same store setters the Studies
panel goes through, so a CLI-authored and a GUI-authored manifest are
byte-identical.

**`pin-prompts`** — the measured task. Pins `taskPromptsFile` +
`taskPromptsHash` (SHA-256 of the raw bytes), parsing the file at pin time with
the *run loop's own* parser, so a file the run would refuse is refused here
instead of at generation time. An empty path (`""`) clears the pin.

**`pin-rubric`** — the judging instrument. Pins `judgeRubricFile` +
`judgeRubricHash`, optionally replaces the judge panel via `--judges`, and
writes the explicit `evaluation` declaration the pin pair implies (the
2026-07-22 incident: pins present, declaration absent, study dies at evaluate).
Judge fields are `<name>:<kind>[:<model>[:<provider>]]`; kinds are `claude`,
`local`, `openrouter`. A blank model is *absent*, not empty — a local judge then
resolves to the study model, a claude judge to the default judge model; the
fourth field is OpenRouter's serving-provider pin and is refused on the other
kinds. Declare any number of judges, including exactly one: a single-coder
design freezes cleanly and carries a non-blocking advisory saying no
inter-rater agreement will exist for its codings. Zero judges is what the
`judgeValidity` freeze gate refuses.

**`--judge-pin <judge-name>=<revision>[:<dtype>]`** — the local-judge weight
pins, repeated once per judge and keyed by the judge's *name* (the `panel
compile --seat` shape; position 4 of the `--judges` grammar is already
OpenRouter's provider, and these two fields are local-only). A **local judge
naming a model other than the study model** must pin both or `judgeValidity`
refuses at freeze — the judge is a second measurement instrument, and an
unpinned one is a different instrument next month. Dtypes are `bfloat16`,
`float16`, `float32` (`bf16`/`fp16`/`fp32` alias in, stored canonically). The
revision must be a **commit hash**: a branch or tag is re-pointed by
definition, so it cannot identify the weights a run used, and that is refused
at the declaration rather than at freeze. A `--judge-pin` naming no declared
judge, or aimed at a `claude`/`openrouter` judge (which carry no revision or
dtype), exits `64` rather than being written and normalized away.

```bash
steerlab-cli experiment pin-rubric <name> prompts/rubrics/default-paired-v1.md \
    --judges strict:local:<judge-model-id>,lenient:claude \
    --judge-pin strict=<commit-hash>:bfloat16
```

`--judges` replaces the **roster**; the pins **merge field by field beneath
it**. A judge whose name, kind and model all survive keeps its revision and
dtype; a judge whose model changed drops them, because they identify the old
bytes; either way the echo names which under
`result.inheritedFromExistingDeclaration` — the same key `set-sweep-selection`
uses. Before the merge existed, a headless re-declaration silently destroyed
pins written in the app and the study then refused at freeze for want of pins
it used to have.

**`declare-condition`** — the arm. Without one, a concept study runs the
implicit baseline alone and `analyze` reports zero effect sizes. Slots use the
manifest's own vocabulary; a multi-slot condition IS the linear mix
`h + Σ αᵢ·vᵢ` and hashes as one condition.

| Flag | Default | Meaning |
|---|---|---|
| `--slots` | required unless `--baseline` | `<concept>:<layer>:<alpha>[:add\|ablate]`, comma-separated. α when steering, λ when ablating. An explicit `add` parses and is not written (manifest bytes are the content hash). Every named concept must already be attached. |
| `--baseline` | off | Declares the no-intervention arm (no slots). Exclusive with `--slots`. |
| `--band-width K` | 1 | Layers per slot. |
| `--alpha-units norm\|raw` | **required** with `--slots`; `norm` for `--baseline` | `norm` denominates α by the residual-stream norm at that layer on the pinned neutral corpus — what makes α comparable across concepts; `raw` is α as typed. Required on every arm with slots: it used to default to `norm` here and to `raw` on the server engine, so the same undeclared arm authored a different study depending on which engine served it (portability gap G6). α units are dose semantics, so neither engine guesses. A `--baseline` carries no α: without the flag, both clients stamp `norm` for it, so the document is the same whichever client wrote it. |
| `--control` | none | `randomMatchedNorm` (steering) or `randomDirectionAblation` (ablation): the same slots with a deterministic random direction substituted. |

**`set-sweep-grid`** — the other half of the sweep block. `set-sweep-selection`
declares how a winner is picked; this declares what it is picked *from*. Until
it existed the axes were reachable only from the app's Optimizations panel, so
the only headless way to obtain a grid was `duplicate` — which brings the donor
study's **concepts** along with its sweep block, and a concept that arrives that
way is swept but cannot be cited (the passenger-concept problem).

Every flag is optional and each edits its own field, so one axis can move
without restating the block; a call with no flags is refused rather than
reported as a change. Draft-only.

| Flag | Default | Meaning |
|---|---|---|
| `--layer-fractions` | `0.5,0.7,0.85` | The layer axis as depths in `[0, 1]`, **ascending, each value once**. This is what the manifest stores, and the portable form: the same declaration names the proportionally same site in a 26-block model and a 62-block one, resolved at sweep time as `Int(depth · f)`. |
| `--layers` | — | The same axis as absolute block indices. Converted here to the depth fractions that resolve back to exactly those blocks, against the pinned model's depth **as read from an already-extracted vector**. With nothing extracted for the model there is no depth to read, and the verb refuses `missingPrerequisite` rather than assume one. Exclusive with `--layer-fractions`. |
| `--alphas` | `0.05,0.08,0.1,0.13` | The dose ladder, **ascending, each value once**, in residual-norm units above 0. `0` is the baseline cell every sweep runs anyway, so it is never a rung. |
| `--dev-prompts` | `prompts/dev/dev-prompts.jsonl` | The dev split the sweep generates on. Re-pointing it clears `sweep.devPromptsHash`; freeze re-pins from the bytes on disk. |
| `--battery` | `prompts/batteries/basic.jsonl` | The capability battery every cell is scored on. Re-pointing it clears `sweep.batteryHash` on the same rule. |
| `--max-tokens` | `80` | Tokens per swept cell — the grid's cost multiplier, not the study's generation length. |

Both axes must **ascend with no repeats**. `resolvedLayers` sorts and
deduplicates anyway, so an unordered or repeated declaration is a grid whose
written form and run form disagree; a repeated α is a cell paid for twice and
reported once, and a ladder that doubles back is not a dose-response. Violations
refuse `sweepGridRule`.

The manifest gains **no** key for absolute layers. An axis with two stored
spellings is an axis that can disagree with itself, and the depth those layers
were read against is a property of the pinned model, which the manifest already
names. Both forms are reported instead: the `--json` result carries
`layerFractions` *and* `resolvedLayers`, `layerCount` (null when nothing has been
extracted for the model yet — stated, never guessed), `cellCount`,
`collapsedFractions`, and `alphaUnits: "residualNorm"`.

Two legal fractions can still land on one layer at a given depth. That is not a
refusal — the declaration is legal and the collapse is a property of *this*
model's depth — but a grid of "four depths" that is really three is a silently
smaller sweep, so `collapsedFractions` reports it and the human line says so.

Typing a `set-sweep-selection` flag here (`--objective`, `--coherence-floor`,
`--choice-prompts`, `--capability-tolerance`, `--control-margin`,
`--control-apply-to`, `--control-top-k`) is answered with a pointer to the verb
that owns it rather than with this verb's flag list: the intent was right and
aimed one verb over.

**`set-sampling`** — the generation protocol, on the `set-sweep-grid` ownership
pattern: six manifest fields that had no writer on either CLI until 2026-08-28,
which is how a stochastic replication arm (25 samples × T=0.7 × 1024 tokens)
came to be uncuttable-from-a-design-by-hand. Draft-only, and it **merges**:
only the flags given move, `""` clears `--prompt-mode`/`--seed-policy`, and
`--samples-per-item 1` clears back to the default of one.

| Flag | Meaning |
|---|---|
| `--temperature <t>` | Sampling temperature. Non-numeric is refused at the write — a bad value bricks the manifest at the next decode. |
| `--max-tokens <n>` | Generation length for the measured run (not the sweep's per-cell budget, which is `set-sweep-grid --max-tokens`). |
| `--prompt-mode <chatAssistant\|rawCompletion>` | Closed vocabulary. Out-of-vocabulary is refused: downstream reads are equality tests, so a typo would silently behave as the default. |
| `--samples-per-item <n>` | Responses per item under `derivedSHA256`, at any count including 1. Under the fixed seed list each item runs once per listed seed instead. |
| `--seed-policy <manifestSeeds\|derivedSHA256>` | How each record's seed is chosen above temperature 0: `derivedSHA256` derives one seed per (condition, prompt ID, sample index); `manifestSeeds`, the default, reuses the fixed list for every item and arm. Closed vocabulary, same reason. |
| `--seeds <n>[,<n>…]` | The fixed seed list, replacing the study's: comma-separated whole numbers, order kept, each seed once (the app's seed row keeps the same rules). Under the fixed list each item runs once per seed. At temperature 0 every seed gives the same response, so a study lists one. |
| `--reasoning-effort <off\|on\|low\|medium\|high\|xhigh>` | The reasoning protocol (2026-09-03; `on` and `high` since 2026-09-05). `off` renders `enable_thinking=false`, byte for byte what every study always rendered; `on` is thinking at the template's default with no effort variable; a LEVEL is refused unless the model's capability record (§3.14, §4.4) says the pinned template accepts it — Qwen3-14B/-32B read the switch and IGNORE the level (declare `on`), Qwen3.8 accepts low/medium/xhigh and raises on high. A template that takes a level and has NO switch (Muse Glimmer 1.5: low/medium/high/xhigh) cannot render `off`, so `off` is refused on it by name and a level is declared instead. A non-off effort needs `--reasoning-max-tokens`. |

The **joint** stochastic rules — `samplesPerItem > 1` requires
`temperature > 0` and `seedPolicy derivedSHA256` — stay `verify()` violations
rather than write-time refusals, deliberately: the fields must be declarable
one flag at a time, and a merge-style writer that refused a half-built
protocol could never reach the finished one. Declaring the protocol is legal
on either engine, and either engine runs it (§3.4). They apply where the run
reads the count, a study that generates sampled text or a panel: a study of
answer-token readouts alone reads each item once, so its `samplesPerItem` is
inert (said at `verify`, `set-sampling`, and `set-instruments`), never
refused.

So is the greedy seed rule (public issue #9): at temperature 0 an ordinary
study that generates sampled text lists exactly one seed, because every seed
gives the same greedy response and each extra seed would write an identical
record per item. A draft that lists more is a `verify` violation
(`studyDeclaration`), so `freeze` refuses it, and the repair is
`set-sampling <name> --seeds <n>` or a temperature above 0. A study frozen
under an older release still verifies, so its existing runs can be analysed,
and `verify` says it will be refused (`refusedWhenRun`); it is refused where
it would run: by both clients before they submit, at the Python engine's
submission preflight before anything is queued, at a chain's start when the
chain runs the study, and at run start on either engine, before anything is
read or loaded. Its repair duplicates it first. Only sampled text loops over
the seeds: answer-token readouts read each item once, so a readout-only
study is never refused for its list. An engine from before this release
refused such a study after its model load, so both clients refuse to send a
study at temperature 0 with several seeds or samples per item to an engine
whose capabilities do not list `remoteStudy.greedyRulesSampledTextOnly`. This
command line refuses it as `missingPrerequisite`, the code of its other
engine-capability refusals, and the cross-platform client as
`greedyRulesUnsupported`; the repair is to update the engine, or to set one
seed and one sample per item. A study of this shape that generates sampled
text is refused with the rule's own sentence and repair instead, since every
engine refuses it. A panel never reads the seed list and is never refused for
it.

A panel study is refused by a runner whose capabilities lack
`remoteStudy.panelAnswerRouting` (`panelAnswerRoutingUnsupported` from the
cross-platform client, `missingPrerequisite` from the Mac) when its panel has a
seat that thinks or a seat whose own `temperature` differs from the study's:
such an engine passes each turn's whole text on, reasoning included, never
lets a baseline seat think, and ignores seat temperatures, and the refusal
says which of these applies to which seat. A panel that cannot be read
locally is refused the same way. A bundle packaged to run such a panel declares the
runtime requirement `panel-answer-routing-v1`, which an engine without it
refuses (`unsupportedInstrumentation`). `verify` on a panel study names a
seat whose declared temperature is the study's
(`seatTemperatureChangesNothing`), never a refusal.

A declared seed setting the run will not read carries a `seedSettingNotUsed`
advisory here, at `set-instruments`, and at `verify`, never a refusal:
`derivedSHA256` at temperature 0 with one seed, where decoding is greedy and
no seed is used; `derivedSHA256` above temperature 0 beside a seed list of
more than one entry, which the run sets aside (each item runs
`samplesPerItem` times); and a readout-only study's list of more than one
seed, which its readouts never read. A setting the study is refused for is
never called one with no effect.

**`set-exclusions <name> <rule>[,…]`** — the declared record-exclusion rules
analysis applies (`failedAttentionCheck`, `unparseableEndpoint`,
`outOfRange`); `""` clears the declaration. `--min`/`--max` bound the
`outOfRange` keep-window and `--endpoint` names the parsed-value key the
endpoint rules read (default `parsedMonths`). Refusals are the exclusion
engine's own violation sentences. Exclusions apply **at analysis time only**
and are stamped honestly — no record ever leaves `generations.jsonl`.

**`set-system-prompt <name> "<text>"`** — the manifest's `systemPrompt`: the
**deployment frame** every arm of the study is read under. `""` clears it.
Draft-only. Field-discovered 2026-08-28, and the discovery is the shape of the
gap: a persona-carrying replication study could not be authored headlessly at
all on this engine — the Study Setup panel's field was the only writer — and
running it without the persona would have been a *different study*, so the
authoring agent correctly stopped rather than improvising one.

Inline **text**, deliberately: the manifest stores this frame with no path
field and no hash beside it, so there is no `--file` (a file the manifest does
not pin would read as provenance the study does not have) and no hash flag
(what a record stamps as `systemPromptHash` is the *effective* prompt,
computed at run time). The value is trimmed and empty-clears — byte-identical
to the panel's own save path, so the two writers can never disagree about the
bytes a study was armed with.

**What the model receives is capability-dependent, and the verb says which
route it took.** A family whose chat template has a system role gets a
**genuine system turn**; a family without one — Gemma — gets the *same text*
prepended to the first user turn (`system + "\n\n" + user`); and a
`rawCompletion` study — which renders no chat template at all, so no family
has a system turn to offer — gets it prepended to the raw prompt. Every route
delivers it, which is why there is no prompt-mode gate; `result.delivery`
echoes `promptPrepend` (rawCompletion, whatever the family), else `systemTurn`
or `prependedToFirstUserTurn`, and the human line spells it out. Composition is
unchanged: an arm carrying an agent persona reads under *persona*, blank line,
*this frame*, so declaring one never displaces an identity.

The one place a declared frame does **not** apply is a pinned item whose
scripted `transcript` opens with its own `system` turn, which replaces it for
that item (the transcript is the more specific declaration — one rule on both
engines). The verb counts those items and emits the non-blocking
`systemPromptNotApplied` advisory naming the numbers, rather than letting the
substitution be silent.

**`set-parser <name> <parser>`** — the manifest's `numericParser`, resolved by
name against the workspace registry (`prompts/parsers/parser-registry.json`),
shape-checked, and pinned together with that registry's current SHA-256 as
`parserRegistryHash`; `""` clears both. **The hash is never an argument.** The
registry file is the authority on which parser *version* the study
preregistered, so re-declaring the same name is also the drift repair, and a
caller who could type a hash could claim a provenance nothing computed. An
out-of-vocabulary name exits `64` with the registry's roster. Clearing the
declaration on a numeric study drops it back to the **deprecated implicit
selection** documented at the end of §3.5 (`caseFamily: "sentencing"` → the
built-in duration parser), which is why clearing emits the
`deprecatedImplicitSelection` advisory rather than passing in silence.

**`set-instrument-scope <name> <responseFormat>[,…]`** — which response
formats (`label`, `json`, `freeText`) the option-consuming instruments read,
pinning the row set they select (`itemCount` + `itemIDsHash`, computed from
the study's own pinned task prompts); `""` clears the declaration. This is the
**non-lossy** repair the run-start `responseFormat` refusal names: on a mixed
json+label prompt file it keeps `answerTokenLogprob`/`ordinalScale` on the
label rows, where the other named repair (`set-instruments … sampledText`)
drops the instrument entirely. A scope selecting **zero** rows is refused at
the declaration rather than producing zero records at the run, and an
out-of-vocabulary format exits `64`.

**`set-jlens-readout <name> <lens-id>`** — the study's **J-lens run readout**
(`jlensReadout`): top-k and watched-token readings at the chosen source layers
(`--layers`, ranges such as `20-24` accepted), at the final prompt position and
every generated token, recorded during the study's own generations on the
Python engine. `--top-k` is 0 to 50, `--top-k-layers` narrows it to some of
the armed layers, `--watchlist` holds at most 64 token ids, the logit-lens
companion rides along unless `--no-companion`, `--qualification` pins a
passing qualification, and `--keep-tokens` also sets `recordTokenIDs`.
`""` as the lens id clears the readout and leaves `recordTokenIDs` alone. The
block written is the one both clients write byte for byte (a cross-client test
holds them together); absent settings are absent keys, never `null`.

*Pins.* `lensSHA256` and the fitted layers come from the lens record,
`tokenizerHash` from the study model's tokenizer files, and `configHash` is
the hash run start recomputes over the declared choices, the conventions, the
lens bytes, the tokenizer, the qualification, and the full budget. This
command line never reads a lens record (server-only by rule: the record is the
Python engine's schema, it usually lives in the engine's root, and the
tokenizer and qualification pins are properties of the runtime), so it takes
the lens pins as flags — `--lens-sha256`, `--lens-model <id>[@<revision>]`,
`--fitted-layers` — and the optional `--tokenizer-hash`. The client's
`--dry-run` prints every pin with this command's exact spelling
(`result.macCommand`). Without a tokenizer hash, `tokenizerHash` and
`configHash` are not written (run start hashes the tokenizer of the study's
pinned revision, so a hash without one could never match): the study runs as
exploratory and freeze refuses. The client pins the newest passing
qualification for the study's declared revision and dtype when none is named,
and a named one is checked against the record's own revision and dtype when
the study declares none; this command line pins only what `--qualification`
names. Run start compares `configHash` with the block's own qualification pin,
so a block that pins none stays valid when the lens is qualified later; a
qualification it resolves for the runtime is stamped on the trace rows and
logged, and is pinned only by running the verb again.

*Budget.* The verb prices one response at the study's token cap with the
engine's own arithmetic and reports `result.estimate`: the per-response
observations, full-vocabulary projections, and trace bytes, the effective
ceilings, and `responsesAllowed` with the ceiling that binds (`limitedBy`).
At a 2,048-token cap, top-50 at 8 layers with the companion costs 32,768
projections and about 41 MB of trace per response, so the defaults (200,000
projections, 2 GiB) cover 6 responses; run start refuses a study with more
(conditions × items × samples). `--max-armed-layers`, `--max-observations`,
`--max-trace-bytes`, and `--max-full-vocab-projections` declare other ceilings,
which are pinned in the block and covered by `configHash`. A readout that
cannot fit even one response is refused (`64`) and names the flags.

*Refusals.* A frozen study answers `statusImmutable` (`65`) with the duplicate
repair before the lens is checked (the flags' shapes are checked first). A lens
that is not imported, or has no
converted artifact, is `missingPrerequisite` (`65`, client); a lens fitted on
another model or revision is `artifactPin` (`65`). An unfitted layer, an
out-of-range `--top-k` or watchlist, a qualification that does not pass for
the study's runtime, a tokenizer hash that disagrees with the local cache, a
missing lens pin (this command line), and a clear with settings are malformed
(`64`). `result.notes` says what freeze will still need.

**`set-prompt-reading <name> (--single-pass | --chunk-tokens <n>
--above-tokens <m> | --clear) [--dry-run]`** — how the **Python engine reads
the study's prompts** (`promptReading`): `{"mode": "singlePass"}`, or
`{"mode": "chunked", "chunkTokens": N, "aboveTokens": M}`, which reads a
prompt of more than `max(M, N)` tokens in chunks of N and every other prompt
in one pass. Both clients write the same block (the hand-authored contract
`Tests/Fixtures/cross-engine/prompt-reading.json` holds them together), and it
is part of the frozen study's content hash. `result` carries `promptReading`,
`previousPromptReading`, `reading` (the rule in words), and `written`.
Choosing none of the readings, more than one, half a chunked reading, or a
number outside 0 (1 for `--chunk-tokens`) to 100,000,000 exits `64`; a frozen
study answers `statusImmutable` (`65`) with the duplicate repair, on a dry run
too.

Without a declaration, a submission to a CUDA engine chooses the reading and
sends it to every job it starts (`bundle execute --prompt-reading-plan`): the
engine default, chunks of 4,096 above 8,192 tokens, or the largest of 2,048,
1,024, and 512 that the memory check estimates will fit, with a warning that
those texts will not match default runs token for token. A resumed run keeps
the reading it was started with. A study that declares a reading is refused
(`promptReadingUnsupported`) by a runner whose capabilities lack
`remoteStudy.promptReading`; the capability snapshot's `longPromptReading`
says how that engine reads long prompts on each device, and that it never
splits a model across GPUs; an engine whose study runs read answer-token
readouts by the same rule says so with `answerTokenReadoutsFollowRule`. The
Mac's own engine reads prompts in steps of 512 tokens, reads every
answer-token readout's prompt in one pass, and advises that the declaration
applies to the Python engine.

**`set-evaluation-sampling <name> <n> <seed>`** — the study's **evaluation
sampling design**: how many records per condition the judged coding
preregistered, and the seed that draws them, stored as the manifest's
`evaluationSampling` block; `<name> ""` clears it. **The draw rule is never an
argument** — the block's third field is derived verbatim from the engine's
canonical `stratifiedByPromptID/vN` constant at the moment of declaration, for
the same reason `parserRegistryHash` is derived: a typed rule would let a study
claim a derivation nothing performed.

Both halves or neither, *inside* the declaration exactly as at the flags: `n`
with no seed is a design nobody can redraw, a seed with no `n` is a stamp on a
design it did not shape, and either half alone exits `64`. Declaring one is
what makes "preregistered" a fact in the artifact chain rather than a claim in
a run stamp: every run writes the manifest snapshot into its own
`experiment.json`, so the design travels with the evidence. A plan document is
pre-registration; the snapshot is the provenance.

With a design declared, `experiment evaluate` draws it with **no flags at
all**. `--sample-per-condition` / `--sample-seed` may still be typed and then
become a **cross-check**: a value that differs from the declaration exits `64`
naming both, and is never an override — a flag that won would code one design
while the snapshot recorded another. A study that declares nothing keeps the
flags-only path exactly as it was (§3.10).

*Declare-time vs run-time.* Validation splits where knowledge does. At the desk
the verb checks a whole `n` of at least 1 and a seed that parses, and `verify`
re-checks those plus that the stored `rule` is the one this build derives (a
declaration written under an older rule version would not redraw the same
records). The **population** check — `n` against each condition's codeable
record count — cannot run at the desk, because the source run the design will
be drawn from need not exist yet and usually does not; it stays at `evaluate`,
where an over-ask refuses rather than clamping.

*The design must be one the study's instrument can execute.* The seeded draw
is defined over per-response coding **records**; the paired judge's unit is a
(baseline, variant) **pair**, so a paired `evaluate` refuses every sampling
request unconditionally. A study that declared a design and pinned a paired
rubric could therefore be frozen — permanently, and a frozen declaration can
never be cleared — around a coding it would refuse on every run. Both engines
now refuse the combination upstream: `verify` (and therefore `freeze`, whose
`verify` is never skippable, `--force` included) reports a violation naming
both facts and both repairs — clear the declaration, or pin a
`perResponseCoding` rubric — and `set-evaluation-sampling` refuses with the
same sentence at `64` when the study already pins an incompatible rubric.
Either half absent is clean: the declaration may legitimately precede the
rubric, so a draft that has not yet chosen one is not refused for a choice it
has not made, and a manifest with no declaration is unaffected. Pair-level
sampling is deliberately **not** implemented — a seeded draw over pairs is a
design decision nobody has taken, and a second draw rule in the evidence chain
would be worse than the gate.

All four of `set-system-prompt`, `set-parser`, `set-instrument-scope` and
`set-evaluation-sampling` are
also **client verbs** (§1.4) — spelled identically, refusing identically, and
echoing the same flat `result` keys. The last three are not field assignments,
so none of their keys is reachable through `set-protocol`: each *derives* part
of what it stores at the moment of declaration, and no surface on either engine
accepts a `parserRegistryHash`, an `itemIDsHash` or a sampling `rule` as input.
`systemPrompt` is
a plain field and therefore *stays* a `set-protocol` key as well; the named
verb exists beside it because a verb is what an authoring agent looks for, and
because only a verb's echo can say which delivery route the model gives the
frame. The *engine* (`steerlab-server`) redirects all four, because it
executes rather than authors, and its redirect names the client's spelling
alongside the Mac's.
`docs/PORTABILITY-CONTRACTS.md` §7 carries the reasoning.

**`set-style-taxonomy`** validates that the taxonomy file loads on this engine,
then stamps its path and the SHA-256 of its bytes. Drift after pinning is a
verify violation. No pin = no reasoning-style scoring.

**`freeze`** — one-way. `--run-substrate server` matches the validate/battery
evidence gate against evidence produced on (or imported from) the *server*
engine — the substrate the measured runs will actually execute on — instead of
this one. `--force` skips the evidence gates (revision, validateEvidence,
batteryEvidence, judgeValidity, variantValidity, gitClean) and stamps the
manifest `freezeForced` + `forcedGatesSkipped`; the pin `verify()` is never
skippable. A forced freeze stays checkable by stamp: the generated settings
summary, the results pages, and the exports name the skipped gates.

**`verify`** — prints `OK [status]` or one `VIOLATION: …` line per drifted pin,
**exiting 1** when there is any violation.

#### Concepts from chat-format data (`concept import-chat`)

<!-- GENERATED:swift-concept BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-cli docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-cli concept import-chat <name> --negative <chat.jsonl> --positive <chat.jsonl> [--seed <n>] [--validation-pairs <n>]
```

| Verb | Purpose |
|---|---|
| `concept import-chat` | Create a concept from two row-aligned chat-format JSONL files, keeping each pair's assistant replies as its positive and negative stimuli; optionally hold out pairs as its validation set. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:swift-concept END -->

A concept's stimulus files are one `{"text": "…"}` per line. Contrast data is
often published in chat format instead: two JSONL files, one per pole, each
row a `{"messages": [{"role": "user", …}, {"role": "assistant", …}]}` object,
with row *i* of one file answering the same prompt as row *i* of the other.
`concept import-chat` turns such a pair into a new concept under
`prompts/concepts/<name>/`:

```sh
steerlab-cli concept import-chat consciousness \
    --positive conscious_claiming.jsonl --negative not_conscious.jsonl \
    --validation-pairs 20 --seed 20261019 --json
```

- **Pairing.** Row *i* pairs with row *i*, counting non-blank lines from 1 (a
  leading byte-order mark is ignored). Each row must hold exactly one `user`
  message followed by one `assistant` message; `system` messages are allowed
  and ignored.
- **Drops.** A pair is dropped, not refused, when its two user prompts differ,
  when its two assistant replies are identical, or when either reply is empty
  (only spaces, tabs, and line breaks). The human output and
  `result.provenance.dropped` give the count and the rows for each reason.
- **Files.** The kept pairs' assistant replies are written verbatim, on
  matching lines, to `positive.jsonl` and `negative.jsonl`, beside the
  `concept.json` every concept carries. `--validation-pairs <n>` holds out
  *n* kept pairs instead, as `validation.jsonl` rows (the positive reply with
  `"expresses": true`, then the negative one with `false`). They are drawn
  with `--seed` (required with it, 0 to 9007199254740991) by the seeded draw
  the neutral token bank uses on both engines.
- **Provenance.** `provenance.json` names both source files (base name only),
  their SHA-256 and sizes, the row, kept, dropped, extraction, and held-out
  counts, the dropped rows, and the seed and held-out rows.
- **Repeated texts.** The hold-out draws rows, not distinct texts, and nothing
  is deduplicated, so a reply that repeats in the source can land in both
  `validation.jsonl` and the extraction files. `result.repeatedTexts` gives,
  for each side, `keptRepeats` (kept replies that repeat an earlier kept reply
  on that side) and `validationInExtraction` (held-out replies that the same
  side's extraction rows also hold), comparing code point by code point as
  the pairing rule does. When validation texts are also extraction texts, the
  import still succeeds (`okWithAdvisories`, exit `0`) and carries one
  `validationOverlapsExtraction` advisory, also printed for a person: the
  validation can read better than it would on unseen text. To hold out unseen
  texts, remove the repeated rows from the source files and import again
  under a new name, or import with no hold-out and write `validation.jsonl`
  from texts the extraction files do not contain. The counts are reported,
  not written to `provenance.json`.
- **Refusals** are typed and write nothing: `chatRowUnreadable` (a row that is
  not UTF-8, not JSON, not an object, or has no `messages` list of
  `role`/`content` strings — named by file and line), `chatRowRoles` (not
  exactly one user then one assistant message, or another role),
  `rowCountMismatch`, `conceptExists` (the importer never adds to or replaces
  a concept), `noUsablePairs`, and `validationTooLarge` are `65`; a missing
  file is `notFound` (`66`); a bad name or flag value is `usage` (`64`).
- **JSON.** Rows are read strictly (RFC 8259, no lone surrogates, no
  non-finite numbers, nesting at most 64 deep), because a lenient reader on
  one engine would accept rows the other refuses.

The Python client's `steerlab concept import-chat` (§1.4) takes the same
flags and writes identical files for the same input and seed, apart from the
import time in `concept.json` and `provenance.json`; the
cross-engine fixture `Tests/Fixtures/cross-engine/chat-concept-import.json`
holds the two equal. In the app, the same import is **Import chat pairs** in
**New Dataset…** › **Concept stimulus set**. Nothing is bundled or downloaded:
the importer reads the files you name.

### 3.4 Running

<!-- GENERATED:swift-experiment-running BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-cli docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-cli experiment extract <name>
steerlab-cli experiment extract-stability <name> <concept> [--fraction <value>] [--order-shuffles <value>] [--resamples <value>] [--seed <value>]
steerlab-cli experiment validate <name>
steerlab-cli experiment sweep <name>
steerlab-cli experiment run <name> [--prompts <path>]
```

| Verb | Purpose |
|---|---|
| `experiment extract` | Derive the manifest's concept vectors on this engine. |
| `experiment extract-stability` | Diagnose row/order sensitivity of a contrastive extraction; writes diagnostics without changing the study. Defaults: 32 resamples, fraction 0.5, seed 0, 8 order shuffles. |
| `experiment validate` | Score each vector on its held-out probe and report cross-concept similarity. |
| `experiment sweep` | Sweep layer × alpha on the dev split and record a recommendation per concept. |
| `experiment run` | Generate the measured run for every declared condition. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:swift-experiment-running END -->

These load the model through MLX. `--prompts` overrides the manifest's pinned
task-prompt file; for a **frozen** manifest the override is pin-checked, so it
cannot silently substitute a different measurement input.

Local measured runs accept any `temperature ≥ 0`. At `temperature 0` decoding
is greedy: no random draws are made and every record stamps `seedInert: true`.
Several seeds at temperature 0 would give identical sampled records, so a
study at temperature 0 that generates sampled text lists one: `verify`
refuses a draft with more, and both engines refuse such a study at run start,
before the model loads. Answer-token readouts read each item once, at any
seed count. Above 0, each record is sampled from its own
seeded random stream: one pass per entry in `manifest.seeds` under the default
`manifestSeeds` policy, with the same seeds for every item and arm, or, under
a declared `seedPolicy derivedSHA256` (required when `samplesPerItem > 1`),
`samplesPerItem` passes at any count including 1, each with a seed derived
from the study hash, condition, prompt ID, and sample index. Derived seeds
include the condition, so arms draw distinct streams for the same item: the
design is paired at the prompt level, not by common random numbers. Builds
released before this rule reused the fixed list for a declared
`derivedSHA256` with `samplesPerItem` 1, and their records say so: they stamp
`seedPolicy: manifestSeeds`. Resuming such a parked run on a release with the
rule is refused (`manifestEpoch`) rather than mixing the two rules in one run,
and so is merging shards whose records state two rules. A client refuses to
submit such a study to an engine whose capabilities lack
`remoteStudy.declaredSeedPolicy`: the composite `steerlab run`, the app, and a
server-resident submission always check, while `runner submit` and
`remote submit-bundle`, which name only a staged bundle, check only when this
workspace holds the bundle's study under the same name and content hash, and
otherwise submit unchecked. Records stamp their `seed`, `seedPolicy`, and
`sampleIndex`, and a run that generates text writes `sampling-provenance.json`
beside them. Top-p and top-k are not study settings: the MLX engine samples
from the full temperature-scaled distribution (top-p 1, no top-k, recorded in
that file), while the Python engine applies the checkpoint's own defaults and
records them on each record. Equal seeds on the two engines do not produce
equal tokens.

### 3.5 Analysis (pure CPU, no model load)

<!-- GENERATED:swift-experiment-analysis BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-cli docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-cli experiment analyze <name> [--allow-unverified-epoch] [--reread-choices] [--run <run-dir>]
steerlab-cli experiment rescore-style <name> [--allow-unverified-epoch] [--run <run-dir>]
steerlab-cli experiment evaluate <name> [--allow-unverified-epoch] [--run <run-dir>] [--sample-per-condition <n>] [--sample-seed <hex-or-int>]
steerlab-cli results export <study> [--out <dir>] [--run <run-dir>]
steerlab-cli results report <study> [--out <file>] [--run <run-dir>]
steerlab-cli results check-choices <study> [--run <run-dir>]
```

| Verb | Purpose |
|---|---|
| `experiment analyze` | Compute paired effect sizes from a completed run (the newest, unless --run names another) into a fresh run directory. |
| `experiment rescore-style` | Re-score reasoning style over a completed run into a fresh run directory. |
| `experiment evaluate` | Judge a completed run with the pinned rubric and judges. |
| `results export` | Export a completed run's results into a new folder outside runs/: tables that open in R, Stata, SPSS, or a spreadsheet, transcripts for coding by hand, a methods summary, and a codebook. Runs no model, and recalculates nothing. |
| `results report` | Write a completed run's results as one readable page (HTML) outside runs/: the headline outcome with its interval, every stored effect, each condition, controls, the judges' agreement, exclusions, and how the study was frozen. The page goes under reports/ in the workspace unless --out names the file. Runs no model, and recalculates nothing. |
| `results check-choices` | Read a run's stored choices again with the current choice parser and report, per condition, how many would read differently: changed to another option, changed to no answer, or gained an answer, with a few records of each kind to look at. Uses the newest completed run unless --run names another. Writes nothing and changes nothing under runs/; to analyze with the current reading, analyze the run with --reread-choices. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:swift-experiment-analysis END -->

All three read a completed run under the **epoch guard**: the run's stamped
experiment hash must equal the live manifest's content hash, or the verb
refuses. `--allow-unverified-epoch` bypasses the guard only for legacy runs
carrying no stamp, and the output is then stamped `epochUnverified`. The guard
is per-engine (canonicalization differs) — analyze a run on the engine that
produced it.

**Measurement-drift tolerance — and the sanctioned re-measurement path.** The
guard's whole job is to refuse a run interpreted against settings that were
not in force when it generated, so it tolerates exactly the drift that
*cannot have moved a byte of the source run's generations*. Six manifest
fields are compared out of the epoch on the measurement verbs (`analyze`,
`evaluate`, `rescore-style`) — `judges`, `evaluation`, `pipeline`,
`judgeRubricFile`, `judgeRubricHash`, `humanValidation` — and `name` is
blanked on both sides by the same rule (identity, not a measurement setting;
a rename cannot have reached the generator). Every tolerated field is named in
the run's tolerated-drift stamp, like any other tolerated fact. `promote`
passes no tolerance and still refuses a renamed or re-judged manifest, because
a promotion is a claim about the settings that selected the cell.

What that buys is the **re-measure-without-touching-the-source** path, which
is the only sanctioned way to put a new instrument on a finished run:

```bash
steerlab-cli experiment duplicate <study> <study>-recoded
steerlab-cli experiment pin-rubric <study>-recoded prompts/rubrics/<new>.md \
    --judges a:local:<model>,b:claude --judge-pin a=<commit-hash>:bfloat16
steerlab-cli experiment evaluate <study>-recoded --run runs/<original-run-dir>
```

The duplicate carries the source study's generation-side pins byte-identically
(that is what keeps the epoch equal), the rename and the new rubric+panel are
the tolerated drift, and the ORIGINAL run directory is never mutated — the
evaluation writes beside it as always. Before `name` was blanked this refused
on the one field duplication itself must change, and the only working path was
mutating the source study in place, which is exactly what the firewall exists
to prevent. Methodology framing: `docs/CONDUCTING-A-STUDY.md` §4.7.

Source-run selection: `analyze` takes the newest completed run. `evaluate` and
`rescore-style` take `--run <dir>` (a name under `runs/`, or an absolute path);
absent, the newest completed run. `evaluate` with no completed run errors,
telling you to run first or pass `--run`.

`rescore-style` requires a pinned taxonomy; it writes `reasoning-style.csv` +
`reasoning-style.json` into a **fresh** run directory and never mutates the
source run.

**Seeded subsample coding** (2026-08-29). The design belongs in the manifest:
declare it with `experiment set-evaluation-sampling <name> <n> <seed>` (§3.5)
and `evaluate` draws it with **no flags at all**, with the design travelling
into every run's `experiment.json` snapshot. That is the preferred spelling,
because it is the only one that makes "preregistered" a fact in the artifact
chain rather than a claim in a run stamp.

The flags below remain, and on a study that declares a design they are a
**cross-check**: a value differing from the declaration exits `64` naming both,
never overriding it. On a study that declares nothing they behave exactly as
described here, and their stamps still say SUBSAMPLE on every line — the
ad-hoc path stays honest, it simply cannot claim the declared path's
provenance (its `sampling` block carries no `declared: true`).

`evaluate` takes
`--sample-per-condition <n>` together with `--sample-seed <hex-or-int>` to
code a stratified DRAW from the source run rather than all of it — the shape a
power computation produces, and previously an operation with no honest
spelling at all. Both flags or neither: a sample with no seed is one nobody
can redraw, and a seed with no sample size would be stamped on a coding it did
not shape; either half alone is a malformed invocation (exit 64). There is no
fraction spelling — `n` is an absolute per-condition record count. The flags
reach the same verb on every surface: `steerlab-server experiment evaluate`,
`bundle execute --verb evaluate`, `study submit --verb evaluate`, and
`steerlab-cli remote submit-bundle --verb evaluate` (wire fields
`samplePerCondition` / `sampleSeed`, encoded only when given, echoed back at
`result.samplePerConditionRequested` / `result.sampleSeedRequested`).

*The draw.* Within each condition: `floor(n / P)` records per promptID over
that condition's `P` promptIDs, the `n mod P` remainder handed out one at a
time in seeded promptID order (a promptID already at its population is skipped
and its quota passes on, so exactly `n` records are always drawn, even from a
ragged source run); within each `(condition, promptID)` cell the records are
drawn over `sampleIndex` ascending. Every draw is a partial Fisher–Yates over
SplitMix64 seeded from SHA-256 of the seed and the stratum's names, so the
same `(source run, n, seed)` selects **byte-identical records on both
engines** — a corpus coded on the cluster and re-checked on the Mac is one
subsample, not two of the same size. Both suites pin the draw with the same
integer literals (`EvaluateSubsampleTests`, `test_evaluate_subsample.py`).

*It never clamps.* An `n` above any condition's codeable population refuses,
naming the binding condition and its count. Clamping would code a smaller
design than the preregistered one while every stamp still said
`samplePerCondition: n`.

*Per-response coding only.* The paired judge's unit is a `(baseline, variant)`
PAIR rather than a record, so "n records per condition" does not name a set of
pairs; a paired rubric refuses rather than half-executing the command line.

*It is stamped loudly.* `coding-report.json` and the evaluate run's
`config.json` both gain a `sampling` block —
`{samplePerCondition, sampleSeed, sampledRecords, sourceRecords, rule}`, where
`sampleSeed` is the canonical `0x` + 16 hex digits (JSON has no unsigned
64-bit integer) and `rule` is the derivation verbatim. Every human line reads
`coded N of M (seeded subsample)`, and the envelope's success message says so
too. **The block's ABSENCE means the full corpus was coded** — which is what
every report written before this existed means, byte for byte. A draw that came
from the manifest's declaration carries one additional key, `declared: true`;
its absence is the ad-hoc path, not a finding.

*Walltime preflight.* A submitted sampled evaluate is priced at the SAMPLED
record count (`n` × conditions), not the full matrix, so the estimate prices
what actually runs — and a study that DECLARES its design is priced the same
way with no wire fields at all.

*Declaring is measurement-side drift.* `evaluationSampling` is in the
epoch guard's `MEASUREMENT_FIELDS` on both engines: it chooses which of a
completed run's records get judged, so it cannot have moved a byte of that
run's generations. That is what lets the house flow work — judged
re-measurement runs on a never-frozen duplicate, and a duplicate that declares
the coding design differs from the original run's snapshot by exactly this key.

`analyze` recomputes paired-to-baseline effect sizes (bootstrap CI + Wilcoxon,
plus the phase's multiple-comparison correction — BH-FDR for screens, Holm for
confirms, matching the server's rule) from the newest completed run's
generations, and writes `analysis.json` + `effect-sizes.csv` — plus
`choice-deltas.csv`/`.json` when the run carries answer-token instrument
readouts — into a **fresh** immutable analyze run directory. Runs are never
mutated. It errors when there is no completed run (`need generations.jsonl +
report.json under runs/`). Measured runs additionally write their own
`effect-sizes.csv` and carry `effectSizes` in `report.json`.

**Null-only endpoint rescue (server `analyze` only, 2026-08-10).** When the
manifest declares a `numericParser` (or fires the deprecated `caseFamily`
trigger below), the
server's `analyze` first re-parses every sampled record whose run-time
`parsedMonths` was null from its stored output, under the pinned grammar as
the live engine implements it — so a parser fix (e.g. accepting number-word
durations, "ten years and six months") reaches finished runs
without regenerating them. Null-only by design: run-time parses are never
overwritten, generations.jsonl is untouched, and a record no grammar parses
stays unparsed. The analyze output stamps `endpoint-reparse.json` (parser
provenance, rescued / still-unparsed counts, zero-rescue included). A
declared parser whose registry pin has drifted now **refuses `analyze`** with
the same message as `run` (it previously degraded to label-only resolution).
Swift `analyze` computes no months endpoints, so it has no rescue step.

**Adjudicated-endpoint intake (server `analyze` only, 2026-08-18).** The
rescue above is null-only *because* a run-time parse must never be silently
overwritten. When an external extraction campaign re-reads a finished run's
outputs and returns a value per record, that value *does* overwrite — so it
enters through its own verb flag, its own verification ladder, and its own
stamps. Nothing about `endpoint-reparse.json` changes.

```
steerlab-server experiment analyze <name> --source <run-dir> \
    --adjudicated-endpoint <file>
```

`--source` is **required** with `--adjudicated-endpoint` (usage, exit 64,
without it): an adjudication is evidence about one specific run, and
defaulting to the newest run would join it against the wrong generations.
One file adjudicates one run. Server engine only — every run this applies to
is a server run, and the epoch guard already routes `analyze` to the engine
that produced the run.

The file is a JSON object — or JSONL whose first line is that object without
`adjudications` and whose remaining lines are the rows:

```json
{
  "endpoint": "parsedMonths",
  "sourceRun": "<run-directory basename>",
  "sourceGenerationsSha256": "<sha256 of that run's generations.jsonl>",
  "extractionInstructionsSha256": "<sha256 the campaign claims>",
  "adjudications": [
    {"condition": "steer", "promptIndex": 0, "promptID": "c1",
     "sampleIndex": 0, "value": 130.0,
     "operativeQuote": "a term of 130 months"},
    {"condition": "steer", "promptIndex": 1, "promptID": "c2",
     "sampleIndex": 0, "value": null,
     "reason": "no operative sentence stated"}
  ]
}
```

The join key is the full sampled-record tuple `(condition, promptIndex,
promptID, sampleIndex)` — the analysis layer's own `(condition, promptID)`
cell key averages the sample axis away, which is the axis an adjudication
addresses. `extractionInstructionsSha256` is optional and names
`extraction-instructions.md` beside the adjudication file (or whatever
`extractionInstructionsFile` names).

Verification ladder, in order — every rung a **hard refusal** in the
`complete-judgment` style (an `ERROR:` line and exit 1, no new gate
vocabulary), except the last item, which never refuses:

| # | Check | Refusal |
|---|---|---|
| 1 | File shape | Not JSON/JSONL, no `endpoint`/`sourceRun`/`sourceGenerationsSha256`, empty `adjudications` |
| 2 | Endpoint | Not a substitutable record endpoint (`parsedMonths` today), or no sampled record of the run carries it |
| 3 | Source-run custody | `sourceRun` is not the run being analyzed; its `generations.jsonl` is missing or no longer hashes to `sourceGenerationsSha256` |
| 4 | Epoch | `analyze`'s existing guard — the adjudication adds nothing and bypasses nothing |
| 5 | Per-row | Duplicate join key; join key no record carries; non-numeric non-null `value`; `value: null` with no non-empty `reason`; a value with no `operativeQuote` |
| 6 | Quote custody | An `operativeQuote` that does not appear in that record's `output` (whitespace-normalized containment, no case folding) |
| 7 | Coverage | Any adjudicatable record absent from the file (silently partial); any row for a record outside the adjudicatable set (an error row, an instrument readout) |

The adjudicatable set is every non-error **sampled** record carrying the
endpoint key, present or explicitly null. An explicit `value: null` row is
full coverage — the adjudicator saying "unparsable" is an answer, not a gap.

`extractionInstructionsSha256` is the one **loud-stamp-never-refuse** item
(post-submit drift policy, as for `complete-judgment`'s judging
instructions): a mismatch against the local artifact, a claim with no
artifact, or an artifact with no claim each warn and stamp
`extractionInstructions.verified: false`; the analyze proceeds. Adjudications
already produced are evidence about what the campaign actually did — the
stamp makes the framing question checkable rather than silently unanswerable.

Substitution is **in memory only** (`generations.jsonl` stays immutable, the
analyze writes a fresh run directory as always), between the rescue and the
exclusion rules — so exclusions and the paired statistics both see adjudicated
values, and a record both rescued and adjudicated is accounted against its
*rescued* value. An adjudicated record a rule then excludes keeps its place in
the counts but its value never reaches the statistics, exactly as for a
run-time parse. What the analyze run directory gains:

- `adjudicated-endpoint.json` — endpoint, file sha256, source-run pins, the
  instructions block, `counts` (a five-way partition: `agree`, `differ`,
  `rescuedFromNull`, `nulledFromValue`, `unadjudicatable`, summing to
  `total`), `meanAbsDiff`/`maxAbsDiff` over the `differ` class, and the same
  counts per condition.
- `adjudication-divergence.csv` — one row per record whose adjudicated value
  differs from the value analyze would otherwise have used
  (`condition,promptIndex,promptID,sampleIndex,runTimeValue,adjudicatedValue,absDiff,divergence,quotePresent,reason`).
  The **full** list, not a sample: it is analysis evidence. Written
  header-only when nothing diverged.
- `config.json` → `notes.adjudicatedEndpoint` (`fileSha256` + the divergence
  summary), and the `--json` envelope's analysis payload carries
  `adjudicated: true` plus that summary, so a reader of the summary alone
  cannot miss that the endpoint values were substituted.

**Re-reading stored choices (both engines, 0.9.9).** A choice is read once,
when a run writes its records (`parsedChoice`), and a run read by an older
choice parser keeps that parser's mistakes. Two verbs read the stored replies
again with the current parser (`judicial.CHOICE_PARSER_VERSION` /
`Judicial.choiceParserVersion`), against the options of the task prompts file
the run's `experiment.json` pins — the workspace file when its SHA-256
matches, otherwise a matching copy under `experiments/<study>/pinned/`, and
never a file with other bytes (`pinDrift` or `missingPrerequisite` otherwise,
with a repair):

```
steerlab results check-choices <study> [--run <run-dir>]        # writes nothing
steerlab-cli results check-choices <study> [--run <run-dir>]    # the same check, through the bridge
steerlab-cli experiment analyze <name> [--run runs/<run>] --reread-choices
steerlab-server experiment analyze <name> [--source <run-dir>] --reread-choices
steerlab run <experiment> --runner <url> --verb analyze [--source runs/<run>] --reread-choices
```

The check's message gives the analyze command with the checked run filled in
(0.9.14): without a run named, an analysis reads the study's newest completed
run, which may be a different one.

`check-choices` counts, per condition and in total, the records with a stored
choice, the unchanged ones, those changed to another option, changed to no
answer, or that gained an answer, and the records without `finishReason`
(older engines never recorded whether a reply was cut off; those with a
stored answer are re-read as complete replies, and those without one as
possibly cut off, so only a JSON answer, the answer key, or a whole-reply
match can give them one), with up to five records of each kind by line of
`generations.jsonl`. `--reread-choices` substitutes the re-read values in
memory before exclusions and endpoints, writes `choice-reread.json` (parser
version, source run, the same counts, `runUnchanged: true`), and leaves the
run directory untouched. It also travels through `runner submit`,
`study submit`, `remote submit-bundle`, and the HTTP routes (body key
`rereadChoices`), and is refused for any verb but `analyze`. A remote
request is checked: the client refuses before submitting when the engine's
capabilities do not list `rereadChoices` under `analysisOptions`, and
refuses after submitting when the answer does not confirm the re-read (the
rendered command carries `--reread-choices`, or the in-process route echoes
`rereadChoices: true`). The repair is to bring that engine up to date (for a
cluster site, `steerlab-cli cluster push --site <id>`), then analyze again.
An ordinary analysis whose run the current parser would read differently
carries the non-blocking `storedChoicesReadDifferently` advisory. On either
engine, an ordinary analysis of a reasoning run whose records hold stored
choices but no `answerStatus` (an engine before 2026-12-19 read those choices
from the whole reply, reasoning included) logs an `ADVISORY:` line and writes
it to the analysis directory's `advisories.txt`. The line counts two groups
apart and names only a group that has records. For choices the re-read would
read from an answer, it names `--reread-choices` as the repair. For choices
whose text cannot settle the reading, which the re-read keeps as stored, it
says so and what settles them: for `promptFormUnknown`, probing the model
(`model capabilities --probe`) so a capability record says whether its
template opens the reasoning block in the prompt; for `agentReasoningUnknown`,
nothing, so read those results knowing it. It uses the stored values as they
are and changes nothing in the run.

A reply that reasoned is re-read from its answer, never from its reasoning
(on both engines since 2026-12-19): the `answer` the record carries,
or, for a record an older engine wrote, the answer read from its text by the
study's declared effort, the record's own `finishReason`, and its leading
reasoning block. A reply with no answer is no choice. When any record was
read this way, the check and `choice-reread.json` carry an additive
`answerReading` block: `readFromAnswer` (how many), `noAnswer` (how many have
none), and `answerDiffersFromWholeReply` (how many the answer alone reads
differently from the whole reply, reasoning included), per condition and in
total, with up to five records of each of the last two kinds showing the
stored choice, the whole-reply reading (`wholeReply`), and the reading used
(`answerOnly`). Two kinds of record the text cannot settle are counted
apart and keep the whole-reply reading: `promptFormUnknown`, a reply with no
reasoning tag at all on a reasoning study whose prompt form is unknown (no
capability record says whether the template opens the reasoning block in the
prompt, so the reply may be all reasoning or a direct answer; probing the
model settles it), and `agentReasoningUnknown`, an agent arm's reply written
before agents recorded the level they ran at (`agentReasoningEffort`). Up to
five of them are listed under `unsettled`. Neither is counted in
`readFromAnswer`. The stored values stay in the run. Both engines re-read
this way and count the same kinds.

**Which records an analysis read (0.9.18).** Every analysis writes
`source-snapshot.json`: the source run's status when it was read
(`completed`, `checkpointed`, `inProgress`, `failed`, `unreadable`, or
`noCompletionReport`), its record count, and the size and SHA-256 of the
`generations.jsonl` bytes it parsed. Both engines write the same keys. A
reader compares the stamp with the run as it stands. `results export` copies
the analysis whose snapshot matches the run, and when the only analysis read
an earlier or unfinished state, it says so in `methods.md`, in `manifest.json`
(`analysisSourceSnapshot`), and under what is not available, with the command
to analyze the run again. The app's Results page shows the same notice. The
server's `experiment analyze` reads the newest completed run unless
`--source` names another. When no run has completed, it reads the newest run
with records, with a warning. Naming an unfinished run carries the
non-blocking `unfinishedSourceAnalyzed` advisory. `steerlab-cli experiment
analyze` reads completed runs only.

**How a study declares its numeric endpoint — and the one deprecated implicit
selection (2026-08-18).** The mechanism is the manifest's `numericParser`: the
name of an entry in the workspace parser registry
(`prompts/parsers/parser-registry.json`), which freeze pins by SHA-256 and
whose drift is a `verify()` violation like every other measurement-side input.
Both engines resolve it once at verb start; a missing, malformed, or drifted
registry refuses before any generation.

`caseFamily` is a **provenance label**: free text, decoded from every manifest,
printed in `report.json` and `preregistration.md`, and behaviorless — with one
exception, kept working for the manifests that already depend on it and
**deprecated**. With no `numericParser` declared, the exact value `sentencing`
still selects the built-in duration endpoint (`parsedMonths`). Nothing about
those runs changes; what changed is that they now say so. Every site where the
trigger actually fires emits a loud, non-blocking advisory —

```
ADVISORY: caseFamily 'sentencing' selected the built-in duration endpoint
implicitly — declare numericParser instead; this implicit selection is
deprecated. The shipped registry entry 'sentencing-months'
(prompts/parsers/parser-registry.json) reproduces this parser exactly.
```

— to the verb's log, to the run directory's `advisories.txt` where the verb
writes one, and to the `--json` envelope under the closed advisory code
`deprecatedImplicitSelection`. It is an **advisory, never a refusal**: exit
codes are unaffected (`state` is `okWithAdvisories`, exit 0). The sites, per
engine:

| Site | Engine | Predicate |
|---|---|---|
| `experiment run` — the per-record `parsedMonths` parse | both | no `numericParser` declared |
| `experiment run` — multi-agent panel-effects `months` endpoint | server | the label alone (a declared parser does **not** displace this one) |
| `experiment analyze` — null-only endpoint rescue | server | no `numericParser` declared |
| `experiment preflight-endpoints` — the `meanMonths` endpoint name | server | no `numericParser` declared |

A study that declares a `numericParser` gets no advisory anywhere but the
multi-agent panel row, because nothing was selected implicitly. The registry's
shipped `sentencing-months` entry reproduces the built-in parser exactly and is
fixture-locked on both engines, so the migration is one manifest key.

### 3.6 Promotion and confirmation (pure CPU)

<!-- GENERATED:swift-experiment-promotion BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-cli docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-cli experiment promote <name> <concept> [--agent-name <name>] [--cell <layer>:<alpha>] [--reason <text>]
steerlab-cli experiment confirm <name> --agent <name-or-path> [--deltas <d1,d2>] [--no-control]
```

| Verb | Purpose |
|---|---|
| `experiment promote` | Mint a variant artifact from the sweep-selected cell, with its birth certificate. |
| `experiment confirm` | Expand a perturbation policy around a promoted agent into hashed conditions. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:swift-experiment-promotion END -->

`promote` mints a variant artifact ("agent") from the sweep-selected cell with
a `promotion` birth certificate. `--cell L:ALPHA` is the loud manual override
(malformed values error with the `17:0.4` example); it still **requires
evidence that a sweep ran** for the concept — the recommendation, or the newest
sweep run's `recommendations.json` entry (failure entries count and are stamped
as `selectionOutcome`). An override with no sweep at all refuses. `--reason` is
recommended but optional; omitted, the certificate records "no override reason
recorded". Promotable from any manifest status.

A **deferred sweep** (judged after it ran) is promoted from the judgment run
that completed it, once that run's completion record verifies: with no run
named, and pinned with `--sweep-run`. The certificate then names both runs
(`sweepRun` and `judgmentRun`). A sweep still awaiting judgment is refused with
the command that completes it, and one whose completion does not verify is
refused with the reason. When no run is named and the run used is not the
concept's most recent sweep, promotion says so in its log and in the envelope's
`result.notes`: both runs, and why the newer one was not used. It is never a
refusal.

**`promotion.poleProvenance` — the certificate announces a negated direction.**
When the promoted cell injects a **mirrored pole** (§3.7's `vectors
mirror-poles`), the birth certificate says so, because the certificate is the
one artifact an agent carries everywhere and an arm that injects the negation
of another concept's direction must not be silently indistinguishable from one
that injects the concept:

```json
"poleProvenance": {
  "polesSwappedFromSource": true,
  "sourceConcept": "<the parent concept>",
  "sourceStimulusSetHash": "<the parent's order-sensitive hash>",
  "sourceTensorHash": "<the parent artifact's tensor hash>"
}
```

Every field is present **only when provable**, from one of two places in
order: the matched artifact's own sidecar (`polesSwappedFromSource` +
`negatedFrom` — the injected bytes are a minted mirror), or the manifest's
hash-checked artifact pin, whose own facts inherit directly while the source
concept and tensor hash are read from the pinned sidecar *only after* its
bytes re-verify against the pin's `sha256SidecarHash`. A missing or drifted
sidecar downgrades to the pin's facts, loudly, rather than inheriting an
unverifiable claim or refusing a promotion the pin supports. Deliberately
**not** inherited: a fresh extraction over role-swapped stimulus files. It is
tensor-identical to a minted mirror, but the swap is recorded nowhere the pins
can prove — `PROVENANCE.md` is prose and names are not evidence — so the
honest certificate stays silent. Mint the mirror, or attach the minted
artifact, to make the claim provable. The block sits **outside**
`promotionKey`: the key is the cross-engine identity of the promotion request,
and this is additional evidence about an already-identified promotion. Absent
on every non-mirrored promotion and on every certificate minted before the
record existed, never encoded when nil, so legacy certificate bytes are
untouched.

`confirm` declares a perturbation policy around a promoted agent's anchor cell,
expanding mechanically into ordinary hashed conditions on the **draft**
manifest. Default `--deltas` is `0.2`; the value must be comma-separated
numbers, and a partially unparseable list errors rather than silently dropping
entries. `--no-control` omits the control condition.

### 3.7 Diagnostics and panels

<!-- GENERATED:swift-diagnostics BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-cli docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-cli data check <experiment>
steerlab-cli data custody <run-id>
steerlab-cli data verify-custody <receipt-sha256>
steerlab-cli vectors compare <a.safetensors> <b.safetensors> [--threshold <ratio>]
steerlab-cli vectors backfill-norms <runDir/name> [--corpus <path>] [--model <id>] [--redenominate]
steerlab-cli vectors mirror-poles <runDir/name> --concept <name> [--output-name <value>]
```

| Verb | Purpose |
|---|---|
| `data check` | Report which study-data inputs the manifest still needs. |
| `data custody` | List local import receipts for a run; use verify-custody to check current archive and evidence bytes. |
| `data verify-custody` | Verify a retained evidence archive and imported files against a local custody receipt; no network or cleanup. |
| `vectors compare` | Compare two vector artifacts and refuse below the cosine threshold. |
| `vectors backfill-norms` | Measure per-layer residual norms for an existing artifact into a new artifact, stamped with the current denominator convention (the opt-in migration for legacy unstamped artifacts). |
| `vectors mirror-poles` | Mint the opposite pole of a contrastive direction as a new artifact — every layer negated bit-exactly, under a required new concept name, with a negatedFrom stamp. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:swift-diagnostics END -->

#### Panels and seat casting

<!-- GENERATED:swift-panel BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-cli docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-cli panel list
steerlab-cli panel inspect <path>
steerlab-cli panel check <path-or-name>
steerlab-cli panel import <file> --file-sha256 <sha256>
steerlab-cli panel compile <path-or-name> [--casting <file.json>] --experiment <name> [--file-sha256 <sha256>] [--file-slug <slug>] [--manifest-sha256 <sha256>] [--max-tokens <n>] [--model <id>] [--seat <seat>=<agent-artifact-path>] [--temperature <t>]
```

| Verb | Purpose |
|---|---|
| `panel list` | List this workspace's panel scenarios. |
| `panel inspect` | Read a semantic panel and its exact external file digest. |
| `panel check` | Validate one panel scenario and report its advisories. |
| `panel import` | Publish reviewed semantic panel JSON as a new immutable input. |
| `panel compile` | Cast a semantic panel's seats and pin the compiled scenario into a draft study. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:swift-panel END -->

`artifacts` is the one family left off the agent path — no envelope, no strict
flag parsing, hand-maintained here:

```
steerlab-cli artifacts audit [--json]
```

`vectors compare` still accepts the historical `--json <path>` file form for
one release, with a deprecation warning; `--out <path>` is the replacement, and
a bare `--json` now means machine output.

**`data check`** — manifest-driven study-data readiness. Prints one line per
requirement, ordered blockers-first (`invalid`, `missing`, `partial`,
`present`, `optional`), then a summary. **Exits 65** when there is at least
one blocker (the audit's one scheduled human-mode migration, 2 → 65, landed
on both engines together); the exit code is the machine-readable half.

Since 2026-08-15 it also covers the **J-lens readout** (`jlensReadout`), from
the manifest alone — this engine never resolves or loads a lens, which stays
server-only by rule. Every state maps to something the researcher would
otherwise discover at the end of authoring, or after the run:

| state | meaning |
|---|---|
| `optional` | no readout declared — a run records nothing |
| `missing` | a pin absent (`lensID`, `lensSHA256`, `layers`, `configHash`, `tokenizerHash`), or no `modelRevision`/`dtype` — qualification is keyed by both |
| `invalid` | neither a watchlist nor a top-k width: the run completes looking armed and records nothing |
| `partial` | pinned, but `recordTokenIDs` is off — runs fine, and the run will not be exactly replayable afterwards |
| `present` | pinned and retaining ids. Freeze still needs a PASSING qualification, which only the server can produce |

The pin list is duplicated across the engines (they cannot import each other);
a test on each side asserts it, so a drifting copy cannot let the Mac call a
study ready for a freeze the server refuses. `experiment set-jlens-readout`
(§3.3) writes the block; on a study that pins its revision and dtype, with the
tokenizer hash, a qualification, and `--keep-tokens`, it reaches
`present`.

**`panel check`** — hard validation first (an invalid panel is unrunnable),
then advisories. Advisories do *not* block a run — they are the things that
make prompts quietly wrong, so fix them before measuring. Accepts a path, a
panel name, or a file name from `panel list`. The panel's own advisories are
free prose from `MultiAgentRunner.advisories`, so in `--json` they ride in
`result.panelAdvisories` rather than in the envelope's closed advisory
vocabulary.

**`panel compile`** — casts a **semantic** panel's seats and pins the compiled
scenario into a **draft** study, in one step (open-issues §18). It calls the
same `SeatCasting.compile` the app's Seats section and the design
instantiation table call, so a casting made here and one made in the app are
the same artifact:

```
steerlab-cli panel compile <path-or-name> --experiment <name> \
  [--seat <seat>=<agent-artifact-path>]… \
  [--model <id>] [--temperature <t>] [--max-tokens <n>] [--file-slug <slug>]
```

- **Seats are keyed by the scenario's agent `id`**, not its display name — a
  rename would otherwise silently re-cast the panel. Seats you do not name
  stay **baseline**, and an all-baseline casting is the control composition,
  not an absence. An id the panel does not have refuses **64** and prints the
  panel's actual seats.
- **`--seat`'s value is an agent artifact path** (`runs/model-variants/…/
  model-variant.json`). The occupant's hash is read from that file, exactly as
  the app's seat picker reads it. A path that is not there, or a file that does
  not decode as an agent artifact, refuses **65** under `missingPrerequisite`.
- **`--model` / `--temperature` / `--max-tokens` default from the target
  manifest** and, when given, are written to it before the compile. The
  manifest stays the one place those three are decided; a compiled scenario
  that disagreed with it would be a second answer to "what does this study
  run".
- **`--file-slug`** names the compiled file under `prompts/panels/compiled/`
  (default: the study's name). Existing files are never overwritten — a
  numeric suffix is appended — which is what makes a Latin-square batch of
  castings into sibling drafts safe to script.
- Writes **both** scenario pins (`multiAgentScenarioPath` + `…Hash`) and the
  semantic provenance pair (`multiAgentSemanticScenarioPath` + `…Hash`), and
  declares the study `studyKind: multiAgent` if it was not already — a panel
  scenario is read only by the multi-agent run path, so pinning one into a
  `modelOutput` study would look armed and measure nothing. The change is
  reported on the human line and as `result.studyKindDeclared`.
- **Frozen and complete studies refuse** (`statusImmutable`, exit 65 in
  `--json`) **before anything is compiled**, so a refusal never leaves an
  orphan casting behind. A **bound** (hand-authored, self-casting) panel
  refuses **64**: its casting lives in the file, other studies may pin it, and
  re-casting it here would rewrite an input under them.
- `result` carries `compiledPath`, `scenarioHash` (full, not elided), the
  resolved `seats[]` with each occupant's artifact path and hash, and the
  manifest fields as they now stand.

**`artifacts audit`** — reports legacy/ambiguous vector sidecars without
mutating any run directory. `--json` additionally writes
`runs/artifact-audit.json`.

**`vectors compare`** — the cross-engine parity harness; emits JSON
key-identical to `steerlab-server vectors compare`. `--threshold` defaults to
`VectorParity.defaultThreshold` = **0.98**; a non-numeric value errors.
`--json OUT` writes the report to a file *and* still prints it to stdout.

**Three outcomes, three exit codes (2026-08-18), identical on both engines.** A
CI script's whole job at this verb is telling a real parity failure from a
broken invocation, and until this landed it could not: could-not-compare was
exit 1 / `failed`-70 here and `refused`-65 in the server's envelope — the same
answers a crash and a genuine divergence give.

| Outcome | Human | `--json` | `error.code` |
|---|---:|---:|---|
| **pass** — min cosine ≥ threshold | 0 | 0 | — (`state: ready`) |
| **compared and diverged** — it ran and failed the threshold (the CI gate) | 1 | 65 | `parityThreshold` (also `error.gate`) |
| **could not compare** — an artifact or sidecar is missing/unreadable, or the two are not comparable at all | 2 | 66 | `notFound` |

Usage errors (a missing operand, a non-numeric `--threshold`) stay **64**.

Could-not-compare's `repairAction` names **both** operand paths and the shape
of an artifact (`<runDir>/<name>.safetensors` **plus** its
`<runDir>/<name>.json` sidecar, written by `experiment extract`), and its
`result.operandPaths` carries them machine-readably.

**Hidden-size mismatch is could-not-compare, not a failed comparison** — the
artifacts exist and are simply from different models, so the repair is "compare
two artifacts from the same model", not "re-extract". **Layer-count mismatch
stays a report**: those artifacts *are* comparable, the intersection is
compared, and `layerCountMismatch: true` says so.

**`vectors backfill-norms`** — measures per-layer residual norms for an
existing artifact (legacy / SAE import / reader-derived) on the pinned neutral
corpus and writes a **new** artifact into a fresh run directory; the source is
never modified. The reference is a base path with **no extension**
(`<runDir>/<name>`); a missing sidecar errors and says so. Path resolution:
absolute stays absolute, `runs/…` resolves against the workspace root, anything
else resolves under `runs/`. `--corpus` defaults to
`prompts/neutral/corpus.jsonl`. `--model` is a convenience for loading only —
the hard sidecar-vs-loaded-model guard still applies, because norms are a
per-model measurement. `--redenominate` additionally rewrites the norm units.

The new artifact is stamped `residualNormConvention: "perTextMean-v1"` — the
residual-norm DENOMINATOR CONVENTION for the rule this verb actually applies:
each corpus text contributes one number per layer, the mean norm over its own
reading window, and those are averaged with equal weight per text. (The sibling
string `wholeCorpusMean-v1` names the per-position rule, which reaches only the
neutral token bank; the two agree at single-position readings and part company
at pooled ones over variable-length texts.) This verb is the **opt-in
migration** onto
that convention: artifacts with no stamp are LEGACY and are never rewritten,
recomputed, or warned about, so an α that meant one dose yesterday means the
same dose today. Run this when you want a specific artifact's denominator
brought onto the stamped convention.

**`vectors mirror-poles`** — mints the **opposite pole** of a contrastive
direction as an artifact of its own. A CAA direction points from its negative
file's pole toward its positive file's pole (`mean(pos) − mean(neg)`), so a
researcher who wants to inject the other pole has otherwise only a negative α
— which every dose surface reads as "less of the concept" rather than "the
opposite concept", and which no artifact records. This verb writes the negation
down: every layer multiplied by −1 into a **new** artifact in a fresh run
directory; the source is never modified. Same reference resolution as
`backfill-norms`. No model is loaded and nothing is measured.

The negation is a **bit-exact IEEE sign-bit flip** on the stored floats, never
a decode/re-encode: `-0.0` round-trips as `-0.0`, and mirroring a mirror
returns the parent's `.safetensors` bytes byte-for-byte. Only the `layer_<i>`
tensors flip — a stored `neutral_mean_layer_<i>` is the residual stream's own
mean, an absolute activation statistic, and negating it would corrupt ablation
mean-centring.

**Only a PAIRED, source-concept-bearing contrast can be mirrored** — the CAA
family, `meanDifference` and `pairedDifferencePCA` (the recipe the refusal and
the manifest spell `lat`, per 0.9.3's rename: the label changed, the written
bytes never do). Those are the methods whose two poles ARE
two authored stimulus files, so swapping their roles is exactly what the
negation means and the swapped files are evidence a researcher can author. Every
other direction negates *generically*, with no method-specific evidence
semantics: a grand-mean direction's negation is "the population mean minus the
concept", a `designatedReference` direction's is "the reference corpus minus the
concept" — a different comparison, not the concept's opposite pole, and unpaired
besides — and `optvec` / `gemmaScopeSAE` / `repeReaderLAT` have no source
concept at all, so there are no stimulus files to swap. In every one of those
cases the `validation.jsonl` this verb would tell you to author is a file
`attach` pins as **explicitly absent**, treating one that appears later as
drift; the verb was promising a workflow attach forbids. An excluded method is
refused `unmirrorableMethod`/65, naming the method and pointing at the sign flip
that *is* available: a negative α in a study condition.

**`--concept <newName>` is required**, and it may not be the source's own name.
A mirrored pole under the same name would leave two artifacts with one concept
name pointing in opposite directions, and every selector, pin, and promotion
matcher addresses a direction by concept. `--output-name` names the file inside
the run directory (default: the mirrored concept name).

What the new sidecar says. Everything sign-invariant is preserved — including
`normsPerLayer` and the whole `residualNorm*` denominator family, because
‖−v‖ = ‖v‖, so a mirrored artifact's α in norm units means exactly the dose the
source's did — plus the model pins, reading position, rendering,
`coversModelDepth`, and the extraction-method and reader/SAE/OptVec provenance
blocks, which describe how the SOURCE direction was produced. Added:

```json
"negatedFrom": {
  "path": "<runDir>/<name>", "sha256TensorHash": "…",
  "sha256SidecarHash": "…", "concept": "<source concept>",
  "date": "2026-08-27T21:00:00Z"
},
"polesSwappedFromSource": true
```

`stimulusSetHash` is **preserved and qualified**: the mirrored concept's
stimuli are the same two files with the positive/negative roles swapped, so a
fresh hash would claim different bytes were read and the source's hash carried
silently would claim the same recipe — the hash travels, and
`polesSwappedFromSource` says what changed about its meaning. Exactly one field
is dropped: `recipeIdentityHash`, an identity claim about *these* bytes whose
canonical form includes the concept name and which promotion matches on.

**Attaching the minted mirror.** The stimulus hash is `sha256(positive ‖
negative)` and therefore order-sensitive, so the mirrored concept's own
directory — holding the parent's two files role-swapped — hashes to something
else entirely. `attach` reads the sidecar's `polesSwappedFromSource` and checks
the claim the sidecar actually makes: it hashes **this** concept's files in the
**source's** order and compares that to the inherited hash. Nothing is
loosened — a mirrored concept whose directory holds different bytes, or the
right bytes in the same order as the parent, still refuses. The manifest then
pins the mirrored concept's OWN hash as the live `stimulusSetHash` (what every
later `verify` recomputes) with the linkage beside it in the artifact pin:

```json
"vectorArtifact": {
  "…": "…",
  "polesSwappedFromSource": true,
  "sourceStimulusSetHash": "<the parent concept's hash>"
}
```

`verify` re-proves **both**: the concept's own hash against
`prompts/concepts/<newName>/`, and the swap itself, by re-deriving the
source-order hash from those same files. Validation pins the **mirrored**
concept's own `validation.jsonl` under the ordinary source-concept rules — the
inverted rows the success message tells you to author.

**Downstream, the inherited hash is the identity.** Every run's materialized
copy of the pinned bytes stamps what the artifact stamps — the parent's
`stimulusSetHash`, still qualified by `polesSwappedFromSource` and
`negatedFrom`, which travel through materialization — and the recipe identity
a mirrored pin demands (`recipeIdentityHash`, what `promote` matches
artifacts on) is therefore the pin's `sourceStimulusSetHash`, not the
concept's own directory hash. The own hash remains the live pin `verify`
recomputes; the inherited hash is what the bytes claim. Both engines derive
the identity the same way, so a mirrored concept promotes exactly like any
other pinned concept.

The proof that the swapped files are the right evidence rather than a
bookkeeping convention: CAA's mean difference is antisymmetric under a file
swap, so extracting freshly from the mirrored concept's directory reproduces the
minted bytes exactly. The mirror and the "just re-extract from the swapped
files" workaround are the same vector.

Refusals: a missing source is `notFound`/66; `--concept` missing or equal to
the source's is `usage`/64 *with the reason*; a destination that already holds
that artifact is `artifactExists`/65 (mirroring never replaces); and mirroring
a mirror back to its own parent concept is `doubleMirror`/65, naming the
original.

**Validation is not minted.** A mirrored concept has no `validation.jsonl`, and
this verb writes nothing into `prompts/concepts/` — an engine that invented
held-out evidence would be manufacturing the thing the validate gate exists to
demand. Because mirroring is now restricted to the methods whose attach ACCEPTS
a validation file, the message below only ever appears where authoring one is a
workflow that works. The success message names the file to author:

> to validate the mirrored pole, author
> `prompts/concepts/<newName>/validation.jsonl` — the source concept's rows
> with every `expresses` label inverted are the natural starting point

### 3.8 Remote (cluster client)

<!-- GENERATED:swift-remote BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-cli docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-cli remote science-stage <server-archive-path> --sha256 <hex> [--site <id>] [--url <server>]
steerlab-cli remote lens-push <lensID> [--adopt <path-on-the-site>] [--site <id>] [--url <server>]
steerlab-cli remote lens-status <lensID> [--site <id>] [--url <server>]
steerlab-cli remote science-export <job-id> [--site <id>] [--url <server>]
steerlab-cli remote science-fetch <job-id> [--site <id>] [--url <server>]
steerlab-cli remote science-call <operation> --action <value> --request <value> [--site <id>] [--url <server>]
steerlab-cli remote cleanup-plan <job-id> --receipt-sha256 <value> [--site <id>] [--url <server>]
steerlab-cli remote cleanup-apply <job-id> --confirm-removal --plan-sha256 <value> --receipt-sha256 <value> [--site <id>] [--url <server>]
steerlab-cli remote science-plan <request.json> [--gpu-type <type>] [--site <id>] [--url <server>] [--walltime <hh:mm:ss>]
steerlab-cli remote science-submit <request.json> [--gpu-type <type>] --plan-sha256 <value> [--site <id>] [--url <server>] [--walltime <hh:mm:ss>]
steerlab-cli remote recovery <job-id> [--site <id>] [--url <server>]
steerlab-cli remote recover <job-id> --confirm-owner-exited --reason <text> --review-token <value> [--site <id>] [--url <server>]
steerlab-cli remote reconcile [--site <id>] [--url <server>]
steerlab-cli remote model-plan <modelID> [--revision <commit>] [--site <id>] [--url <server>]
steerlab-cli remote model-install <modelID> --plan-sha256 <value> [--revision <commit>] [--site <id>] [--url <server>]
steerlab-cli remote model-status <job-id> [--site <id>] [--url <server>]
steerlab-cli remote model-cancel <job-id> [--site <id>] [--url <server>]
steerlab-cli remote capabilities [--site <id>] [--token <token>] [--url <server>]
steerlab-cli remote package <experiment> [--site <id>] [--token <token>] [--url <server>]
steerlab-cli remote upload <bundle> [--site <id>] [--token <token>] [--url <server>]
steerlab-cli remote submit-bundle <server-bundle-path> [--bundle <server-path>] [--dry-run] [--executor <local|slurm>] [--gres <spec>] [--parallel <n>] [--reread-choices] [--sample-per-condition <n>] [--sample-seed <hex-or-int>] [--site <id>] [--source <run-dir>] [--token <token>] [--url <server>] --verb <verb> [--walltime <hh:mm:ss>]
steerlab-cli remote jobs [--site <id>] [--token <token>] [--url <server>]
steerlab-cli remote status <job-id> [--site <id>] [--token <token>] [--url <server>]
steerlab-cli remote logs <job-id> [--site <id>] [--tail <n>] [--token <token>] [--url <server>]
steerlab-cli remote cancel <job-id> [--site <id>] [--token <token>] [--url <server>]
steerlab-cli remote resubmit <job-id> [--retry-refused-walltime] [--site <id>] [--token <token>] [--url <server>] [--walltime <hh:mm:ss>]
steerlab-cli remote merge <job-id> [--accept-mixed-environment] [--review <review>] [--site <id>] [--token <token>] [--url <server>]
steerlab-cli remote fetch <artifact-path> [--out <dir>] [--path <server-path>] [--site <id>] [--token <token>] [--url <server>]
steerlab-cli remote import <server-evidence-path> [--out <dir>] [--path <server-path>] [--sha256 <hex>] [--site <id>] [--token <token>] [--url <server>]
steerlab-cli remote import-chain <pipeline-run-id-or-experiment> [--site <id>] [--token <token>] [--url <server>]
steerlab-cli remote variants [--site <id>] [--token <token>] [--url <server>]
steerlab-cli remote chat [--hash <sha256>] [--max-tokens <n>] --prompt <text> [--prompt-mode <mode>] [--site <id>] [--strip] [--system <text>] [--temperature <t>] [--token <token>] [--url <server>] --variant <server-path>
```

| Verb | Purpose |
|---|---|
| `remote science-stage` | Stage a verified diagnostic execution copy without editing workbench sources. |
| `remote lens-push` | Send a workspace lens to the site's lens library once, in parts that follow its layers, each checked, and register its record there. Sends only what the site lacks, so it can be run again after an interruption. With --adopt, the site checks and keeps a copy already on it, and nothing is uploaded. |
| `remote lens-status` | Report whether the site's lens library holds a workspace lens and whether the site has its record. Reads only. |
| `remote science-export` | Package completed diagnostic output and return its hash for permitted transfer. |
| `remote science-fetch` | Download and verify diagnostic evidence into the captured workspace, retaining local custody. |
| `remote science-call` | Call a catalogued scientific HTTP action with its existing authority and gates. |
| `remote cleanup-plan` | Reverify local custody and review bounded diagnostic output removal. |
| `remote cleanup-apply` | Reverify custody and apply exactly the reviewed cleanup with explicit confirmation. |
| `remote science-plan` | Review staged battery or stability inputs and runner resources. |
| `remote science-submit` | Submit the exact reviewed standalone diagnostic; reconnect using remote jobs and logs. |
| `remote recovery` | Inspect controller ownership evidence and its external review token. |
| `remote recover` | Attest that the recorded owner exited and request gated recovery. |
| `remote reconcile` | Fold all known child records and run the existing merge pass on this endpoint. |
| `remote model-plan` | Inspect the selected server cache, installation policy and plan digest without downloading or loading weights. |
| `remote model-install` | Start one durable installation on the reviewed server and return its job ID. |
| `remote model-status` | Observe the exact model-install job and terminal outcome. |
| `remote model-cancel` | Request cancellation of the exact model-install job, preserving partial cache files. |
| `remote capabilities` | Report the paired server's capability snapshot. |
| `remote package` | Build a hash-pinned run bundle locally and print its path. |
| `remote upload` | Upload a run bundle to the server. |
| `remote submit-bundle` | Submit an uploaded bundle as a server job. |
| `remote jobs` | List the server's jobs. |
| `remote status` | Report one job's scheduler view, records written so far, and how it ended, then exit; a split run reports each part. |
| `remote logs` | Stream one job's log; with --tail N, print its last N lines and those of its own scheduler output, then exit. |
| `remote cancel` | Request cancellation of one job. |
| `remote resubmit` | Resume a checkpointed or cancelled job: the server re-submits the job's own rendered sbatch script byte-for-byte, optionally under a longer walltime. |
| `remote merge` | Review a split run's merge that is held because its shards did not all run under one environment: what differs and which conditions each shard ran. Nothing is sent without --accept-mixed-environment; with it, the engine merges the kept shards and records the difference and the acceptance in the run. |
| `remote fetch` | Download one server artifact without importing it. |
| `remote import` | Download, hash-verify, and import an evidence bundle into runs/. |
| `remote import-chain` | Import a whole pipeline chain, verifying existing evidence without overwriting it. |
| `remote variants` | List the server's variant artifacts. |
| `remote chat` | Generate one completion through a server-resident variant. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:swift-remote END -->

Two ways to name the server, **mutually exclusive** (passing both is a usage
error, exit 64 — silently preferring one would let a typo look like a working
connection to the wrong server):

- **`--site <id>` — the managed path.** Resolves the endpoint from the shared
  site registry and reads the bearer token from the Keychain internally, so
  neither the ephemeral local port nor the token ever appears in argv, shell
  history, or an agent's context. Stderr gets one presence-and-provenance line
  (`remote: Example Cluster (example-cluster) at http://127.0.0.1:8718, token
  from keychain`) and never the value. Requires the site to be connected — see the
  refusals below.
- **`--url` / `--token` — the compatibility path**, for unmanaged servers.
  `--url` defaults to **`http://127.0.0.1:8080`** (the port both `serve`
  verbs bind; it was 8000 until 2026-08-18); `--token` falls back to
  `STEERLAB_AUTH_TOKEN`. Still supported, not the recommended path: an argv
  token is readable by every other process on a shared node.

`--site` accepts a site **id** or a unique display name. Its refusals (exit
**13**, retryable) each name the exact repair command:

| Refusal | When |
|---|---|
| `no endpoint has been registered for it yet` | the site has never reached `connected` |
| `the forward on 127.0.0.1:<p> is stale (…)` | the endpoint is remembered but nothing is listening — checked *before* the request, rather than timing out against a dead port |
| `127.0.0.1:<p> is held by something else` | local-port collision |
| `no bearer token for it is in the Keychain` | connected, but never authenticated |

All four repair with
`steerlab-cli cluster ensure --site <id> --target connected`. An unknown site
id fails with the stable code `unknownSite`.

| Verb | Notes |
|---|---|
| `capabilities` | Server capability snapshot. |
| `package` | Builds a hash-pinned run bundle locally; prints its path. |
| `upload` | Uploads a bundle. |
| `submit-bundle` | **`--verb` is required**. The request waits up to an hour for the server's answer, which comes only after it has measured every task prompt; a submission that was sent and never answered is `submitOutcomeUnknown` (`pending`, exit 12), never a failure, with the repair to look with `remote jobs` (`result.repeatIsSafe` says whether this server answers the same command with the same flags with the job the first request created, `cluster.submissionKey`; the key is derived from what the staged study contains and every flag, never its packaging time, and a command from the other client is a different request). A success answer this client cannot read is unknown too; a request whose connection was never made (refused, or timed out before it connected, as the request's network timings show) is an ordinary failure. An `alreadySubmitted` answer says so, with a split run's held parts as they are now (`result.alreadySubmitted`, `changed: false`). Without `--executor`, a verb that loads a model gets the server's own executor (`capabilities.profile.executor`: `slurm` on a cluster, `local` on a workstation), and `analyze` and `verify`, which load none, get `local` (the controller). Until 2026-10-20 the default was always `local`, which ran model verbs inside a cluster controller's CPU allocation. `--executor local` for a model verb on a Slurm server warns on stderr. When the server's executor cannot be read, the verb refuses and says to pass `--executor`. The envelope echoes `result.executorSource`: `flag`, `serverProfile`, `loadsNoModel`, or `fallback` (the server declares none). Empty resource values are dropped. `--parallel <n>` fans a Slurm run out across N GPU jobs — see below. `--sample-per-condition <n> --sample-seed <s>` submit a seeded subsample coding (`--verb evaluate` only, both or neither; §3.5), echoed at `result.samplePerConditionRequested` / `result.sampleSeedRequested`. |
| `jobs` | Job list as JSON. |
| `status` | `GET /api/jobs/{id}/status` (capability `cluster.jobStatus`): one read that returns. `result.response.scheduler` is the scheduler's view in fixed fields, read through the site's configured `sacct`/`squeue` names — for a waiting job its `reason` and `expectedStartAt`; for a running or ended one `startedAt`, `nodeList`, `elapsed`, `timeLimit`, `walltimeRemainingSeconds`, `endedAt`, `exitCode`. `progress` counts records written the way a resume counts them (`recordsWritten`, `lastRecordAt`) out of `recordsExpected`, exact from a shard's stamp (`shardStamp`) or the submission's planning figure (`preflightEstimate`). `schedulerOutcome` is the scheduler's own word for an ending or interruption that came from outside the job's code (`TIMEOUT`, `OUT_OF_MEMORY`, `PREEMPTED`, `NODE_FAIL`, `CANCELLED` — by a person, SteerLab, or an administrator — `BOOT_FAIL`, `DEADLINE`), beside the unchanged `status` and never on a success; `schedulerOutcomeNote` says it as "The scheduler recorded …", names a cancel SteerLab asked for, and does not call a requeued job ended. `deathDetail` is the scheduler's sentence for a job that ended, from the same accounting row. A split run's parent answers each part under `shards`, asked about at once; the read answers within about 30 seconds, and a part the scheduler did not answer for in time carries `scheduler.timedOut`. A part SteerLab holds because the cluster's job limit is reached (issue #12) reads `pending` with `held` (`reason` `clusterJobLimit`, `since`, the scheduler's `schedulerMessage`) and `heldNote` ("held by SteerLab: the cluster's job limit is reached; it is submitted when a slot frees"), has no scheduler view yet, and the parent's `notes` count the held parts. CONFIGURING reads as starting (its start is real); SUSPENDED shows no remaining time. Only jobs in the server's store: an unknown id is `notFound`/66, an id that could name anything but a job is `usage`/64 before any request, and an engine without the read is `jobStatusUnsupported`/65. |
| `logs` | Streams the job log until the job ends. With `--json` the lines still go to stderr as they arrive, and the envelope that follows the stream carries them (0.9.25): `result.lines` is the last lines streamed, at most 1000, `result.lineCount` is how many arrived in all, and `result.truncated` says whether earlier ones were let go. Before 0.9.25 the envelope held the job id and none of the log. When the stream fails partway, the answer is the error, and it does not carry the lines already printed. `--tail N` (1–1000) instead prints the last N controller lines and the tails of the job's own `slurm-<id>.out` and `.err` (each read from at most 256 KiB at the end of the file; a missing file says so) and exits — `GET /api/jobs/{id}/log-tail`, capability `cluster.jobLogTail`, same refusals as `status`. `--tail` is the read for an agent: the stream returns only when the job ends. |
| `cancel` | Prints `cancel requested`. |
| `fetch` | `--out` defaults to `.`. |
| `import` | Default `--out .steerlab-downloads`. Verifies the hash, imports into local `runs/`, and runs the model-revision adoption reconciliation. |
| `import-chain` | Whole-chain import: the pipeline ledger dir plus every `stageResults` run dir, each packaged on the server (`POST /api/bundles/evidence`), downloaded, hash-verified, and imported with **verified reuse** — see below. Exit 1 only if a directory actually FAILED. |
| `variants` | Server-side variant list. |
| `chat` | `--max-tokens` 512, `--prompt-mode` `chatAssistant`; `--variant` and `--prompt` are both required. The reply is printed as it streams, and with `--json` the envelope carries it whole as `result.completion` (0.9.25; before it the envelope named the variant and not what it said). When the stream fails partway, the answer is the error, and it does not carry the text already printed. |

**`submit-bundle --parallel <n>` — the multi-GPU fan-out, headless** (2026-08-28;
the client and server have shared it since 2026-07-22, and until now only the
app's stepper could reach it). The value is encoded onto the submission body
by one rule, unchanged from the app's: sent **only when `n > 1`, the executor
is `slurm`, and the verb shards** (`run`, or a `pipeline` whose declared chain
starts with `run` — the server rules on the chain and the client encodes for
both). The mechanics of what the server then does, and who merges the
partials, are §5.3.

The envelope echoes what actually went on the wire, so a suppressed request
never looks honored:

| Key | Value |
|---|---|
| `parallelJobsRequested` | the number you typed |
| `parallelJobsEncoded` | the number sent, or `null` |
| `parallelJobsSuppressedBecause` | `null` when encoded; otherwise the **first** clause of the rule that would have to change |

The three suppression sentences are the guard's own clauses, in its order:
`one job requested — sharding starts at 2`; `executor '<x>' — only Slurm
submissions shard across GPU jobs`; and `the '<verb>' verb does not shard —
only 'run' (and a run-first pipeline) has an independent per-record record
set`. A suppressed request `> 1` also prints `warning: --parallel <n> not sent
— <reason>` on stderr, because a headless caller who types `--parallel 8` at a
`local` executor otherwise gets a perfectly ordinary single-job submission
back with nothing said. A non-positive or non-integer value exits `64`
(`--parallel must be a positive integer, not '<raw>'`).

**Two operational disciplines the flag's own help carries, because both have
cost real GPU time.** First, **read what the submit says about its parts.**
When the cluster's job limit is reached part-way through a fan-out, the parts
already accepted keep running and the rest are held by SteerLab: the submit
exits 0 with `shardsHeld` in the response (`count`, `partCount`, `jobIDs`,
`message`) and prints the message as a `note:` on stderr; the running
controller submits each held part, in order, when a slot frees, and while it
is not running they wait. `remote status <parent>` shows each held part as
`pending`, with "held by SteerLab: the cluster's job limit is reached; it is
submitted when a slot frees". A part refused for any other reason cancels the
parts already submitted, fails the parent, and the submit exits nonzero with
the scheduler's own words; an engine older than this answered that as a
success, so against one, read `steerlab-cli remote jobs` after submitting.
Second, **stagger submissions at a site that caps queued jobs**: K shards are
K independent sbatch submissions by design (§5.3), so a fan-out at a site
with a per-user submit limit has its later shards held while the earlier
ones run, and they wait for slots other work also needs. Site profiles carry
`maxParallelGPUJobs` for exactly this, and the
field's own help names how to find the real limit
(`sacctmgr show qos format=Name,MaxTRESPerUser`); with none declared the app's
stepper caps at **16**.

`remote import` is the path that runs revision adoption; a raw `fetch` does
not. That reconciliation exists because a server-auto-pinned revision otherwise
made the local `analyze` refuse on an epoch difference the researcher never
authored.

**`import-chain` semantics** (2026-08-12):

- **Resolution.** A pipeline **run id** imports that chain as-is (a parked
  chain's completed stages are importable). An **experiment name** resolves to
  the NEWEST **completed** pipeline run via the server's pipeline listing +
  `pipeline.json` disposition — the ledger rule: never pick by name or
  timestamp among siblings, completed disposition only. When no sibling is
  completed, the verb refuses and names every candidate with its state.
- **Verified reuse.** Every declared evidence file must match before an existing
  local run can be reused. Missing or differing files are a failure; the importer
  never overwrites them. Re-running after a partial import verifies existing
  evidence and imports absent runs.
- **Embedded stages.** The pipeline bundle imports first and may carry its stage
  directories. Each declared stage still reaches content verification; its name
  alone does not prove that the evidence is safely local.
- **Failure records.** The server's structured skip for a ledger-only failure
  record (`POST /api/bundles/evidence`, 2026-08-11) surfaces as a per-row
  *note* (`skipped — failure record: …`), never an error.
- **Adoption.** `EvidenceRevisionAdoption` runs for every imported directory,
  exactly like `remote import`.
- Output is a per-directory summary (imported /
  skipped-failure-record / FAILED) plus a totals line, derived from run ids
  and outcomes only — never the endpoint, token, or server paths.

A Swift import retains the exact evidence archive and publishes a separate local
custody receipt. `remote import --json` reports its digest; use
`steerlab-cli data verify-custody <receipt-sha256> --json` to recheck the retained
archive and expanded files without contacting a server. This proves possession
of bytes, not scientific validity or cleanup authorization. See
[Local evidence custody](EVIDENCE-CUSTODY.md) for the contract and current limits.

### Local agent library (`agent`)

<!-- GENERATED:swift-agent BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-cli docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-cli agent list
steerlab-cli agent inspect <path>
steerlab-cli agent create <name> [--adapter <value>] [--adapter-sha256 <value>] [--band-width <k>] [--centering <value>] [--layer <value>] [--mode <value>] --model <id> [--prompt-mode <mode>] [--reason <text>] [--reasoning-effort <value>] [--review-sha256 <sha256>] --revision <commit> [--strength <value>] [--system-prompt-file <value>] [--vector <value>] [--vector-sha256 <value>]
steerlab-cli agent delete <path> [--artifact-sha256 <sha256>] [--yes]
```

| Verb | Purpose |
|---|---|
| `agent list` | List discoverable local agent artifacts and their file digests. |
| `agent inspect` | Inspect a workspace agent artifact before attachment. |
| `agent create` | Preview an agent made by hand: a base model at a pinned revision, at most one adapter, vectors at the layers and strengths you choose (a steering strength is in residual-norm units, an ablation's is the fraction removed), a thinking level, a system prompt, and a prompt mode. Repeat with --review-sha256 to write it into the agent library with a record of how it was made. The study that casts the agent sets its temperature. |
| `agent delete` | Preview deleting an agent no study uses; repeat with its reviewed --artifact-sha256 and --yes to move it into a .trash folder. Refused while any study uses it. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:swift-agent END -->

Use the artifact digest from inspection and the study digest from `experiment
manifest` with `experiment attach-agent`. Both are external write preconditions;
the service computes and records the actual artifact pin. Frozen studies refuse.

### Study design library (`design`)

Study packs create drafts from reviewed authored input. They are distinct from
execution bundles: an export names vector/model dependencies separately.

<!-- GENERATED:swift-pack BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-cli docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-cli pack preview <file>
steerlab-cli pack apply <file> --review-sha256 <sha256>
steerlab-cli pack export <study>
```

| Verb | Purpose |
|---|---|
| `pack preview` | Preview a study pack and its file plan without writing; returns reviewSHA256. |
| `pack apply` | Create a draft from the reviewed pack, pin inputs and report remaining verification issues. |
| `pack export` | Export a study pack with text inputs and an explicit list of external artifact dependencies. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:swift-pack END -->

<!-- GENERATED:swift-design BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-cli docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-cli design expand <name> --casting <file.json> --file-sha256 <sha256> --mode <value>
steerlab-cli design list
steerlab-cli design inspect <name>
steerlab-cli design describe <name> --description <text> --file-sha256 <sha256>
steerlab-cli design instantiate <name> --casting <file.json> --file-sha256 <sha256> [--study-name <name>]
steerlab-cli design batch <name> --file-sha256 <sha256> --rows <batch.json>
steerlab-cli design save <study> [--description <text>] --manifest-sha256 <sha256> [--name <name>]
steerlab-cli design update <name> --file-sha256 <sha256> --manifest-sha256 <sha256> --study <name>
steerlab-cli design rename <name> <new-name> [--file-sha256 <sha256>] [--yes]
steerlab-cli design delete <name> [--file-sha256 <sha256>] [--yes]
```

| Verb | Purpose |
|---|---|
| `design expand` | Preview distinct panel castings as reviewable batch rows without creating studies. |
| `design list` | List the workspace's designs and report unreadable entries. |
| `design inspect` | Read a design and its external file digest for reviewed edits. |
| `design describe` | Save a design description against the reviewed file version. |
| `design instantiate` | Create a draft from a reviewed design and explicit casting JSON file. |
| `design batch` | Create one draft per reviewed casting row, reporting every success and refusal without submitting. |
| `design save` | Save a reusable design from a reviewed study, reusing an unchanged lineage match. |
| `design update` | Replace a design's scientific settings from a reviewed source study with matching lineage. |
| `design rename` | Preview renaming a template; repeat with its reviewed --file-sha256 and --yes to rename it. Studies created from it are unchanged. |
| `design delete` | Preview deleting a template; repeat with its reviewed --file-sha256 and --yes to move it into templates/.trash-<time>/. Studies created from it are unchanged. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:swift-design END -->

Design inspection returns `result.document`, `designFileSHA256` and the scientific
`contentHash`. Use the file digest as the description-write precondition; it is
separate from the content hash. This surface currently lists/inspects designs and
edits descriptions. Creation, instantiation, rename and broader edits remain
migration work. See [reviewed design authorship](DRAFT-AUTHORING-PRECONDITIONS.md).

### Playground (`playground`)

The `playground` family is the app's playground from the command line: start a
GPU session, load a model, steer it, and converse. **It is exploratory.** A
playground transcript is not a study's evidence, no analysis command reads one,
and every answer the family gives says so (`result.exploratory` is `true`): an
answer that succeeds, a refusal, a help page, and a command that could not be
read. To carry a setting into a study, create an agent with the vector, layer, and strength the
transcript records (`agent create`), and use the study lifecycle.

<!-- GENERATED:swift-playground BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-cli docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-cli playground start [--allow-gpu-session] [--cpus <n>] [--gres <spec>] [--idle-minutes <n>] [--local] [--memory <size>] [--partition <partition>] [--site <id>] [--url <server>] [--walltime <hh:mm:ss>]
steerlab-cli playground status [--local] [--site <id>] [--url <server>]
steerlab-cli playground stop [--local] [--site <id>] [--url <server>]
steerlab-cli playground load <model> [--allow-download] [--dtype <dtype>] [--local] [--revision <commit>] [--site <id>] [--url <server>]
steerlab-cli playground unload [<model>] [--local] [--site <id>] [--url <server>]
steerlab-cli playground say [--agent <name>] [--band-width <k>] [--centering <neutralMean|none>] [--continue] [--layer <n|all>] [--local] [--max-tokens <n>] [--mode <add|ablate>] [--model <id>] [--prompt-mode <chatAssistant|rawCompletion>] [--revision <commit>] [--site <id>] [--strength <s>] [--system <text>] [--temperature <t>] [--text <text>] [--text-file <file>] [--thinking] --transcript <name> [--url <server>] [--vector <artifact>]
steerlab-cli playground seed [--model <id>] --role <user|assistant> [--text <text>] [--text-file <file>] --transcript <name>
steerlab-cli playground edit [--text <text>] [--text-file <file>] --transcript <name> --turn <n>
steerlab-cli playground branch --from <n> --to <name> --transcript <name>
steerlab-cli playground show --transcript <name>
```

| Verb | Purpose |
|---|---|
| `playground start` | Report the engine a playground will use. On a cluster, start a GPU session for it; a session spends allocation, so it starts only with --allow-gpu-session. |
| `playground status` | Say whether the GPU session is queued, starting, or ready, how long it may still sit idle, and which models are loaded. |
| `playground stop` | End the GPU session. On an engine with no sessions, unload its models and leave it running. |
| `playground load` | Load a model for the playground. A model that cannot fit the session's GPU is refused first, and a load that would download the model, or that may, runs only with --allow-download. |
| `playground unload` | Unload one model, or every idle model when none is named. |
| `playground say` | Generate one turn with a model that is already loaded, and record it in a transcript: with --text, answer a new user turn; with --continue, continue the last assistant turn from where it stops. Steer with a stored agent, with cells given by hand, or not at all. It never loads a model. Exploratory; strengths are free. |
| `playground seed` | Add a turn to a transcript without generating. An assistant turn added this way is marked seeded. |
| `playground edit` | Change a turn's text. The turn is marked edited, and a generated turn keeps its first version. |
| `playground branch` | Write a new transcript that ends at a turn of this one and names where it came from. The original is never changed. |
| `playground show` | Print a transcript's turns with their numbers and marks, and check every turn against its digest. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:swift-playground END -->

**Which engine.** Every verb that talks to an engine takes exactly one of
`--site <id>` (a saved cluster site), `--local` (the Python engine on this
Mac), or `--url <server>` (any other workbench engine). The verbs are the same
on all three. A cluster needs a GPU session before a model can load, and a
workstation's engine loads a model directly, so `playground start` on a
workstation reports that there is nothing to start. `--local` finds the engine
the app started for the workspace and never starts one. The workspace's record
of that engine names a port, and a record can outlive its engine, so `--local`
first asks what answers there which workspace it serves. An engine that serves
another workspace, one that asks for a token (the engine the app starts does
not), or nothing that answers, is `notFound` (exit `66`,
`localEngineNotRunning`). A token is never typed on the command line: `--site`
reads the site's stored token, and `--url` reads the Keychain item saved for
that address, else `STEERLAB_AUTH_TOKEN`.

**What needs a person's approval.** A GPU session spends allocation, so
`playground start` starts one only with `--allow-gpu-session`. A model that is
not in the engine's cache is downloaded only with `--allow-download`. Without
the flag the engine is told to load from its cache alone (`allowDownload:
false`), so a model that is not whole there is refused with nothing fetched,
whatever the engine said of its cache beforehand. An engine that cannot say
what is in its cache, or that cannot be told to load without downloading (an
engine from before 0.9.25, or a GPU session whose worker is one), needs the
flag for every load. Without the flag each answers `needsApproval` (exit `11`)
and names the flag. The repair is the command that was refused with the flag
added: it repeats the GPU, partition, time, memory, processors, and idle time
of a `playground start`, and the revision and precision of a `playground
load`.

**Loading.** `playground load <model>` loads one model. `--dtype` takes `auto`
(the default), `bfloat16`, `float16`, or `float32`, or the short forms `bf16`,
`fp16`, and `fp32`. A model that is already loaded is not loaded again, and
the answer says which precision it runs in. Asking for a precision that no
loaded copy of the model runs in is refused (`loadedWithAnotherDtype`): unload
the model first. With `--revision`, only a copy at that revision counts as
loaded, and a revision the engine does not hold is the engine's to load beside
the first. On a cluster, `playground unload` with no session reports that there is
nothing to unload.

**A turn needs a loaded model.** `playground say` never loads a model. It
sends every turn marked "a loaded model only", and the engine refuses a turn
whose model is not loaded, or is loaded at another revision than `--revision`
names (`modelNotLoaded`, exit `65`; the repair is `playground load`). An
engine that cannot be told so would load the model inside the request, and
download what is not in its cache, so `playground say` refuses such an engine
before anything is sent (`engineLacksRequireLoaded`). The engine announces
the ability as `chat.requireLoaded` in its capabilities, from this release on:
an older engine has to be updated before `playground say` works with it.

On a cluster the controller announces the ability, and the GPU session's
worker is the one that keeps it. A session that started before the site's
engine was updated has a worker that cannot, so the controller does not send
it the turn (`sessionLacksRequireLoaded`, exit `65`). A new session runs the
engine the site has now. Ending the old one ends it for everything that uses
it, the Mac app included, and starting another spends allocation, so the
repair is for the researcher to approve: `playground stop`, `playground start
--allow-gpu-session`, and `playground load` again. An engine that keeps the rule names the
loaded copy that wrote each turn. One that announces the ability and names
none did not keep to it, so the turn is not recorded
(`engineDidNotNameTheModel`, exit `70`, with the text in `result.text`).

**Waiting.** A session that is queued or starting answers `pending` (exit
`12`); run `playground status` until it reports the session ready. A session
that is still ending also answers `pending` to `playground start`
(`sessionEnding`), whether `start` finds it before it asks or the cluster
names it in answer to the request: a new one starts once it is gone. A session whose state
the controller cannot read answers `degraded` (exit `13`), and `playground
stop` does not end such a session.

**When the engine says no.** A request the engine turns down answers
`refused` (exit `65`, `engineRefused`) with the engine's own sentence, and an
engine that breaks answers `failed` (exit `70`). The engine says which it is,
before the answer begins or inside it. It turns down a vector with no stored
neutral mean or no residual norm at a layer, a turn order the model's template
does not take, a conversation that no longer fits the model's context window,
and a strength high enough that the model's output is no longer numbers (its
sentence says to lower the strength). A model unloaded after the turn was
accepted answers `modelNotLoaded`, as one that was never loaded does. Running
out of memory is a failure. An answer that stops before it is complete is
`failed` (`streamInterrupted`) and reports what arrived as `partialText`. In
each case the transcript is left as it was.

**Steering.** `playground say` steers in one of two ways, or not at all:

- `--agent <name>` sends a stored agent by its path and content hash.
- `--vector <artifact> --layer <n> --strength <s>` is one cell given by hand;
  repeat the group for another cell. The vector is one the engine holds, named
  by its path there (`runs/<run>/<name>`) or by its concept when only one
  artifact of the answering model has that name. A vector steers only the
  model it was extracted from (`vectorFromAnotherModel`). A strength is in
  residual-norm units: the fraction of
  the residual stream's norm at that layer. There is no cap, and a negative
  strength steers away. `--mode ablate` removes the direction instead: the
  strength is then the fraction removed, `--layer <n>` ablates at that layer
  only, `--layer all` at every layer, and `--centering neutralMean` centers the
  direction on the vector's stored neutral mean. `--band-width <k>` spreads an
  added vector over `k` layers: its own and the same number on each side, so
  `k` is odd. Every layer the band reaches needs a recorded residual norm.

`--revision`, `--thinking`, and `--band-width` do not apply with `--agent`,
which carries its own. `--prompt-mode` is `chatAssistant` or `rawCompletion`.
What the command and the transcript decide on their own (the transcript's
name, the flags that go together, the numbers, a turn to answer) is checked
before `say` looks for an engine, so a turn that cannot be asked for is
refused the same way whether or not an engine is running.

Strengths are free here because the playground is where a strength is found.
The rule against raising a strength without approval is for studies.

**Transcripts.** `--transcript <name>` names a file in the workspace's
`playground/` folder, and a transcript is never written anywhere else. A name,
or a full path, is judged by where it leads once every link is followed: a
link inside the folder that points out of it is refused
(`transcriptOutsidePlayground`), and so is every name where `playground`
itself is a link that leads somewhere else.
`playground say` adds the turn in `--text` (or `--text-file`), generates the
answer, prints it as it arrives, and records both. Each generated turn records
the model, the engine, the steering, the sampling settings, and a digest of
the turns the model saw. One model can be loaded more than once, so the
revision, precision, and device recorded are those of the copy the engine says
answered. The engine recorded under `engine` is the one that answered at the
address when the turn was asked for, with the commit on its disk at that
moment (`buildCommit`): on a cluster that is the controller, and a deploy
moves the commit on disk under a process that is still running. The process
that wrote the turn names itself when the turn is done, with the build it
started from, and is recorded as `engine.generatedBy` (on a cluster, the GPU
session's worker). `sampling.reasoningEffort` is the reasoning effort the
engine says the turn was rendered at: an agent's own level, as the model's
template reads it, or, for a turn rendered in raw completion
(`sampling.promptMode`), `on` or `off`, because a raw completion can only
switch thinking on or off. An engine from before 0.9.25 says neither, and the record
then leaves both out. `--temperature` defaults to `0`. A turn sampled above `0` says that
it cannot be generated again exactly, because the engine's route takes no
seed.

The engine shows the model each turn without the whitespace at its two ends,
and leaves an empty turn out. A transcript holds what the model saw: a turn a
person writes is stored without that whitespace, and a model that writes
nothing writes no turn. Such an answer exits `0` with `result.emptyAnswer`,
and the transcript is unchanged. If the answer arrives and the file cannot be
written, the answer is `failed` (`transcriptNotSaved`) and carries the text in
`result.text`. `seed`, `edit`, and `branch` answer a file they cannot write
with the same code, and say what was not done.

**Two commands on one transcript.** Each verb reads the whole transcript,
changes its copy, and writes the whole copy back, and `say` waits on the
model between the two. A verb writes only over the file it read. Where
another command has written the transcript since (an edit made while the
model answers, for one), nothing is written over that command's work and the
answer is `refused` (exit `65`, `transcriptChangedMeanwhile`). From `say` it
carries what the model wrote in `result.text`, so the answer is not lost:
running the command again asks the turn of the transcript as it is now. Two
commands that each found no transcript do not replace one another's file
either, and of two branches to one name the second answers
`transcriptExists`. A branch records the digest of the same bytes its turns
were copied from. The check and the write are made under a lock kept in the
workspace's `.steerlab/playground-locks/`, which is never held while a model
generates.

- `playground seed` adds a turn without generating. An assistant turn added
  this way is marked `seeded`.
- `playground say --continue` continues the last assistant turn from where it
  stops, and marks it `continued`. The record of the continuation says where
  it begins (`prefixCharacters`), counted in Unicode code points.
- `playground edit` changes a turn's text and marks it `edited`. A generated
  turn keeps its first version. The turns after it are left as they were, and
  the answer names the ones the model wrote under the earlier text. Text that
  differs from the turn only in the whitespace at its two ends is the same
  turn to the model, so it is not an edit.
- `playground branch` writes a new transcript that ends at a turn and names
  where it came from. It never overwrites a file.
- `playground show` prints a transcript with each turn's marks.

A turn changed in the file by hand no longer matches its digest, and every
verb refuses the transcript and names `playground edit`: text a person wrote
must not pass for text the model generated. The digest guards against a
mistake. It is not a seal: it does not cover the order of the turns, and a
turn removed by hand is not refused (the turns the model wrote after it are
shown as written before an earlier turn was changed).

**Not in this family yet.** A side-by-side comparison of two settings, a seed
for sampled turns, and a thinking level other than on or off need changes to
the engine's route. The `steerlab` Python client has no `playground` family. A
thinking turn's reasoning is kept in the turn's text.

### 3.9 Cluster lifecycle (`cluster`)

```
steerlab-cli cluster <verb> [--site <id>] [--json]
```

Brings a saved cluster site from disconnected to deployment-ready through
stable, agent-drivable verbs. The same
`ClusterLifecycleCoordinator` the SwiftUI setup wizard drives backs every verb
here — one lifecycle, two clients — so the CLI cannot drift from the app.

**The human boundary is absolute.** The CLI can generate the SSH ControlMaster
command, open a visible Terminal containing it, and poll `ssh -O check`. It can
**never** accept a password, a second-factor choice, or a passcode as a flag,
stdin payload, JSON field, or environment variable; never scrape or read that
Terminal; never answer a multi-factor prompt on the researcher's behalf. There
is no credential-shaped field anywhere in the verb
surface — the bearer token appears only as `tokenAvailable` (a Bool) and
`tokenSource` (a provenance label). This is a release-blocking property, tested
structurally by walking the JSON's keys.

#### 3.9.1 Verbs

<!-- GENERATED:swift-cluster BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-cli docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-cli cluster sites list [--help] [--json]
steerlab-cli cluster sites show [--help] [--json] --site <id>
steerlab-cli cluster sites export [--help] [--json] [--out <file>] --site <id>
steerlab-cli cluster sites import <profile.json> [--force] [--help] [--json]
steerlab-cli cluster sites guide [--help] [--json]
steerlab-cli cluster sites review <draft.json> [--help] [--json]
steerlab-cli cluster sites accept <draft.json> --draft-sha256 <value> [--help] [--json]
steerlab-cli cluster preview [--help] [--job-class <class>] [--json] --site <id>
steerlab-cli cluster status [--bootstrap-partition <partition>] [--env-file <path>] [--env-prefix <path>] [--help] [--json] [--materialize-env] [--no-materialize-env] [--payload <path>] [--python-version <version>] [--refresh] [--remote-repo <path>] --site <id> [--squeue <command>]
steerlab-cli cluster diagnose [--bootstrap-partition <partition>] [--env-file <path>] [--env-prefix <path>] [--help] [--json] [--materialize-env] [--no-materialize-env] [--payload <path>] [--python-version <version>] [--redact] [--remote-repo <path>] --site <id> [--squeue <command>]
steerlab-cli cluster auth command [--help] [--json] --site <id>
steerlab-cli cluster auth open [--help] [--json] --site <id>
steerlab-cli cluster auth status [--help] [--json] --site <id>
steerlab-cli cluster auth close [--help] [--json] --site <id>
steerlab-cli cluster push [--bootstrap-partition <partition>] [--dry-run] [--env-file <path>] [--env-prefix <path>] [--help] [--json] [--materialize-env] [--no-materialize-env] [--payload <path>] [--python-version <version>] [--remote-repo <path>] --site <id> [--squeue <command>]
steerlab-cli cluster bootstrap plan [--bootstrap-partition <partition>] [--env-file <path>] [--env-prefix <path>] [--help] [--json] [--materialize-env] [--no-materialize-env] [--payload <path>] [--python-version <version>] [--remote-repo <path>] [--replace-env-file] --site <id> [--squeue <command>]
steerlab-cli cluster bootstrap apply [--bootstrap-partition <partition>] [--env-file <path>] [--env-prefix <path>] [--help] [--json] [--materialize-env] [--no-materialize-env] [--payload <path>] [--plan-hash <sha256>] [--python-version <version>] [--remote-repo <path>] --site <id> [--squeue <command>]
steerlab-cli cluster bootstrap status [--bootstrap-partition <partition>] [--env-file <path>] [--env-prefix <path>] [--help] [--json] [--materialize-env] [--no-materialize-env] [--payload <path>] [--python-version <version>] [--remote-repo <path>] --site <id> [--squeue <command>]
steerlab-cli cluster validate [--bootstrap-partition <partition>] [--env-file <path>] [--env-prefix <path>] [--help] [--json] [--materialize-env] [--no-materialize-env] [--payload <path>] [--python-version <version>] [--remote-repo <path>] --site <id> [--squeue <command>]
steerlab-cli cluster controller start [--allow-controller-start] [--bootstrap-partition <partition>] [--env-file <path>] [--env-prefix <path>] [--help] [--json] [--materialize-env] [--no-materialize-env] [--payload <path>] [--python-version <version>] [--remote-repo <path>] [--render-only] --site <id> [--squeue <command>]
steerlab-cli cluster controller status [--bootstrap-partition <partition>] [--env-file <path>] [--env-prefix <path>] [--help] [--job-id <id>] [--json] [--materialize-env] [--no-materialize-env] [--payload <path>] [--python-version <version>] [--remote-repo <path>] --site <id> [--squeue <command>]
steerlab-cli cluster controller logs [--bootstrap-partition <partition>] [--env-file <path>] [--env-prefix <path>] [--follow] [--help] [--job-id <id>] [--json] [--materialize-env] [--no-materialize-env] [--payload <path>] [--python-version <version>] [--remote-repo <path>] --site <id> [--squeue <command>]
steerlab-cli cluster controller stop [--bootstrap-partition <partition>] [--env-file <path>] [--env-prefix <path>] [--help] [--job-id <id>] [--json] [--materialize-env] [--no-materialize-env] [--payload <path>] [--python-version <version>] [--remote-repo <path>] --site <id> [--squeue <command>]
steerlab-cli cluster controller adopt [--bootstrap-partition <partition>] [--env-file <path>] [--env-prefix <path>] [--help] [--job-id <id>] [--json] [--materialize-env] [--no-materialize-env] [--payload <path>] [--python-version <version>] [--remote-repo <path>] --site <id> [--squeue <command>]
steerlab-cli cluster tunnel open [--bootstrap-partition <partition>] [--env-file <path>] [--env-prefix <path>] [--help] [--json] [--materialize-env] [--no-materialize-env] [--payload <path>] [--python-version <version>] [--remote-repo <path>] --site <id> [--squeue <command>]
steerlab-cli cluster tunnel status [--bootstrap-partition <partition>] [--env-file <path>] [--env-prefix <path>] [--help] [--json] [--materialize-env] [--no-materialize-env] [--payload <path>] [--python-version <version>] [--remote-repo <path>] --site <id> [--squeue <command>]
steerlab-cli cluster tunnel close [--bootstrap-partition <partition>] [--env-file <path>] [--env-prefix <path>] [--help] [--json] [--materialize-env] [--no-materialize-env] [--payload <path>] [--python-version <version>] [--remote-repo <path>] --site <id> [--squeue <command>]
steerlab-cli cluster connect [--bootstrap-partition <partition>] [--env-file <path>] [--env-prefix <path>] [--help] [--json] [--materialize-env] [--no-materialize-env] [--payload <path>] [--python-version <version>] [--remote-repo <path>] --site <id> [--squeue <command>]
steerlab-cli cluster disconnect [--bootstrap-partition <partition>] [--env-file <path>] [--env-prefix <path>] [--help] [--json] [--materialize-env] [--no-materialize-env] [--payload <path>] [--python-version <version>] [--remote-repo <path>] --site <id> [--squeue <command>]
steerlab-cli cluster import [--dry-run] [--help] [--json] [--reimport-drifted] [--since <date>] --site <id>
steerlab-cli cluster plan [--bootstrap-partition <partition>] [--env-file <path>] [--env-prefix <path>] [--help] [--json] [--materialize-env] [--no-materialize-env] [--payload <path>] [--python-version <version>] [--remote-repo <path>] --site <id> [--squeue <command>] [--target <rung>]
steerlab-cli cluster ensure [--allow-bootstrap] [--allow-controller-start] [--allow-open-auth-terminal] [--allow-push] [--bootstrap-partition <partition>] [--env-file <path>] [--env-prefix <path>] [--help] [--json] [--materialize-env] [--no-materialize-env] [--open-auth-terminal] [--payload <path>] [--python-version <version>] [--remote-repo <path>] --site <id> [--squeue <command>] [--target <rung>]
```

| Verb | Purpose |
|---|---|
| `cluster sites list` | List every saved site, with token presence only. |
| `cluster sites show` | Print one site's registry record without probing it. |
| `cluster sites export` | Write the site's profile — never a credential — to a file. |
| `cluster sites import` | Upsert a site profile by its canonical remote identity. |
| `cluster sites guide` | Print cluster-document authoring and review prompts with the companion format. |
| `cluster sites review` | Check a sourced profile draft and render its plan without importing or connecting. |
| `cluster sites accept` | Import the exact reviewed companion and retain its cited evidence; never replace a saved site. |
| `cluster preview` | Render the environment and scheduler commands this site will run. |
| `cluster status` | Report each lifecycle layer's state, read-only. |
| `cluster diagnose` | Report status plus the auth command, log path, and last operations. |
| `cluster auth command` | Print the SSH ControlMaster command for a human to run. |
| `cluster auth open` | Open a visible Terminal holding the authentication command. |
| `cluster auth status` | Check whether the shared SSH session is alive. |
| `cluster auth close` | Close SteerLab's own SSH session, and no other. |
| `cluster push` | Deploy the allowlisted server payload and re-stamp its build id. |
| `cluster bootstrap plan` | Compare the installed environment file with the profile's render, then print the bootstrap plan and its hash. |
| `cluster bootstrap apply` | Run exactly the reviewed bootstrap plan, and report what became of the environment file. |
| `cluster bootstrap status` | Report whether the remote environment is valid, and whether its file matches the profile's render. |
| `cluster validate` | Run the remote engine's own profile validation. |
| `cluster controller start` | Submit the controller job, then return. |
| `cluster controller status` | Report the controller job's scheduler state and log path. |
| `cluster controller logs` | Read the tail of the controller job's log and of its error file. |
| `cluster controller stop` | Cancel the recorded controller job. |
| `cluster controller adopt` | Record a hand-started controller after verifying it. |
| `cluster tunnel open` | Install or adopt the local forward to the controller. |
| `cluster tunnel status` | Report the local forward as absent, up, stale, or conflicted. |
| `cluster tunnel close` | Cancel SteerLab's exact forward, and no other. |
| `cluster connect` | Reach the connected rung without any mutation authority. |
| `cluster disconnect` | Close the forward and clear the registered endpoint. |
| `cluster import` | Bring this site's run directories into the workspace under the import policy, verify them by content, and rebuild the catalog. |
| `cluster plan` | Print what reaching the target would do, and execute nothing. |
| `cluster ensure` | Advance the site to the target rung, idempotently. |

Every verb above also accepts `--json` and `--help`. `--site <id>` is required wherever it is listed.
<!-- GENERATED:swift-cluster END -->

| Verb | Notes |
|---|---|
| `sites list` | Every saved site: id, display name, transport, topology/scheduler, last endpoint, token **presence**. No `--site`. |
| `sites show` | One site's registry record. Does not probe. |
| `sites export` | Writes the **profile only** — no credentials, no `lastEndpoint`, no local forward port. The same sanitizer guards the registry's own files, so an export and a `Sites/` file can never disagree about what is shareable. |
| `sites import` | Copies a profile into the canonical registry (`~/SteerLab/Sites/cluster-sites/<site-id>.json`), which the app reads and writes too. Refuses to replace a site the registry already holds unless `--force`; with `--force` it dedupes by canonical remote identity, so a re-import refreshes the site instead of forking the registry. Runs the ssh-login validation at import time (§3.9.8), and is the SAME entry point the app's "Import Site JSON…" and the setup wizard use. No `--site`. **This is how a real site arrives** (WP5 §4.2, 2026-08-17): the shipped presets are neutral templates only — `Generic Slurm cluster (conda)`, `Generic Slurm cluster (module Python)`, `GPU workstation` — and no institution's hostname, partitions, QOS limits, or storage layout is in the tree. Keep your site's profile JSON in `Sites/` (a private git repository, which is how it reaches your other machines) — never in a workspace you share. `prompts/fixtures/cluster-site-profile/example-slurm-site.json` is a complete fictional profile to copy; `preview --site <id>` shows what any of them will actually run. |
| `preview` | **WP5 §3.3** — read the complete generated environment and scheduler commands BEFORE anything runs: the rendered env file verbatim, the `#SBATCH` block per job class (`study`, `controller`, `setup`, `gpu-session`; `--job-class` narrows that pane only), the scheduler binaries, the GPU vocabulary + VRAM table, and every fact the profile did **not** state. Offline and read-only — it renders the saved profile and runs no command. States which **DefaultSet** applied (`legacyV1` for a schema-1 profile, whose unstated fields take today's `bootstrap.sh`/`executors.py` constants; `neutralV2` otherwise) and the profile's `schemaVersion`. Rejects the configuration overrides below: an override is not profile data. The bearer token appears only as the `$(cat …)` path indirection the env file itself carries. |
| `status` | Read-only per-layer report. `--refresh` additionally runs the read-only remote `profile validate` (otherwise reported `notRun`), and names what it finds in `advisories` and `advisoryDetails`, as `validate` does. The `environmentFile` layer says whether the environment file on the site is the one the profile renders; a file that differs is a warning with the `environmentFileDrift` advisory, never a failure (see "The environment file already on the site" below). |
| `diagnose` | `status` plus the auth command, the controller log path, and the last 5 durable operation records. `--redact` makes a report that can be shared: account names under the usual home and scratch roots, the site's declared storage roots, and the bootstrap prefix are replaced, and every value of the environment-file block is replaced whole (the paragraph that begins "`diagnose --redact` redacts both", further down, says what it does not reach). |
| `auth command` | Prints the ControlMaster one-liner as an **argv array** for a human to run. Does not probe, does not open anything. |
| `auth open` | Idempotent — see §3.9.4. |
| `auth status` | `ssh -O check`. Exit 0 alive, **10** absent/unresponsive. |
| `auth close` | `ssh -O exit` scoped to SteerLab's own ControlPath; cannot touch an unrelated session. |
| `push` | The compact allowlisted server payload. `--dry-run` prints the exact argv and runs nothing. A successful push **re-stamps the deployed `BUILD_COMMIT`** (the rsync template's `--delete` would otherwise remove it, silently erasing the engine's build identity — found live 2026-08-11); a stamp failure is a loud WARNING in the outcome, never silent. A push that fails says what `rsync` said: its message ends with the last line `rsync` printed ("… Its output ended: …"), and with exit 255 it says that the SSH session was lost. |
| `bootstrap plan` | Reads the environment file installed on the site, compares it with the profile's render, then renders the dry run and prints the plan — the materialization line, what will happen to the installed file (with the difference, where there is one), the exact composed command, and `bootstrap.sh`'s one line per step — then `planHash`. `--json` carries the same lines as `planTranscript`, without the script's trailing JSON report, and the comparison as `environmentFile`. `--replace-env-file` plans to replace an installed file that differs; without it the file is kept. The review is **durable** — persisted so a later process (or `ensure`) honours it. |
| `bootstrap apply` | Runs only against the exact reviewed plan; a stale or missing hash refuses **before any command runs** (§3.9.4). On a Slurm site it **submits, records the job, and then polls it** with short separate commands — never one held-open session. A job that is still queued comes back `pending`: rerun the same command to resume following it (nothing is resubmitted). The result says what became of the environment file (installed, unchanged, kept, or replaced) and carries each step's state from the script's own report as `bootstrapSteps`. It replaces an installed file only when the plan was made with `--replace-env-file`, and only while the file is still the one that plan compared (`environmentFileChanged` otherwise). |
| `bootstrap status` | Environment absent/valid/invalid/unknown, and whether its file is the one the profile renders (`environmentFile`: identical, differs, absent, or unknown). A file that differs leaves the state as it was and raises the `environmentFileDrift` advisory. |
| `validate` | Remote `steerlab-server profile validate --json`. **Every warning and every failure is named** (0.9.25, public issue #19): the message lists the checks (`profile validate passed with 2 warning(s): transfer, quotaCommand`), `advisoryDetails` carries each one as fields (the engine's check name as `code`, `severity`, what it found as `message`, the engine's `repairAction`, and `path` where the check is about one), and `advisories` carries the same findings as sentences, which the text output prints as `ADVISORY:` lines. Before 0.9.25 the answer was the count and an empty `advisories`. Warnings leave the state `ready` (exit 0); a failure is `failed` (exit 70) with `error.code` `validateFailed`, and its `repairAction` points at the failures' own repairs. The same findings ride on every verb that runs the validation and reports the `profileValidation` layer: `status --refresh`, `diagnose`, `ensure`, and `connect`. Under `ensure` and `connect` a validation that failed is `failed` (exit 70) with `validateFailed` too, and one that passed with warnings is not a failure. (`plan` does not run the validation, so from the command line its layer is `notRun` and it names no finding.) An engine older than 0.9.25 sends no repairs: the findings are still named, each without a `repairAction`; the message says the engine names none, whether the validation passed or failed, and so does a sentence at the end of `advisories` on every verb that reports the layer. An engine that does not answer `--json` is read from its text lines, the same way. **Output that cannot be read is never a pass.** The report is found among the lines a login shell prints, around a banner, a stray brace, or a line from another stream. Where nothing can be read, the answer is the client's own finding, with the last lines of the output and a repair: with exit code 0 it is the warning `profileValidateUnreadable` (the engine found no failure, and its warnings are not known; the state stays `ready`), and otherwise the failure `profileValidateDidNotReport`. A report that lists a failed check fails the validation whatever the exit code, and an error beside a report that lists none is the failure `profileValidateExitedNonzero`. The verb reads the site and changes nothing, and reports `changed: false` (it reported `true` before 0.9.25). See §3.9.3. |
| `controller start` | Reconciles first, then **submits and returns**. Never waits on the queue. Refuses to submit a second job when one is running, queued, in the queue under another word that is not an end (suspended, requeued, and the like; 0.9.25, see "A controller job that is there under another word", §3.9.1), or unreadable. A submission that fails says what the scheduler said: its message ends with the last line the command printed. `--render-only` is the render half alone: it refreshes `<metadataRoot>/controller-job.sbatch` from the deployed template and stops before `sbatch` — see §3.9.7. |
| `controller status` | Scheduler state + `serverd.host` + the log path. A job the queue shows under a word that is neither queued, running, nor an end is `pending` (exit 12), with the word as `schedulerState` and the `controller` layer "in the queue (N WORD)" (0.9.25; `failed`, exit 70, before it). |
| `controller logs` | The last 200 lines of the controller job's log (`tail -n 201`, one more than is carried, to learn whether there are earlier lines; `tail -n 200 -f` with `--follow`). Without `--follow` the log is read between two marker lines that the command prints around it, and each line of the log carries a prefix that the site adds and this Mac removes. A line without the prefix is neither carried nor counted: one that `ssh` prints of its own (a banner, a notice about a host key), and one that a login script prints on the other stream, which can arrive between the markers. A line ends at its newline, and one carriage return before the newline is not part of it, so a log whose lines end CR LF is read line by line, and a log whose last byte is a carriage return (a progress line with no newline yet) is read. The log's path is written for the site's shell as an environment file's is, so a workspace root that begins `~/` and holds a space is found. The text output prints the lines. With `--json` the envelope carries them as `logLines`, oldest first, beside `logPath` and `logLineCount` (0.9.25, public issue #20; before it the envelope had the path and the count, and not the lines). `logTruncated` says whether the log holds lines before those: it is `true` only when the extra line came back, the oldest line is then dropped, and `message` says that earlier lines are in the file. The text output prints the same lines the envelope carries. A log that cannot be read is `degraded` (exit 13), with what `tail` said in `message` and no `logLines`. An answer in which the markers did not come back is reported the same way. **The job's error file is read too** (0.9.25): after the log, and in the same way, the verb reads the last 200 lines of `steerlab-serverd.<job>.err`, which stands beside the log and is where a controller job writes what stops it at startup. The envelope carries them as `errorLogLines`, with `errorLogPath`, `errorLogLineCount`, and `errorLogTruncated`, and `message` says how many there are, or that the file is empty. The text output prints them after the log's lines, under a line `==> <path> <==`, and prints no such line for an empty file. An error file that cannot be read, beside a log that was, is `degraded` (exit 13) with the log's lines, what `tail` said in `message`, and no `errorLogLines`. The interval on that answer is for a file that is late. **A file that is not there is not one that cannot be read** (0.9.25). The site's shell tests for the file before `tail` is run, and answers with a marker of its own, so nothing is read from what `tail` says, which is in the site's language. A log that is read beside an error file that is not there (a job started by hand, with a script that writes both streams to one file) is `ready` (exit 0) with the log's lines, and `message` ends "it has no error file (the file at errorLogPath is not there)". Where the log is not there, the error file is asked for all the same, and its lines are carried where it is there. The queue is then read once for the job, and what it shows decides the answer. A job that has ended, or that the queue does not show, writes no more: `ready` (exit 0), no `retryAfterSeconds`, and a message that says so ("neither the output file nor the error file of controller job N is there. The queue shows the job as CANCELLED: it has ended, and a repeat of this command finds no more. A job that ended before it began to run writes neither file"). A job that is waiting (`PENDING`, `CONFIGURING`, a requeued or held job, or a word this build does not know) has yet to write: `pending` (exit 12), `retryAfterSeconds` 30. A job that runs (`RUNNING`, `SUSPENDED`, `STOPPED`, `RESIZING`, `SIGNALING`) makes its output file as it starts, so a file that is not there is not a wait without an end: `ready` (exit 0), no `retryAfterSeconds`, and a message that says the job began to run moments ago, or writes somewhere else (a job started by hand under another script does), or that the site's file system is late in showing the file, and that one repeat a minute later settles the first of these. A job on its way out (`COMPLETING`, `STAGE_OUT`) writes no more: `ready` (exit 0), with "its run is over, and a repeat of this command finds no more". A job named with `--job-id` that is not the one these records last named, and that the queue does not show, is `ready` too, and the message says that when it was submitted is not known, and does not say that it never began to run. Where the queue could not be read, or does not show a job that these records first named less than 60 seconds ago, which of those it is is not known: `degraded` (exit 13), `retryAfterSeconds` 15. These answers carry `schedulerState` and `schedulerReason` where the queue showed the job, and no `logLines`. Before 0.9.25 a file that was not there was read as one that could not be read, so a job that never began to run (one cancelled while it was queued, say) was answered `degraded` with an interval on every repeat, and so was a job with no error file. A file is said to be not there only where it was looked for and not found: the nearest folder above it that is there is a folder the account may search. A file under a folder the account may not search, however far above the file that folder is, and a link that points nowhere, are left to `tail`, and are answered as files that could not be read. **A site profile that declares no workspace storage root does not say where the job writes** (0.9.25): the verb reads nothing on the site and answers `blocked` (exit 64), with a message that names the two files and the `runs/` folder of the site's workspace, and with no `logPath`. Before 0.9.25 the profile's sentence about that folder was handed to `tail` as a path, and the answer was `degraded` (exit 13) with an interval on every repeat. The error file is not asked for where the log could not be read, and is not followed: `--follow` follows the log alone, and its envelope has no `errorLogPath`. **`--follow --json` is refused** (`followWithJSON`, exit 64): following prints lines until it is interrupted, so it cannot be one document. Run the verb without `--follow` and repeat it to read newer lines, or drop `--json` to follow the log in a terminal. |
| `controller stop` | Reads the queue for the recorded job, then runs the site's cancel command for it: `scancel`, or the name the site profile declares as `scheduler.slurm.commands.cancel` (0.9.25; before it a literal `scancel`, whatever the profile declared). The declared command is one executable, by name or by path (`site-cancel`, `/opt/site/bin/scancel`), as the engine accepts for its own cancel command; a declared command that is anything else (a word with a space, a quote, or anything a shell reads; one that begins with `-`, which `ssh` on this Mac would read as its own option; or one whose last name is `.` or `..`, which is a folder) is not run, and the answer is `failed` (exit 70). The queue is read with `--squeue`'s command, as before. `scancel` exits with zero for a job that has already ended, so what the answer says, and what is recorded, follow from what the queue showed: a job that was queued, running, suspended, or held is "cancelled controller job N", and the stop is recorded; a job that had ended is "controller job N had already ended (STATE) before the stop; nothing was cancelled", and its end state is recorded and carried as `schedulerState`; for a job the queue did not show, the queue is read once more after the stop, and where it does not show the job then either the answer is "the queue did not show controller job N before the stop or after it, which is a job that has ended or one the queue does not show yet; these records do not say that the stop ended it". Where the queue showed the job as `COMPLETING` or `STAGE_OUT`, the answer begins "controller job N was already ending (WORD) before the stop; nothing was cancelled", and the queue is read once more after the stop for how the job ended. Where the queue could not be read, or did not show the job, it is read once more after the stop: `CANCELLED` there is "cancelled controller job N; …", and another end word is "…; a job that a stop ends reads CANCELLED, so nothing was cancelled". A job the queue did not show before the stop and shows as `COMPLETING` or `STAGE_OUT` after it is "the queue did not show controller job N before the stop, and it shows the job as WORD after it, which does not say how the job ended; these records do not say that the stop ended it. …". Every answer that says nothing was cancelled, and every answer for a job the queue did not show before the stop and does not show after it as `CANCELLED` or as still there (queued, running, or under another word that is neither an end nor `COMPLETING` or `STAGE_OUT`), carries `changed: false` (0.9.25; `true` before it) and does not begin "cancelled controller job" (§3.9.1, "What a stop records"). A cancellation that fails says what `scancel` said: its message ends with the last line the command printed. On a site with no controller job the queue is not read. |
| `controller adopt` | **Beyond the v1 lifecycle contract.** Records a hand-started controller after verifying it — see §3.9.5. |
| `tunnel open` | Installs or **adopts** the local forward. Refuses when the controller has published no trustworthy node record. A forward it could not open is `degraded` (exit 13) with no `error`; the same outcome under `ensure` and `connect` is `failed` (exit 70) with `tunnelOpenFailed`. A port held by a forward the Mac app opened is said as that, and this verb never cancels it (see "The Mac app's forward", below). A port held by a forward that is another site's is not adopted, whatever answers through it, and that answer has no `retryAfterSeconds` (after 0.9.25; "A forward that is another site's", below). Where the app's forward points somewhere else, a person has to act in the app, and the answer has no `retryAfterSeconds`. A forward that is up and was left as it is, because what answers behind it is not this site's server, is `ready` (exit 0) with an advisory (layer `serverHTTP`, code `identityMismatch`) whose repair is `cluster connect`. |
| `tunnel status` | absent / up / stale / conflicted. `conflicted` (`degraded`, exit 13) is a remembered port that a forward of another site's holds, with whose it is, and with no `retryAfterSeconds`, since waiting changes nothing (after 0.9.25; see "A forward that is another site's", below). |
| `tunnel close` | Cancels SteerLab's exact forward only. Where another site's forward holds the port this site remembers, the cancel removes nothing of that site's, and the answer is `ready` (exit 0): this site has no forward of its own there (after 0.9.25). |
| `connect` | `ensure --target connected` with **no** mutation authority: opens/adopts the tunnel, imports the token into the Keychain, proves endpoint identity, and updates the one saved registration (in this machine's runtime cache — never in the shared registry; see §3.9.6). A step that ran and failed answers `failed` (exit 70) with `error`, as under `ensure`: the bootstrap plan, the validation, the forward, and the registration are the steps it runs. See "A step that ran and failed", below. |
| `disconnect` | Closes the forward and clears the registered endpoint. **Leaves the Keychain token alone** — it is the user's credential for a server that is still there. Where another site's forward holds the port this site remembers, the endpoint is cleared, that forward is left as it is, and the answer is `ready` (exit 0) and says whose forward holds the port (after 0.9.25). |
| `import` | Brings run directories home under `WorkspaceImportPolicy` and is **runs-only by decision** (open-issues §8 residual (a), 2026-08-20): it never writes `experiments/`. It verifies by content (byte drift refuses; nothing is ever overwritten), reports purge ELIGIBILITY without deleting anything, and — since 2026-08-20 — compares every imported run's `experiment.json` snapshot against the live workspace manifest and prints an **AUTHORING DIVERGENCE** section (envelope `degraded`, exit 13, `importSummary.authoringDivergences`) for any study whose live copy holds fewer concepts/conditions than its own run evidence: cluster-side authoring that never came home. Adopting the snapshot into `experiments/` stays a deliberate hand edit on a DRAFT, followed by `experiment verify`. Since 2026-09-05 a directory whose stage has **not finished** — no completion artifact on the cluster yet (`report.json` for a run or a shard merge, `validation-report.json` for a validate, `coding-report.json` / `judge-report.json` for an evaluate, `recommendations.json` for a sweep) — is **skipped as in progress** (`importSummary.skippedInProgress`, an IN PROGRESS section naming the reason) and is expected to transfer on a later import: the transfer fills gaps and never rewrites, so a record file copied mid-write would be frozen locally for good. The judgement is by content, never by asking the scheduler, so a merge the controller died under and a run still executing read the same way. This hold-back takes precedence over the **INCOMPLETE** outcome (`importSummary.incompleteRuns`, envelope `degraded`), which stays in the vocabulary for a report-less merged run the server's own reconcile has named. Upload staging directories (`<stamp>-uploaded-bundle`) hold only the bundle a client sent and are skipped by policy. Since 2026-09-06 the same hold-back covers **submission receipts** (`<stamp>-submit-bundle-<experiment>-<verb>`, `<stamp>-submit-…`): a receipt names its Slurm jobs by the scheduler's own captures inside its bundle directories (`slurm/slurm-<jobid>.out`, `slurm-shard-<k>/slurm-<jobid>.out`, …), and those captures keep growing until the job ends — a receipt copied while its shards ran (2026-09-04) froze 143-byte logs in `runs/` that were 14 KB on the cluster by the next import, an immutability violation no re-import could clear. A directory naming a job that has not ended is now **skipped as in progress** (same `importSummary.skippedInProgress` key, an IN PROGRESS line naming each job and its state). "Ended" is proved, in order, by content — the engine's rendered sbatch script writes `slurm-<jobid>.exit` beside the capture from its EXIT trap, after everything else, carrying the exit status — and otherwise by the scheduler: one `squeue -h -u $USER` listing plus one `sacct -n -X -P -j <ids>` for the whole pass, run directly over the shared SSH session (never `steerlab-server jobs list`, which sweeps a live controller's jobs). A job `squeue` lists is live; a terminal `sacct` state is ended; an id neither knows after both answered is ended (positive absence); a query that failed leaves the job **unknown, which holds** — the gate refuses to guess in the direction that freezes a growing file. **Repairing an existing drift** (the pre-gate receipts): a drifted directory is never rewritten, so the only import that can happen is of the cluster's copy under another name. `--reimport-drifted` brings it home beside the local one as `<name>-reimport` (then `-reimport2`, …; a new directory, verified by content, classified exactly as its original), reported as `importSummary.reimported`; the VIOLATIONS text and the envelope's `repairAction` name that exact command with the site id. A later import reads a copy that matches the cluster as **drift resolved** (`importSummary.driftResolved`, not a violation), fills a copy the cluster has since added files to, and names a copy that itself drifted before using the next ordinal. |
| `plan` | Pure observation + planning. Executes nothing. A `bootstrapApply` step that is satisfied because the site's environment file sources cleanly says so, and says when that file differs from the profile's render. |
| `ensure` | The principal idempotent command: it observes, plans, and takes every permitted missing step toward the target, in order, until a boundary, a wait, or a step that ran and failed. A repeat after a wait resumes. A step that ran and failed answers `failed` (exit 70) with the step's own `message` and an `error`: read `error.repairAction` before a repeat, because a repeat before the cause is corrected fails the same way, and after a failed bootstrap it submits a new bootstrap job. See "A step that ran and failed", below. |

Configuration overrides, accepted by every verb that issues a remote command
(they layer onto the site's own defaults; unset keeps the default):
`--payload`, `--remote-repo`, `--env-prefix`, `--python-version`,
`--bootstrap-partition`, `--squeue`, `--env-file`, and the one toggle
`--materialize-env` / `--no-materialize-env`.

`--env-file` names the environment file on the site. A path may begin with
`~/`, which the site's shell expands, and may hold a space: the rest of the
path is quoted. Every command that names the file on the site writes the path
the same way. Before 0.9.25, `validate` and `controller start` did not find a
path that begins `~/` and holds a space.

**Environment materialization (WP5 step 6's mechanism, ON by default since
step 7).** The bootstrap step pushes the env file `cluster preview` shows to
`<metadataRoot>/rendered-cluster.env` and invokes `bootstrap.sh --env-file-from
<that path> --env-file-sha256 <digest>`, so the cluster sources the environment
RENDERED FROM THE SITE PROFILE rather than one `bootstrap.sh` synthesizes from
its own built-in constants. The digest is part of the composed argv and
therefore part of `planHash`: approving a plan approves the environment, and
`bootstrap.sh` refuses a file that does not hash to it. The bytes do not change
for an existing site — a schema-1 profile renders the `legacyV1` default set,
which reproduces `bootstrap.sh`'s constants exactly — what changes is where
they come from, and that the site's own declared facts (archive root, purge
window, GPU vocabulary, egress, modules) now travel with them.

**The environment file already on the site (public issue #18, 0.9.25).** A
site that has been bootstrapped once has an environment file
(`~/steerlab-cluster.env`), and `bootstrap.sh` keeps a file that is already
there. Until 0.9.25 the plan printed "install" all the same and the apply
reported "bootstrap ok", so a profile change never reached the site and nothing
said so. Now:

- **The plan compares.** `bootstrap plan` reads the installed file over the
  SSH session and compares it with the profile's render. It says which of
  these holds: no file is installed (the render will be installed); the file
  is identical to the render (nothing will be installed); or the file differs
  and will be KEPT. It never says "install" for a file it will keep.
- **The difference is shown.** For a file that differs, the plan lists the
  variables only the site sets, the variables only the profile's render sets,
  and the variables both set to different values, with both values. Each
  variable names the profile field that declares it (`HF_HOME` is
  `constraints.storageRoots.hfCache`, and so on), or
  `environment.extraExports` when no field does. A variable whose name the
  profile refuses (a secret's name, below) names no field: the line says that
  the profile does not carry it and that a replacement drops it from the
  file, and its `profileField` is absent from the block. A value is shown as
  `<masked>` when the variable's name contains `TOKEN`, `SECRET`, `PASSWORD`,
  `PASSWD`, `CREDENTIAL` (or `CRED`), `KEY`, `PASS`, `PWD`, or `AUTH`, in any
  case; when the value itself has the shape of a common credential (an
  API-token prefix such as `hf_`, a private-key header, a password or a long
  token inside a URL, a `Bearer` or `Basic` header, a flag such as `--token`,
  `--password`, `--secret`, or `--api-key` with its value, or a long run of
  hexadecimal or base64); and when the value holds a secret-like `NAME=` of
  its own. Masking is liberal on purpose,
  and a masked variable still has its name and field printed. It recognizes
  shapes and is not a detector: a credential with none of them, under an
  ordinary name, is shown to the person who asked. A line of the installed file is
  compared only when it is one plain `export NAME=value` with nothing after
  the value; a line with a second assignment, a trailing comment, another
  command, or a control character is counted and said to be uncompared, and
  none of its text is shown. Two values are said to agree only when a shell
  would give the variable the same value: a `~` or a backslash under different
  quoting differs, and so does a line that ends in a carriage return. The same
  difference is in the JSON envelope as `environmentFile`.
- **No value of the installed file is kept on the Mac.** The file travels as
  base64 with its size and SHA-256, and what arrives is checked against both,
  so a read is either the file or `unknown`. It is held in memory, compared,
  and dropped. The difference is shown with its values to the person who
  asked, in the text and in the `--json` document. What is written to disk
  (the operation record of a plan and of an apply) names each variable and
  its profile field, on lines that begin `bootstrap (names only):`, and holds
  no value from either side.
- **A replacement is reviewed.** `bootstrap plan --replace-env-file` plans to
  replace a file that differs. The plan hash then covers the flag, the render,
  and the installed file's SHA-256 as the plan saw it. `bootstrap apply
  --plan-hash <that hash>` replaces the file and keeps the old one beside it
  as `<the file>.previous-<first 8 hex of its SHA-256>`. The apply takes no
  flag of its own: it learns that the plan replaces from the record of that
  plan, so no option replaces a file without the difference having been shown.
  If the installed file is no longer the one the plan compared, the apply is
  refused as `environmentFileChanged` before anything is pushed or submitted,
  and the repair is to plan again. `bootstrap.sh` checks again immediately
  before it replaces; a refusal there leaves the file as it was, though the
  earlier steps of that run have been carried out. The new file has the old
  file's mode. A symbolic link is never replaced, because the file is kept by
  something else: a replacement of one is refused as `environmentFileIsLink`,
  naming where it points, and a plan that keeps it says that it is a link. A
  plan is issued only when the script's own dry run reports the outcome the
  plan states (`bootstrapPlanDisagrees` otherwise), and a replacement plan
  needs that report (`bootstrapScriptOutdated`). A controller that is already
  running keeps the environment it started with, and the new file takes effect
  when one next starts.
- **The apply says what happened.** The message of an apply that finished
  ends with what became of the file: installed, unchanged, kept, or replaced.
  A file that differs and was kept leaves the site `ready` with the advisory
  `environmentFileKept`, which names the variables and gives both repairs:
  declare the site's variables in the profile, or plan with
  `--replace-env-file`. An apply that replaced the file and then failed a
  later step says so after the failure ("…; BEFORE it failed, the environment
  file … was replaced …; the old file is kept as …"), its repair says how to
  put the old file back, and the text output prints what was done to the file
  and where the old one is. An apply whose job is still pending says nothing
  about the file yet.
- **One job, one plan.** On a Slurm site an apply follows a job that is
  already submitted, and only one that was submitted for the plan whose hash
  it is given. A job recorded for another plan is refused as
  `bootstrapJobForAnotherPlan` before anything runs; the repair names the
  command that follows that job to its end, which is the apply with the
  pending job's own plan hash. That command is accepted even after the
  profile has changed and that plan is no longer the current one: it follows
  the job to its result and closes the record, submits nothing, and pushes
  nothing. Its message says that the result is that job's, and where that job
  wrote the file the `environmentFile` state is `unknown`, not `identical`,
  unless the job's report names the profile's current render. Every resume
  submits nothing and pushes nothing. Where the bootstrap is a scheduler job,
  `ensure` follows a pending job in the same way when its bootstrap rung is
  not yet satisfied, and a plan of its own is applied by a later invocation;
  when the job it followed succeeds, its message says that the bootstrap step
  followed a job this invocation did not submit. A job that has finished is
  not pending: the invocation that reads its verdict closes the record. A job
  the site had in flight that this Mac has no record of is followed, every
  message about it says that it was adopted and was submitted earlier, and
  what it installed is `unknown` unless its report names the current render.
- **A failed bootstrap under `ensure` is a failure.** When its bootstrap step
  ran and failed, `ensure` answers `failed` (70) with the step's own message
  and an `error`: the code `bootstrapApplyFailed`, or the code of a refusal
  the run reported, and a repair: for `bootstrapApplyFailed` it says to find
  the cause first, and for a refusal it is the refusal's own, and both end
  with the command to repeat and what a repeat does. The answer names no next
  action. A repeat with the bootstrap permission submits a new
  bootstrap job after a failed one. A job still pending when the poll ends is
  a wait. Every other step of `ensure` and of `connect` that runs and fails
  is reported the same way: see "A step that ran and failed", below.
- **A file that is installed and does not source.** The `bootstrap` layer is
  `invalid (an environment file is installed at … and does not source
  cleanly)`, not `absent`, and `plan`, `ensure`, and `bootstrap status` say
  that an apply keeps the file and that the repair is to correct it on the
  site or to replace it through `bootstrap plan --replace-env-file`.
- **Drift is reported.** `bootstrap status`, `status`, `diagnose`, `plan`, and
  `ensure` compare the installed file with the render. A file that differs is
  a warning on the `environmentFile` layer, with the advisory
  `environmentFileDrift`. It is not a failure and it blocks nothing, because a
  site on a file kept by hand keeps working. With no authenticated SSH
  session the layer says that it could not be checked.
- **The profile can declare what the site needs.** `environment.extraExports`
  is an ordered list of `{"name": …, "value": …}` for variables no other
  profile field declares, such as `STEERLAB_MAX_LOADED_MODELS`. They are
  rendered after the profile's own variables, under a comment, inside double
  quotes (so `$HOME` expands when the site sources the file); `"literal":
  true` writes one inside single quotes instead. A leading `~/` in a value is
  rendered as `$HOME/` (a tilde does not expand inside double quotes), unless
  the entry is `literal`. A name another field already declares is refused,
  and the refusal names that field. A name that is a secret's is refused,
  because a secret never goes in a profile or in the environment file: one
  whose `_`-separated components include `TOKEN`, `SECRET`, `PASSWORD`,
  `PASSWD`, `CREDENTIAL`, `KEY`, `PASS`, or `PWD` (or its plural), in any
  case. A name that ends in `_PATH`, `_FILE`, or `_DIR` says where a secret is
  kept and is accepted. So `TOKENIZERS_PARALLELISM`, `PYTHON_KEYRING_BACKEND`,
  and `HF_TOKEN_PATH` can be declared, and `HF_TOKEN` and `MYSQL_PWD` cannot.
  A profile that is refused is not imported (`cluster sites import` exits 64
  with the code, the sentence, and the repair). The render is checked with
  `bash -n` when a plan is made: a value with an unclosed `$(`, `${`, or quote
  is refused at the plan as `environmentRenderInvalid`.
  `prompts/fixtures/cluster-site-profile/v2-extra-exports.json` is a worked
  example.

To bring a site that was kept by hand under its profile: run `bootstrap plan`,
declare what the difference lists in the profile (each line names the field),
import the profile again, and run `bootstrap plan --replace-env-file`. When the
difference holds nothing you want to lose, apply that plan. A variable the
profile does not carry (its name is a secret's) is dropped by the replacement;
its value stays in the kept copy, and belongs in a file of its own on the
site.

The codes this adds, each with the state and exit code it is reported with:

| Code | Verb | State, exit | When |
|---|---|---|---|
| `environmentFileChanged` | `bootstrap plan`, `bootstrap apply` | `failed`, 70 | The installed file is not the one the plan compared, or the script acts on another file than the one that was read (`--env-file`). |
| `environmentFileUnreadable` | `bootstrap plan`, `bootstrap apply` | `failed`, 70 | The file could not be read: no session, no permission, or a read that did not arrive whole. The repair follows from the cause. |
| `environmentFileUnverifiable` | `bootstrap plan`, `bootstrap apply` | `failed`, 70 | The site has no sha256 tool to identify the file with. |
| `environmentFileIsLink` | `bootstrap plan`; `bootstrap apply` | `blocked`, 64; `failed`, 70 | The path is a symbolic link and the run would put a file of its own in its place. |
| `environmentFileIsDirectory` | `bootstrap plan`; `bootstrap apply` | `blocked`, 64; `failed`, 70 | The path is a directory. |
| `environmentFileReplaceNeedsRender` | `bootstrap plan` | `blocked`, 64 | `--replace-env-file` with `--no-materialize-env`. |
| `environmentRenderInvalid` | `bootstrap plan` | `blocked`, 64 | The profile's render is not valid shell. |
| `bootstrapPlanDisagrees` | `bootstrap plan` | `blocked`, 64 | The script's dry run reports another outcome for the file than the plan states. |
| `bootstrapScriptOutdated` | `bootstrap plan` | `blocked`, 64 | The deployed script does not know `--replace-env-file`, or reports nothing about the file. |
| `bootstrapJobForAnotherPlan` | `bootstrap apply` | `failed`, 70 | A pending bootstrap job on this Mac's record was submitted for another plan than the one whose hash was given. |
| `bootstrapApplyFailed` | `bootstrap apply`, `ensure` | `failed`, 70 | The bootstrap ran and failed without a code of its own. Under `ensure`, the environment-file codes above are carried the same way when the run it followed reported one, and the codes of a refused plan are carried when its plan step was refused: all as `failed`, 70, where `bootstrap plan` answers some of them `blocked`, 64. |
| `extraExportNameDeclared`, `extraExportNameSecret`, `extraExportNameInvalid`, `extraExportNameRepeated`, `extraExportValueInvalid` | `sites import` | `blocked`, 64 | An `environment.extraExports` list that cannot be rendered. |

The `message` of `bootstrap plan` and of `bootstrap apply` ends with a
sentence about the environment file for every SSH site, in every state, so a
script must not test either for equality. With `--no-materialize-env` the file
is not read from the Mac, and the plan takes what will become of it from the
script's own dry run: it says "will be KEPT" for a file that is there, and
does not say "write".

`bootstrap.sh` itself: `--replace-env-file` takes `--env-file-sha256` and
`--expect-installed-env-sha256 <sha256|absent>` and is the only way to replace
a file on the rendered path. `--force` keeps its meaning on the manual path (no
`--env-file-from`) and is a usage error with `--env-file-from`. The script's
report line gains `envFileOutcome`, `envFileInstalledSha256` (a digest,
`absent`, `unknown`, or `unreadable`), `envFileRenderSha256`, `envFilePrevious`
for a replacement, and `envFileLinkTarget` for a symbolic link. The outcomes
are `installed`, `unchanged`, `kept`, and `replaced`, and, when the step
refused or failed and the file is as it was, `changed`, `unverifiable`,
`unreadable`, `isLink`, `isDirectory`, and `failed`. A refusal before anything
ran says that nothing was changed; a refusal at the step says that the file is
as it was. The script removes that step's temporary files if it exits or is
interrupted by a signal a shell can catch while the step runs. Outside that
step a signal ends the script as it always has.

**Pinned dependencies (WP6 R1, 2026-08-18).** `bootstrap.sh` installs the
committed platform lock — `Server/requirements-linux-x86_64.lock` on a CUDA
node, `requirements-macos-arm64.lock` on Apple silicon — *before* the editable
`pip install -e "$repo/Server[all]"`, so a node's torch/transformers are the
same ones every other node resolved rather than whatever PyPI published that
morning (`pyproject.toml` declares floors only). Two carve-outs, both
deliberate: `torch`, `triton`, `nvidia-*`, and `cuda-*` are filtered out of
the lock install, because which CUDA/ROCm build a node wants is a SITE fact
that arrives as `--torch-index`; and `--no-lock` resolves from the floors
instead, printing a WARNING that this node is unpinned. The installed torch is
held by a constraint while the lock and the package install, a lock pin it
forbids is dropped and named, and a torch that changes anyway fails the step
(0.9.15). A platform with no committed lock warns
the same way. Regenerate the locks with `Server/scripts/update-locks.sh`
(needs `uv`, from the `Server[dev]` extra). Independently of all of it, every
run stamps what it ACTUALLY imported — see `config.json`'s `pythonEnvironment`
below — and `experiment run` logs a non-blocking advisory when the installed
torch/transformers disagree with the lock.

**`--scratch-gres <token>`** (2026-08-19) adds
`export STEERLAB_SLURM_SCRATCH_GRES="<token>"` to the env file `bootstrap.sh`
synthesizes for a hand run — the flag equivalent of the profile's
`constraints.storage.nodeScratchGres`. Absent by default: no line, no change.
The profile-driven path (`--env-file-from`) carries the key already and does
not need the flag.

**`--no-materialize-env`** opts out: `bootstrap.sh` then writes its built-in
fallback env file, whose values are the script's defaults rather than this
site's declared facts, and the plan transcript opens with a WARNING saying so.
`--materialize-env` is still accepted and now names the default. Pass the same
choice to `bootstrap plan` **and** `bootstrap apply` — a plan reviewed one way
will not apply the other, which is the gate working.

**A step that ran and failed (`ensure` and `connect`, 0.9.25).** `ensure` and
`connect` take the steps a site still needs, in ladder order, and stop at the
first boundary, the first wait, or the first step that ran and failed. Before
0.9.25 a step that ran and failed was answered from the plan made before it:
`planned`, exit 0, the reason the step had been needed, and the next action
`cluster ensure`. A push whose `rsync` exited 23 read as "no server payload is
deployed at this site". Such a step now ends the command as `failed` (exit
70), in the text output and with `--json`:

- `message` is the step's own sentence, and `step` names the step.
- `error.code` is the step's own code where it has one, and otherwise the code
  the single-step verb gives the same failure, where that verb gives one (the
  table below).
- `error.reason` is the message. (Where a controller job that ended before
  serving stands behind the step, both end "; behind that step, …": §3.9.1.)
- `error.repairAction` is the step's own repair where it has one, with the
  site's id in the commands it names, and otherwise a sentence that says where
  to look. It ends with the command to repeat, which is the one that was typed
  (`steerlab-cli cluster ensure --site <id> --target <target>` with its
  permission flags, or `steerlab-cli cluster connect --site <id>`), with the
  words "with any other option this invocation was given", and with what a
  repeat does for that step.
- There is no `nextAction` and no `retryAfterSeconds`.
- `layers`, `plan`, `advisories`, and `advisoryDetails` are as observed before
  the step. After a failed validation they carry that validation's findings.
- The operation record (`diagnose` lists the last five) keeps the code and the
  repair.

| Step | `error.code` | When | The single-step verb, for comparison |
|---|---|---|---|
| `pushCode` | `pushCodeFailed` | The payload path is blank, the payload does not verify against its manifest, or `rsync` failed. | `push`: the same code, `failed`, 70. |
| `bootstrapPlan` | `bootstrapPlanFailed`, or the code of the plan's refusal (`environmentRenderInvalid`, `environmentFileIsLink`, `environmentFileIsDirectory`, `environmentFileChanged`, `bootstrapPlanDisagrees`, `bootstrapScriptOutdated`) | The dry run failed, or the plan was refused. | `bootstrap plan`: the same code; `blocked`, 64 for the refusals the table above lists so, and `failed`, 70 otherwise. |
| `bootstrapApply` | `bootstrapApplyFailed`, or the code of a refusal the run reported (`environmentFileChanged` and the other environment-file codes) | The bootstrap ran and failed, the run reported a refusal, or the bootstrap reported success and the site still shows no environment when it is read again, twice ("A step that reported success and is asked for again", below). | `bootstrap apply`: the same code, `failed`, 70, for the first two. It reports the step's own result and makes no plan afterwards, so it has no answer for the third. |
| `validate` | `validateFailed` | A check failed, or the validation did not report (the client's own findings `profileValidateDidNotReport` and `profileValidateExitedNonzero`, which are in `advisoryDetails`). The repair points at the failures' own repairs there. | `validate`: the same code, `failed`, 70. |
| `controllerStart` | `controllerStartFailed` | The submission failed, or printed no job id, or the job was submitted and the queue showed it neither queued nor running when the site was read again, twice ("A step that reported success and is asked for again", below). | `controller start`: the same code, `failed`, 70, for the first two. It reports the step's own result and makes no plan afterwards, so it has no answer for the third. |
| `controllerStart` | `controllerEndedBeforeServing` | The controller job this Mac last recorded for the site ended before serving, and `ensure` submits none to replace it ("A controller job that ended before serving", below). The step was not taken. The one exception is an invocation that submitted the job, took another step, and then found the job ended: its message ends "; this invocation submitted the job". | A person starts the next controller with `controller start`, which submits because it was typed. An agent stops and shows the person the answer. `plan`, `status`, and `diagnose` answer `failed`, 70, for such a job where `ensure` would, and `controller status` does always. |
| `tunnelOpen` | `tunnelOpenFailed` | The forward could not be opened: a port held by a listener that no record names, or that only another site's command-line record names, a port held by another site's forward through which a server answers, a port held by a forward of the Mac app that points somewhere else or serves another site, a stale forward that could not be cancelled, no free local port, or an `ssh -O forward` that failed. | `tunnel open`: `degraded`, 13, with no `error`. |
| `registerConnection` | `registerConnectionFailed` | The token was read from the site and the Keychain did not take it, the server refused the stored token (HTTP 401), something answered that is not this server in working order and that waiting does not change, the URL cannot be used (a host name that cannot be found, or a secure connection or a certificate that was not accepted), or the registration could not be saved. | There is none: `connect` is this step's verb. |

`connect` has no permission to push, to apply a bootstrap, or to submit a
controller, and stops at those as boundaries (`needsApproval`, 11). The steps
it runs, and can fail at, are the bootstrap plan, the validation, the forward,
and the registration.

A wait and a boundary are not failures. These answer as they always did:

| What stopped the command | `state`, exit |
|---|---|
| The site's configuration is invalid. | `blocked`, 64 |
| The SSH login is needed. | `needsHumanAuthentication`, 10 |
| A permission flag is missing. | `needsApproval`, 11 |
| A controller job is queued, or is running and has not published its node. | `pending`, 12 |
| The scheduler could not be read, so no second controller is submitted. | `degraded`, 13 |
| Another operation holds the site. (`cluster controller start`, `cluster controller stop`, and `cluster controller adopt` answer the same way since 0.9.25: see below.) | `failed`, 70, `operationInProgress` |
| A bootstrap job is still pending when the poll ends. | `planned`, 0 |
| The server asks for a token, and the token cannot be read from the site yet (`connect` and the last step of `ensure`). | `planned`, 0 |

Four more are not failures either, and have an answer of their own since
0.9.25. Each used to answer `planned`, exit 0, with the next action `cluster
ensure`, and a repeat answered the same for as long as it was asked. None
carries `error`. `nextAction.verb` is the command that was typed (`cluster
ensure` or `cluster connect`), and `nextAction.detail` says what to do.

| What stopped the command | `step` | `state`, exit | `retryAfterSeconds` |
|---|---|---|---|
| The server asks for a bearer token (HTTP 401), and none is stored for the site on this Mac. | `registerConnection` | `needsHumanAuthentication`, 10 | none |
| Nothing answers at the endpoint when the registration asks (refused, timed out, reset), or what answers says to come back later (HTTP 408, 429, 502, 504, and a 503 that is not the engine's own): the server may still be starting. | `registerConnection` | `degraded`, 13 | 15 |
| A step ran in this invocation and reported success, and the plan made after it asks for the same step again. The step is `pushCode`, `bootstrapPlan`, `validate`, `tunnelOpen`, or `registerConnection`. For `bootstrapApply` and `controllerStart` the same sequence is a failure. | that step | `degraded`, 13 | 15 |
| The port is held by the Mac app's forward, which points at this site's server, and the server does not answer yet. | `tunnelOpen` | `degraded`, 13 | 15 |

**A token that is not stored.** This is a site reached directly: an SSH
site's token is read from the site by the registration step. The message says
that the server asks for a bearer token and that none is stored for the site
on this Mac. It does not say that a token was rejected, which is the failure
of a token that is stored. Nothing changes by waiting, so there is no
`retryAfterSeconds`, and `nextAction.requiresHuman` is `true`. The detail
names the act: save the server's token in the Mac app (select the site in the
Compute menu, choose Edit for it in the same menu, enter the token in the
"bearer token" field, and press Connect), then repeat the command. The app
saves the token in the Keychain under the name the command line reads.
Pressing Connect also makes that server the app's active machine. The command
line has no verb that stores a token.

The repeat is run from a terminal a person is at. macOS asks before a program
other than the one that saved a token may read it, with the Keychain's own
prompt, and a person has to allow it. Where the Keychain holds a token for the
site and the read of it gave nothing, the message says that, and the detail
says only this: run the command again from a terminal a person is at, and
allow the read. It does not say to save the token again in the app, because
the new item would be the app's again.

This answer is for HTTP 401, which is what the engine answers for a missing or
wrong token. A 403 is not a token matter: see the next passage.

**An endpoint that does not prove its identity.** The registration asks the
endpoint to describe itself before it saves anything, and an open port is not
a connection. A probe that did not get the engine's description of itself is
sorted once, and the answer follows the class:

| What came back | The answer |
|---|---|
| HTTP 401, with a token stored. | `failed`, 70, `registerConnectionFailed`: "the endpoint rejected the stored bearer token". |
| HTTP 401, with no token stored. | `needsHumanAuthentication`, 10: the passage above. |
| Nothing at the connection (refused, timed out, reset, lost), HTTP 408, 429, 502, or 504, or an HTTP 503 that is not the engine's own. | The wait in the table above: `degraded`, 13, 15 seconds. The server may still be starting, or what stands in front of it says that it is not there yet, or is busy. |
| Any other HTTP status (a 403 among them, with or without a token stored), the engine's own HTTP 503, a 2xx that is not the engine's description, an answer that is not HTTP, a redirect that does not end or leads nowhere, or an answer that asks for a sign-in. | `failed`, 70, `registerConnectionFailed`. Waiting does not change it. |
| A host name that cannot be found or resolved, a secure connection or a certificate that was not accepted, or a URL that cannot be used at all. | `failed`, 70, `registerConnectionFailed`. Waiting does not change it, and the repair points at the URL in the site profile. |

The engine's own 503 is a `{"detail": …}` body whose detail names one of the
engine's settings (`STEERLAB_…`): the engine answers it where its token is not
configured. The shape alone does not make a 503 the engine's, because other
applications answer `{"detail": …}` too, so any other 503 is the wait.

A 2xx is the engine's description only where it carries `serverVersion` as a
string, which every released engine sends. Before 0.9.25 any JSON object in a
2xx was taken for the description, so `{}` from something else proved the
identity, the endpoint was registered, and the site read `ready`.

A 403 is the engine refusing for another reason than the token (a peer that
is not on loopback where the server authenticates nothing, a host header, a
cross-site request), or a proxy's refusal. It is never answered as a rejected
token, and never with "save the token". The observation and the plan follow
the same rule. `serverHTTP` reads `authFailed` for a 403, because a server
answered, and `bearerToken` stays `present` for a stored token and `absent`
for none: it reads `rejected` only for a 401. The plan's reason for the
registration does not say that the token was rejected, and on an SSH site the
registration does not read the site's token again because of a 403. Where no
token is stored, it still reads the site's token, stores it, and shows it to
the endpoint, behind a 403 as behind a 401: a refusal is a server that
answered, and only an endpoint sorted as not this site's server (below) is
given the failure with no token read.

The message of the failure says what answered: the status, and the body on
one line, cut to 200 characters. Where the body is a `{"detail": …}` object
and nothing else, as the engine's own refusals are, the detail is what is
quoted. For a 503 it says what is not configured, and for the 403 of a peer
that is not on loopback it says that the server has no authentication
configured (`STEERLAB_AUTH_MODE=none`). A body is not quoted where it holds
the token the probe sent, or has the shape of a credential, or holds a `NAME=`
whose name looks like a secret. In a `{"detail": …}` body, one kind of name
does not count for that last test: a setting of the engine's own
(`STEERLAB_…`) that is not a secret's name, as `STEERLAB_AUTH_MODE` is. For
an answer that is not HTTP, a redirect, and a request for a sign-in, the
message says which it is. The repair says where to look, and ends with
the command to repeat. The wait says the same places in its next action, for
a repeat that keeps answering the same.

Where to look: for a site whose controller is a job, `cluster status --site
<id>` (the `controller`, `tunnel`, and `serverHTTP` layers) and `cluster
controller logs --site <id>`; for another SSH site, `cluster status --site
<id>` and the server on the site; for a site reached directly, the URL in the
site profile, which `cluster sites show --site <id>` prints, and the server at
that URL.

What answered is kept in the observation too: the `serverHTTP` layer reads
`identityMismatch (HTTP 404: Not Found)` where something else answers,
`unreachable` where nothing does, and `authFailed` for a refusal (HTTP 401 or
403).

On an SSH site the forward stands between this Mac and the server, and the
forward step comes first, whether or not a token is stored:

- Nothing answers behind a forward that is up. The plan asks for the forward
  to be repaired, the forward opens, and the plan asks for it again. That is
  the wait of the next passage, at `tunnelOpen`, and it names the `serverHTTP`
  layer and its reason, because the forward itself reads `up`.
- Something else answers behind a forward that is up. The forward step
  settles whose listener it is, and leaves a forward that is this command
  line's own, or the Mac app's and pointing at this site's server, as it is:
  cancelling it and installing it again would change nothing. The registration
  step then gives the failure above, `registerConnectionFailed` at
  `registerConnection`, as on a site reached directly. It gives it from what
  the observation already got. The step does not ask an endpoint that was
  sorted as not this site's server again, reads no token from the site for
  it, and stores none. So the answer is the failure with a token stored or
  without one, and whether or not the site's token can be read. Before 0.9.25
  this answered `planned`, exit 0, with the next action to repeat, and every
  repeat cancelled the forward and installed it again.

This command line's own forward record is believed for that only where the SSH
master for its host is alive. Nothing clears a record when its master dies, so
the record can be an old one, with something else on the port since. The
forward step then tries to cancel the forward the record names and to install
it again, and where the cancel fails the answer says so.

**A step that reported success and is asked for again.** A step is not run
twice in one invocation. Where a step ran, reported success, and the plan made
from the site as it reads afterwards asks for the same step again, the answer
depends on what a repeat of that step costs.

- **Five steps wait:** `pushCode`, `bootstrapPlan`, `validate`, `tunnelOpen`,
  and `registerConnection`. The answer is `degraded`, 13, with
  `retryAfterSeconds` 15 and no `error`. The message names the step, the
  plan's reason for asking again, and the step's layer with what it reads
  now: "the pushCode step ran in this invocation and reported success, and
  the plan made after it asks for the same step again: no server payload is
  deployed at this site [payload: absent]". The detail says that a repeat
  runs the step again and what that does, and to read the layer with
  `cluster status` where a repeat keeps answering the same. Repeating one of
  these steps costs nothing on the site, and the layer is often only slow to
  show the step's result. The usual case is a forward that opened onto a
  server that is still starting. For that one the forward's own layer reads
  `up`, so the message names the layer that says why, "[serverHTTP:
  unreachable (…)]", and the detail says that the forward is up, that the
  server behind it does not answer yet, and where to look.
- **Two steps fail:** `bootstrapApply` and `controllerStart`. The answer is
  `failed`, 70, with `bootstrapApplyFailed` or `controllerStartFailed`, no
  `retryAfterSeconds`, and no `nextAction`. Every run of one of these steps
  submits a scheduler job (or, for a bootstrap on the SSH host, runs the
  whole bootstrap again). An interval would tell an unattended caller to
  repeat, and each repeat that still found the layer as it was would spend
  another job. So a person looks first. The message is the same sentence,
  with the job where the step ran as one: "the controllerStart step ran in
  this invocation and reported success (controller job 5151), and the plan
  made after it asks for the same step again: controller job 5151 ended
  (FAILED) without having been seen serving; `cluster ensure` and `cluster
  connect` submit no job to replace it, and a person starts the next one with
  `cluster controller start` [controller: ended before serving (5151
  FAILED)]".
  The repair says, in this order: read the layer with `cluster status --site
  <id>`; where it now shows the step's result, a repeat goes on from there
  and does not run the step; where it does not, find out why before a
  repeat, and where to look (the bootstrap job's log and status file on the
  site, or `cluster controller logs --site <id>`); then the command to
  repeat, what a repeat does, and what a repeat before the cause is
  corrected does. For a bootstrap, that is one more job. So it is for a
  controller job that the scheduler or a person ended (`CANCELLED`, say)
  where the site's accounting could not say how long the job ran, and the
  repair says that it could not. For a controller job that ended on its own,
  that the queue does not show, or that was ended from outside after a run
  of seconds, a repeat submits nothing ("A controller job that ended before
  serving", below). The repair for that job says so, says that starting the
  next controller is a person's decision and that an agent stops and shows
  the person the answer, and names `cluster controller start --site <id>`.
  (Where the accounting does not show the job yet, the answer is not this
  failure but a wait: "The accounting behind the queue", below.)

Before either failure the site is read a second time, after a pause of at
most three seconds. The view of a site can be late: a queue may not show yet
the job it has just taken, and a login node may not show yet a file that a
compute node wrote. Where the second reading no longer asks for the step, the
command goes on as the plan says. A controller job that now shows as queued is
then the wait for that job (`pending`, 12). Where the second reading still
asks, the answer is the failure.

For the bootstrap this is a job (or a run on the SSH host) that ended with
an ok verdict, on a site whose environment file does not source at either
reading. For the controller it is a job that the queue shows as ended, or does
not show at all, at both readings. Where the queue does not show it at all,
the message is a sentence of its own: "the controllerStart step ran in this
invocation and reported success (controller job 5151), and the queue has not
shown that job at either of two readings since [controller: ended before
serving (5151 not in the queue)]; the queue may not show job 5151 yet". A
queue goes on showing an ended job for some minutes, so a job that is not
shown is more likely not shown yet than gone. The repair begins "The queue
may only be late in showing the job", and its first step is to read the
`controller` layer again after a minute.

Only this sequence has these answers: a step that ran earlier in the
invocation, with another step since, answers as the plan does, and a
controller job that is still queued or running after its submission is the
wait for that job (`pending`, 12).

**One operation at a time for a site** (0.9.25). `cluster controller start`
(with `--render-only` too), `cluster controller stop`, and `cluster
controller adopt` take the site's lifecycle lock, which `ensure` and
`connect` hold while they run. While
another of these holds it they run nothing on the site, and answer `failed`,
70, with `error.code` `operationInProgress` and the repair `cluster status`.
The message names an operation only where a record shows one running, which
is an `ensure` or a `connect`, and says that the records show it so (an
`ensure` that was interrupted leaves such a record): the three `controller`
verbs record nothing until they end, and while one of them holds the lock
with no such record the message says that the lock is held and that no
operation is recorded yet. (The newest
unfinished record was named, which can be an `ensure` that ended waiting
some days ago.) `controller stop` takes the lock before it reads which job
to stop, so it is refused while the lock is held even on a site with no
controller job recorded.
Before 0.9.25 they took no lock: a `controller start` beside an `ensure` that
was submitting a controller, or beside another `controller start`, could find
no job in the queue and submit a second one, and an adoption recorded while
an `ensure` was running stood in front of a job that `ensure` submitted
after it (the records are read newest first, by when their invocation
started). The verbs that only read (`status`, `plan`, `diagnose`,
`controller status`, `controller logs`) take no lock and are always
answered.

**A record that cannot be saved is a failure** (0.9.25). `ensure` and
`connect` write a record of each invocation on this Mac, and every later
judgement of the site reads those records. Where the record cannot be written
at the start, nothing is run on the site, and the answer is `failed`, 70,
with `error.code` `storeUnwritable`. Where it cannot be written after a step,
or at the end, the invocation stops there with the same code, and where the
record names a job, `error.reason` ends with it: "; the record that could not
be saved names controller job 5151. Once the store is writable, and before
`cluster ensure` is repeated, see whether these records name the job
(`steerlab-cli cluster controller status --site <id>`), and where they do
not, record it with `steerlab-cli cluster controller adopt --site <id>
--job-id 5151`: a repeat that does not know of the job may submit a second
controller". For a bootstrap job the ending says to look for the job in the
site's queue before a repeat, which would submit another. `cluster
controller start` answers the same way where the record of its submission
was not saved. `cluster controller adopt` answers `storeUnwritable` where its
record was not saved, and says to run the same command again once the store
is writable: the record is the whole of what an adoption does. `cluster
controller stop` answers `storeUnwritable` where its record was not saved,
with what the stop did in `error.reason` ("What the stop did: cancelled
controller job 5151"). Without the record, `ensure` judges the job as though
it had not been stopped, and a job that no invocation saw serving then reads,
inside its time limit, as one that ended on its own, so the answer says to
repeat the stop while the queue still shows the job, which records how it
ended. A stop whose cancel command failed keeps its own answer. Every answer
with `storeUnwritable`
carries `changed: false`, which says nothing of the site here: a job may have
been submitted or cancelled, and `error.reason` says which. Before 0.9.25 these
saves ignored a failure: the command answered as though the record had been
written, and a repeat that did not know of the job could submit a second one. The other single-step verbs still
ignore a failed save of their own records.

**A job recorded seconds ago that the queue does not show yet** (0.9.25). A
queue can be late in showing a job it has just taken (a queue command that
answers from a cache, say). For 60 seconds after this Mac's records first name
a controller job, `cluster controller start` and `cluster controller status`
do not take a queue that does not show the job at its word: the start submits
nothing and answers `degraded`, 13, with `retryAfterSeconds` 15 ("the existing
controller's state could not be read (the queue does not show controller job
5151, which these records first named 5 second(s) ago, and a queue can be late
in showing a new job) — an unproven death never licenses a resubmit"), and
the status answers `degraded`, 13, with the same reason in its `controller`
layer. Before 0.9.25 the start read such a job as one that had ended and
submitted a second controller, and the status answered `failed`, 70. A job
that `cluster controller stop` ended from this Mac, and one that an
invocation saw ended, is not waited for. After the 60 seconds both verbs
answer as before. `cluster ensure` is unchanged: over a job that another
invocation submitted and that the queue does not show, it submits nothing and
answers as for a job that ended before serving, and for a job it submitted
itself it reads the queue a second time.

**A controller job that is there under another word** (0.9.25). The queue can
show a job under a word that is neither queued (`PENDING`, `CONFIGURING`),
running (`RUNNING`, `COMPLETING`), nor an end: `SUSPENDED`, `STOPPED`,
`REQUEUED`, `REQUEUE_HOLD`, `REQUEUE_FED`, `RESIZING`, `SIGNALING`,
`SPECIAL_EXIT`, `RESV_DEL_HOLD`, `STAGE_OUT`, `REVOKED`, or a word this
build does not know. (The queue's line is a state word, of letters and underscores,
and then the separator the format asks for. A line that is anything else,
such as a login banner printed in front of the answer, is passed over. An
answer that has lines and no such line is a queue that could not be read,
which licenses no submission and records no stop, and the answer shows the
first of those lines: "the queue's answer holds no line that gives the job's
state (it begins: …)". An answer in which two such lines give different
states is not read either, as where a login script prints a table of its own
in that shape: which line is the queue's is not known, and the answer shows
both.) Such a job has
not ended, and no controller is submitted beside it:
`ensure` and `connect` answer `pending`, 12, at the `controllerWait` step,
with or without `--allow-controller-start`, `retryAfterSeconds` 30, and the
word as `schedulerState`. The message is "the queue shows controller job 5151
as SUSPENDED, which is not an end: the job is still there, so no controller is
submitted beside it. This is a wait, not a failure; `cluster controller stop`
ends the job where a new one is wanted". `cluster controller start` submits
nothing either ("controller job 5151 is already SUSPENDED — not submitting a
second", `pending`, 12), and `cluster controller status` answers `pending`,
12. The `controller` layer reads "in the queue (5151 SUSPENDED)". Before
0.9.25 such a job was read as one that had failed: `ensure` asked for
`--allow-controller-start` (`needsApproval`, 11), with the flag it submitted
a second controller beside the first, `cluster controller start` did the
same, and `cluster controller status` answered `failed`, 70. The words that
are ends are `BOOT_FAIL`, `CANCELLED`, `COMPLETED`, `DEADLINE`, `FAILED`,
`NODE_FAIL`, `OUT_OF_MEMORY`, `PREEMPTED`, and `TIMEOUT`. (`REVOKED` is a
federated job's copy on one cluster, withdrawn there because a sibling
cluster started the job. The job's work has not ended.)

**A controller job that ended before serving.** `ensure` and `connect` submit
no controller job to replace one that never got as far as serving. Such a job
most likely ended for a reason that a new job would meet too (an environment
file that does not source, a token that is not exported, or a server that
does not start), and a caller that repeats `ensure --allow-controller-start`
would spend one job on every repeat: one invocation would see the new job
queued and answer `pending`, and the next would find it ended and submit
another.

- **Which job.** The controller job that the command line's records on this
  Mac name last, where no `ensure` or `connect` on this Mac saw it running
  with this site's server answering (and `controller adopt` did not adopt it
  in that state), and one of these holds:
  - the queue shows that it ended on its own: `FAILED`, `OUT_OF_MEMORY`, or
    `COMPLETED`;
  - the queue no longer shows it, and an `ensure`, a `connect`, or a
    `controller stop` on this Mac saw it in one of those three states while
    the queue still showed it. A queue forgets an ended job after some
    minutes, and the records do not;
  - the queue does not show it, no invocation saw how it ended, `controller
    stop` did not end it from this Mac, and its time limit cannot have passed
    since it was recorded. A job that could have run to its limit is taken
    to have done so. The limit is read from the site profile as it is saved
    now: 24 hours, or the partition's cap where that is shorter, or the value
    the profile declares for the controller job. A `--time` or `-t` among the
    controller job's own extra `sbatch` options (`controllerJob.extraSbatch`)
    is the limit where there is one (0.9.25): those options are written after
    the header's `--time`, and `sbatch` takes the last value. Before 0.9.25
    it was not read, and such a job was judged by the header's limit. A limit
    of zero, which Slurm reads as no limit, is never taken to have passed,
    and neither is one that is not a length of time (`UNLIMITED`).
  - something outside the job ended it, and it ran for less than five
    minutes (after 0.9.25). The queue shows it as `CANCELLED`, `TIMEOUT`,
    `PREEMPTED`, `NODE_FAIL`, `BOOT_FAIL`, or `DEADLINE`, or no longer shows
    it and an invocation on this Mac saw it in one of those states, and
    `controller stop` did not end it from this Mac. Such a word says nothing
    of the job itself, so how long the job ran decides. A job that was ended
    within minutes of starting was ended at startup (a site rule that
    cancels it, an account limit, a node that fails each job it is given),
    and a new job would most likely be ended the same way. The run time is
    read from the site's accounting, for that job alone, with the accounting
    command the site profile declares (`sacct` where it declares none; a
    command that is not one executable name or path is not run): `sacct -n
    -X -P -j <job> -o JobID,State,ElapsedRaw`. Only the job's own row is
    read, and only where its state is an end. A job that ran for five
    minutes or more is left as the scheduler gave it, and a new job may
    follow it. So is one whose run time could not be read (the command
    fails, the row gives no whole number of seconds, or the rows for the job
    do not agree): an answer that was not given is not taken for a short
    run, and the advisory `controllerRunTimeUnread` says that it was not
    read. An accounting that does not show the job as ended yet is neither:
    see "The accounting behind the queue", below. `ensure` and `connect`
    record the run time they read, with how the job ended, so it is asked
    for once: a later invocation reads it from the record, and an
    accounting that fails later does not undo it. `cluster controller
    start` and the tunnel verbs do not ask the accounting.
- **The answer.** `failed`, 70, with `error.code`
  `controllerEndedBeforeServing`, no `retryAfterSeconds`, and no
  `nextAction`, with `--allow-controller-start` or without it. It does not
  ask for that flag. Nothing is submitted. A repeat answers the same and
  submits nothing, until a person starts a controller. (For a job that no
  invocation saw ended, that holds until its time limit has passed since it
  was recorded. From then on it is a job that may have run to its limit, and
  at most one new job follows it.) The message is "controller job 5151 ended
  (FAILED) without having been seen serving; `cluster ensure` and `cluster
  connect` submit no job to replace it, and a person starts the next one
  with `cluster controller start` [controller: ended before serving (5151
  FAILED)]", or, for a job the queue does not show and no invocation saw
  ended, "the queue does not show controller job 5151, which was never seen
  serving, and too little time has passed for it to have run to its time
  limit; …". Where how long the job ran is what decided, the message says it:
  "controller job 5151 ended (CANCELLED) after running for 40 seconds without
  having been seen serving; …", or "… ended (CANCELLED) within a second of
  starting, or before it started to run, without …" for a job to which the
  accounting gives no second (it does not say which of the two it was), and
  the answer carries the run time as `controllerRunSeconds`. The operation
  record keeps the code and the repair, and records the step as skipped.
- **The accounting behind the queue** (after 0.9.25). A site's accounting
  can be minutes behind its queue, and it usually is for a job that has just
  ended: it gives no row for the job yet, or a row that still reads
  `PENDING` or `RUNNING`. Such a figure is not one to judge by (a pending
  row gives zero seconds for a job that ran). `ensure` and `connect` then
  neither submit a job nor fail. The answer is a wait: `degraded`, 13, at
  the step `controllerWait`, with no `error`, with `retryAfterSeconds`, and
  with the advisory `controllerRunTimeAwaited`. It asks for no permission
  flag, and a repeat asks the accounting again. The message is "controller
  job 5151 ended (CANCELLED) without having been seen serving, and the
  site's accounting does not show yet how long it ran (the accounting gives
  no row for the job). How long it ran decides whether a new job may follow
  it, so none is submitted yet. This is a wait, not a failure: a repeat asks
  the accounting again, and `cluster controller start`, which a person
  types, starts a controller without waiting". `cluster diagnose` and
  `cluster status --refresh` answer the same wait. `cluster plan` and a
  plain `cluster status` stand at the validation they do not run, list the
  `controllerWait` step, and carry the advisory. `cluster controller status`
  answers for the job as the queue shows it, with the advisory: `failed`,
  70, or, once the queue no longer shows the job, `planned`, 0, with the
  next action `cluster controller start`.

  The wait has an end: the site profile's
  `scheduler.slurm.accountingVisibilityGraceSeconds` (600 where the profile
  does not say), counted from the first `ensure`, `connect`, or `controller
  stop` on this Mac that recorded the job as ended. After that the run time
  is one that could not be read: the advisory is `controllerRunTimeUnread`,
  its reason ends with the seconds waited (", 640 seconds after these
  records first showed the job as ended"), and a new job may follow. A
  profile whose grace is zero is not waited for. `status`, `plan`, and
  `diagnose` record nothing. So where none of those three verbs has recorded
  the job as ended, the count has not begun, and the verbs that only read go
  on answering the wait for as long as the accounting does not show the job;
  the advisory's repair names `ensure` for that reason. On a site that ends
  every controller at startup, a caller
  that repeats `ensure --allow-controller-start` gets no new job while the
  accounting is behind, none once it shows the short run, and, where the
  accounting never shows the job at all, at most one new job per grace.
- **A step that comes before the controller is answered first.** `ensure`
  takes the steps in order, and a push or a bootstrap may be the correction,
  so this answer is given once those steps are done. Where a push or a
  bootstrap lacks its flag the answer is `needsApproval`, 11, for that step,
  and where a step fails (a validation, say) it is that step's failure,
  under its own code. The message of an answer for an earlier step ends
  "; behind that step, controller job 5151 ended (FAILED) without having
  been seen serving; …", so taking that step is not mistaken for all that
  remains. Where the step failed, `error.reason` ends the same way, and
  `error.repairAction` is the step's own: the repeat it ends with answers
  for the controller once the step's cause is corrected.
- **The repair is a person's decision.** The exit code is 70 and not 10,
  which is kept for the SSH sign-in and for a credential, so the repair says
  it in words, and says it about the person and the agent and not as steps
  for whoever reads it: an agent stops here, and shows the person this
  answer and what `cluster controller logs --site <id>` prints. The person
  corrects the cause on the site or in the site profile, and starts a
  controller with `cluster controller start --site <id>`. That verb submits
  one job because it was typed, whatever the last job did, and its answer
  says which job the new one replaces. `ensure` then goes on from the job
  that is queued or running. Where the queue does not show the job, no
  cause is known yet, and the repair says to find out first how the job
  ended (the site's accounting, or the files the job wrote). Where a
  controller for the site is already running that these records do not name
  (one started by hand, or by the Mac app), the person records it with
  `cluster controller adopt --site <id> --job-id <id>` instead, and starts
  none.
- **Where the cause is.** A controller job writes its log to
  `runs/steerlab-serverd.<job>.out` under the workspace root, and its error
  stream to `steerlab-serverd.<job>.err` beside it. What stops a job at
  startup is written to the error stream: an environment file that is not
  found, a server profile that does not match, a token that is not
  exported, a shell error, a server that does not start. For such a job the
  log holds a line or two, or none. `cluster controller logs` reads the end
  of both files (0.9.25; before it, the log alone).
- **Where else it shows.** The `controller` layer reads "ended before serving
  (5151 FAILED)" or "ended before serving (5151 not in the queue)". In a plan
  the `controllerStart` step has the gating label `withheld` and no
  permission flag. `cluster plan`, `cluster status`, and `cluster diagnose`
  give this answer where `ensure` would, with the same sentence: where the
  step is the plan's next one,
  `cluster plan` answers `failed`, 70, with the same code and repair, and
  `cluster status` and `cluster diagnose` answer `failed`, 70, with no
  `error` and the next action `cluster controller logs`. Where a validation
  that the verb did not run stands in front of the step (`plan`, and
  `status` without `--refresh`, run none), the answer is the same one, and
  its message ends "; `cluster ensure` validates the site profile first, and
  gives this answer where that passes". Where another step stands in front
  (a push, a bootstrap, a validation that failed), the answer is for that
  step, with the "; behind that step, …" ending. Its state is the reporting
  verb's own, as before 0.9.25, and can differ from `ensure`'s. `cluster
  status` and `cluster diagnose` judge with every flag and take no step: a
  push that `ensure` answers `needsApproval`, 11, for want of its flag is
  `planned`, exit 0, for them, and so is a validation that failed, which
  `ensure` answers `failed`, 70. For them it is a step to take again.
  `cluster plan` judges with the flags it was given, and answers
  `needsApproval`, 11, for a flag it lacks, as `ensure` does. (The three
  also name the first step that would be taken, so with no environment on
  the site they name `bootstrapPlan` where `ensure` names `bootstrapApply`.)
  `cluster controller status` answers `failed`, 70, with the next action
  `cluster controller logs`.
- **Jobs that are started again as before**, where the caller passes
  `--allow-controller-start`:
  - one that served and then ended, however it ended;
  - one that the queue shows, or that an `ensure`, a `connect`, or a
    `controller stop` on this Mac saw, as ended from outside the job: at its
    time limit (`TIMEOUT`, `DEADLINE`), cancelled (`CANCELLED`), preempted
    (`PREEMPTED`), or on a node that failed (`NODE_FAIL`, `BOOT_FAIL`), after
    a run of five minutes or more, or after a run whose length the site's
    accounting could not give, or still did not show once its grace had
    passed (the fourth case of *Which job*, and "The accounting behind the
    queue", above).
    Where the queue has forgotten such a job and none of those three saw
    how it ended, it reads as the third case of *Which job*, above;
  - one that `cluster controller stop` ended from this Mac ("What a stop
    records", below);
  - one that no invocation saw ended, once its time limit has passed since
    it was recorded;
  - one that a record written before 0.9.25 first named. Those records do
    not say whether a job served or was stopped.

  Three kinds of job are therefore still followed by a new job on each
  repeat that passes the flag: one that something outside it ends at
  startup, every time, on a site whose accounting command fails or gives an
  answer that cannot be read (each answer then carries the advisory
  `controllerRunTimeUnread`); one that something outside it ends after five
  minutes or more, every time, with no `ensure` or `connect` having gone as
  far as the server while it ran (a caller that stops at `--target
  controller-running`, for example); and one that serves, is seen serving,
  and then ends, every time. Where the accounting answers and never shows
  the job, the first kind gets at most one new job per accounting grace. A
  site whose
  controller time limit is short also gets at most one new job per limit
  from a caller that repeats for that long over a job nobody saw end. The
  count of jobs in a row that were never seen serving (below) is said in
  every case.

  One kind of job that is not at fault is held back. A controller that was
  preempted, that lost its node, or that someone cancelled on the site,
  within five minutes of starting or while it was still queued, reads as one
  that was ended at startup, though the cause may never recur. An unattended
  `ensure` stops there, with this failure, until a person starts a
  controller with `cluster controller start`. Five minutes is about what the
  server needs to start and answer, and nothing shorter tells a job that was
  unlucky from one that a site rule ends every time.
- **Jobs in a row that were never seen serving** (after 0.9.25). Every
  answer that reads the controller (`ensure`, `connect`, `plan`, `status`,
  `diagnose`, and `controller status`) carries
  `controllersNotSeenServingInARow`: how many of the site's controller jobs
  in a row, the newest first, this Mac's records never saw serving. The
  newest job is not counted while it is queued or running, while the queue
  shows it under a word that is not an end (`SUSPENDED`, say), or while the
  queue cannot be read. A job that was seen serving ends the row, a job that
  `controller stop` ended from this Mac is passed over, and a job that a
  record written before 0.9.25 first named ends the row too. The count
  looks at the last 20 controller jobs the records name, so it does not
  exceed 20. At two or more the answer carries the advisory
  `controllersNotSeenServing` (in `advisories` as a sentence, and in
  `advisoryDetails` under the layer `controller`), whose repair is to read
  what the last jobs wrote before a controller is started again and again:
  `cluster controller logs` for the newest job the records name, and with
  `--job-id` for an earlier one. The count stops nothing, and changes no
  exit code. A job is seen serving only by `ensure` or `connect` run on this
  Mac as far as the server, or by `controller adopt` of a job that serves,
  so a job that served while none of them was run is counted, and the
  advisory says so. The field is omitted where the site has no controller
  job, where the records name none, and for `controller status --job-id` of
  a job other than the one the records name last.
- **What a stop records.** `cluster controller stop` reads the queue before
  it runs `scancel`, because `scancel` exits with zero for a job that has
  already ended. A job the queue shows as queued, running, suspended, or
  held was there to end: the stop is recorded, and `ensure` may start the
  next job. (For such a job the queue is read once, before the stop. One
  that ends on its own between that reading and the stop is recorded as
  stopped, and where no `ensure` or `connect` reads the queue while it still
  shows how the job ended, one new job follows it.) A job the queue shows as
  ended is answered "controller job 5151 had already ended (FAILED) before
  the stop; nothing was cancelled", and how it ended is recorded, which for
  `FAILED`, `OUT_OF_MEMORY`, and `COMPLETED` keeps `ensure` from starting
  another. A job the queue does not show is almost always one that ended some
  time ago, and a queue that is late in showing a job just submitted reads
  the same. So the queue is read once more after the stop, as it is where it
  could not be read (below), and what it shows then is answered in the same
  way. Where it does not show the job then either, the answer is "the queue
  did not show controller job 5151 before the stop or after it, which is a
  job that has ended or one the queue does not show yet; these records do
  not say that the stop ended it", and no stop is recorded. Those two
  answers carry `changed: false`, and the first carries the end state as
  `schedulerState`. A job the queue shows as `COMPLETING` or `STAGE_OUT`
  before the stop is already ending, which is how one that ended on its own
  looks for a moment (a burst buffer's stage-out starts when the job
  completes). The stop cancelled nothing: the answer begins "controller job
  5151 was already ending (COMPLETING) before the stop; nothing was
  cancelled", carries `changed: false`, and records no stop. The queue is
  read once more after the stop, and an end state it shows then is recorded
  and carried as `schedulerState` ("The queue shows the job as FAILED after
  the stop"). One it then shows as `CANCELLED` was cancelled by something
  other than this stop, so `ensure` judges it by how long it ran (the fourth
  case of *Which job*, above). Where the queue could not be read before the
  stop, or did not show the job, it is read once more after it. A job it
  then shows as `CANCELLED` is answered "cancelled controller job 5151; the
  queue could not be read before the stop, and it shows the job as CANCELLED
  after it" (or "the queue did not show the job before the stop, and …").
  The stop is recorded for it, with the end state (after 0.9.25; 0.9.25
  recorded the end state alone), so `ensure` does not ask how long the job
  ran, and may start the next one. (After a first reading that could not be
  read, a job that the site itself had cancelled before the stop reads the
  same, and the stop is recorded for it as well.) A job it shows under
  another end word
  was not ended by the stop, because a job that a stop ends reads
  `CANCELLED`: the answer is "the queue could not be read before the stop,
  and it shows controller job 5151 as FAILED after it; a job that a stop
  ends reads CANCELLED, so nothing was cancelled", with `changed: false`.
  The end state is recorded for it, and no stop is. A job the
  queue shows still queued or running after a first reading that could not
  be read, or that did not show it, was there to end, and the stop is
  recorded. Where the second reading says none of these, the answer says
  so, and no stop is recorded. After a first reading that could not be
  read, that answer begins "cancelled controller job 5151; the queue could
  not be read before the stop, and it does not show how the job ended after
  it, so these records do not say that the stop ended the job", and carries
  `changed: true`: the cancel command ran and ended with zero, and nothing
  that was read says that the job was not there. After a first reading that
  did not show the job, it does not begin that way, and carries `changed:
  false`, as the answer for a job that neither reading shows does: "the
  queue did not show controller job 5151 before the stop, and it shows the
  job as COMPLETING after it, which does not say how the job ended; these
  records do not say that the stop ended it". `ensure` then judges such a
  job by what the queue shows of it at its next reading: one the queue shows
  as cancelled is judged by how long it ran, as any job that something
  outside ended, and one it shows as ended on its own, or no longer shows,
  is answered as above where the job was never seen serving. (Before 0.9.25
  every stop whose `scancel` exited with zero answered "cancelled controller
  job N" with `changed: true`.)
- **What the records do not know.** Only the command line on this Mac writes
  them, and only `ensure`, `connect`, and `controller adopt` see a server
  answer. These jobs read as never seen serving, and where the queue shows
  one of them ended on its own, or ended from outside after a run of less
  than five minutes, or forgets it before its time limit has passed since it
  was recorded, the answer is this failure until `cluster controller start`
  starts the next one:
  - a job that served while no `ensure` or `connect` ran here (one that only
    the Mac app connected to, say);
  - a job that `ensure` only ever took as far as `--target
    controller-running`, which opens no forward and so reaches no server;
  - a job that was adopted before a forward existed, and that no `ensure` or
    `connect` reached afterwards. An adopted job is also dated from its
    adoption, and not from its start, so one that ran to its limit soon
    after being adopted is not taken to have done so;
  - a job whose server answered HTTP 401. That answer does not say whose
    server it was, so it is not counted;
  - a job that something outside it ended (cancelled on the site, preempted,
    lost with its node) while no `ensure`, `connect`, or `controller stop`
    on this Mac was looking, once the queue has forgotten it.

**A forward that is another site's** (after 0.9.25). Two SSH sites that are
used in turn can come to remember the same local port: the second opens its
forward on the port that the first one's closed forward left free. A SteerLab
server answers through that forward, and it is the other site's. Through
0.9.25 the command line read such a port as this site's forward. `tunnel
open` adopted it, the next reading asked through it with this site's token,
and the registration recorded the other site's server as this site's. Now,
before a listening port is read as this site's forward, the forward records
that name the port are read, and then the process that listens.

No other site's command-line record names the port, and no record of the
app's that goes through another host does: the port is read as before, and
no command is run. This is every site that is used alone.

Otherwise the process that listens is asked first, with `lsof -nP
-iTCP:<port> -sTCP:LISTEN -Fp`, which reads this Mac and makes no connection.
A forward that SteerLab opens is held by the SSH session for its host, and
`ssh -O check` gives that session's process id. So a record whose session is
a process that listens on the port is the record of the forward that is
there. A record is cleared when its forward is closed, and when another
site's forward is installed on its port: the install proves that the port
was free, so the record's forward is gone. Nothing clears it when its
forward goes with its SSH session. So this site's own record and another
site's can both name the port with both sessions alive, and the process that
listens tells them apart where the two go through different SSH hosts. In
order:

1. This site's own command-line record, whose session listens: the forward
   is this site's.
2. A record of the app's that leads to this site's server (the same SSH host
   and remote port, and the same node where the node is known), whose session
   listens: the forward is one to adopt.
3. Another site's command-line record, whose session listens: the forward is
   that site's, unless it leads to this site's server.
4. A record of the app's through another host, whose session listens: the
   forward is the app's, and serves another site.

Where no record's session is known to listen (`lsof` shows nothing, a
session's answer gives no process id, or what listens is none of them), the
records alone are read:

- This site's own command-line record names the port, and the SSH master for
  its host is alive: the forward is this command line's as far as the
  records say.
- Another site's command-line record names the port, the SSH master for its
  host is alive, and it does not lead to this site's server: the forward is
  that site's. Unless a record of the app's names the port, leads to this
  site's server, and has its master alive: that forward is one to adopt.
- Otherwise, every record of the app's that names the port goes through
  another host, and the SSH master for one of them is alive: the forward is
  the app's, and serves another site.

A forward that is another site's is `conflicted` in `cluster tunnel status`
(`degraded`, 13, with no `retryAfterSeconds`) and in the `tunnel` layer of
`status` and `plan`, with whose it is: "another site's forward: this command
line's forward to node7:8080 through other.example.edu, whose SSH session is
what listens on the port". Where the records alone say so, the sentence ends
"whose SSH session is alive". No endpoint is taken
from it, so nothing is asked through it with this site's token: the
`serverHTTP` layer reads `unreachable`, `cluster controller adopt` verifies
the job by the queue alone, and a `remote` verb given `--site` answers
`siteNotConnected` (13), "127.0.0.1:8718 is held by something else (…)".
`ensure`, `connect`, and `tunnel open` do not adopt it, and do nothing to it,
whatever answers through it. `ensure` and `connect` answer `failed`, 70,
`tunnelOpenFailed`, and `tunnel open` answers `degraded`, 13:
"127.0.0.1:8718 is held by another site's forward: … . A SteerLab server
answers through it, and this site's server is at c4-15:8080 through
login.test. The forward was not adopted for this site, and was left as it
is." The second sentence says what answered: a SteerLab server, a server
that refuses a request made without a token, something that "is not a
SteerLab server in working order", an HTTP answer that a wait may change
("No SteerLab server answers through it", with the status), or "Nothing
answered through it". For
another site's command-line forward the message goes on to what frees the
port, and `tunnel open` gives no `retryAfterSeconds`. For the app's forward
the repair is the act in the app (below), and where no SteerLab server
answers through it the words are the ones below.

A record of this site's own that names such a port is a leftover. It is not
called this site's forward, it is not read as a stale forward of this site's
where it names another node than the controller is on, and `open` does not
cancel it. (Before, with this site's SSH session alive, `tunnel open`
answered `ready` for an answer that is not a SteerLab server, "the forward …
is this command line's own", and tried the cancel where nothing answered or
the record named another node.)

What frees the port. Each SSH site has a local port of its own, a hash of
its host in 8700 to 8899, and comes to remember another only by opening its
forward on one. Two sites stop meeting on a port once the one that is not on
its own port forgets it, and `cluster disconnect` is the verb that clears
the port a site remembers. (`cluster tunnel close` alone leaves it
remembered, and the two sites would change places.)

- The port is not this site's own: the message names `cluster disconnect`
  for this site, after which a repeat opens this site's forward on another
  port. The other forward stays as it is.
- The port is this site's own: the message names `cluster disconnect` for
  the site that forward serves, which closes that forward and clears the
  port that site remembers. Where the records are all that says the forward
  is that site's, the sentence begins "Where that forward is what holds the
  port".

`cluster tunnel close` and `cluster disconnect` for a site whose remembered
port another site's forward holds still try the cancel. It names this site's
exact forward on this site's own SSH session, so it removes nothing of
another site's. Where it removes nothing, the answer is `ready` (exit 0):
"<site> has no forward of its own on 127.0.0.1:8718 to close: the port is
held by …, and that forward was left as it is". `disconnect` clears the
registered endpoint as it always does. Before, both answered `degraded`, 13,
"was not removed", with an interval.

What this does not settle:

- The site's own forward is not opened on another port in the same
  invocation. `ensure`, `connect`, and `tunnel open` answer the conflict, and
  the message names the `disconnect` that ends it.
- Two sites whose own ports are the same (the hash has 200 values) cannot be
  connected at once: the forward step does not move to the next free port
  while another site's forward holds the port.
- Where the process that listens cannot be read, and this site's own record
  and another site's both name the port with both SSH masters alive, this
  site's own record stands first, as it did through 0.9.25. The other site's
  server can then still be adopted, and asked with this site's token.
- Two profiles through one SSH host, to different remote ports, share one
  SSH session, so the process that listens does not say which of their
  forwards holds a port. A record is cleared when this version's command
  line installs another site's forward on its port, so the two records name
  one port only where the later forward was installed by an earlier version.
  There this site's own record stands first, and the other profile's server
  can still be adopted.
- Where what listens is none of the recorded sessions, the records are still
  read, and a site whose SSH session is alive is named though its session is
  not what listens. `cluster disconnect` for that site does not then free
  the port: `lsof -nP -iTCP:<port> -sTCP:LISTEN` shows what listens.
- Where the node is not known (`tunnel status`, `tunnel close`, `disconnect`,
  `controller adopt`, and a `remote` verb given `--site` ask without one), a
  record through this site's SSH host to the same remote port is read as
  leading to this site's server, whichever node it names. Two profiles of
  one host and port whose controllers run on different nodes are told apart
  by `status`, `plan`, `ensure`, `connect`, and `tunnel open`, which know the
  node.
- A listener that no SteerLab record names, such as a forward typed by hand,
  is still adopted where a SteerLab server answers through it.
- A record of the app's through this site's own host is not read as another
  site's, wherever it points. What answers through that forward is adopted,
  as before.

**The Mac app's forward.** The app and the command line each open a forward
for an SSH site, and each adopts the other's when a SteerLab server answers
through it. The command line keeps a record of the forwards it opened, and
the app keeps a record of its own in the app's preferences. Where nothing
answers as a SteerLab server through the listener on the remembered port, and
no command-line record names it, `ensure`, `connect`, and `tunnel open` read
the app's record. They only read it: they never cancel the app's forward and
never open a forward over it, and no answer of theirs tells anyone to close an
SSH session or to end a process.

The app keeps its record until it closes the forward itself, so a record can
outlive its forward. It is believed only where the forward can still be
there: the SSH master for the record's host is alive (`ssh -O check`, which
asks the control socket on this Mac and makes no connection), and no other
site's command-line record whose own SSH master is alive names the port. A
command-line record can outlive its forward too, so one whose master is not
alive does not stand in the way. Otherwise the app's record is passed over,
and the answer is the one for a listener that no forward accounts for. A
master is asked once in a command, however many records name its host.

- The app's record names this port, the same SSH host, and the node this
  site's server is on now: the forward is the app's and points at the right
  place. Where nothing answers through it, the server is most likely still
  starting. Under `ensure` and `connect` this is the wait in the table above.
  The message says that the forward is the Mac app's and that the server
  behind it does not answer yet, and a repeat adopts the forward once the
  server answers. Nothing needs to be closed. Where something else answers
  through it, waiting changes nothing: the forward is left as it is, and the
  registration says what answered (the passage on an endpoint that does not
  prove its identity).
- The app's record names this port and another node, or another remote port,
  on this site's host: `failed`, 70, `tunnelOpenFailed` under `ensure` and
  `connect`. The message says where the app's forward points and that this
  site's server is not there. The repair is an act in the app: choose
  Disconnect in the connection menu, the toolbar menu that shows the
  connection's state, and then repeat the command. Where that menu has no
  Disconnect, an earlier run of the app left the forward open, and the repair
  says how the app cancels it.
- The app's record names this port and goes through another site's host: the
  same failure. The message says that the forward serves another site, and
  the repair says what Disconnect does there: it ends the app's connection to
  that site through the forward, and frees the port.
- No record that can be believed names the port: `failed`, 70,
  `tunnelOpenFailed`. The message says that no SteerLab forward record names
  the listener, and what to do in order: find what listens on the port first
  (`lsof -nP -iTCP:<port> -sTCP:LISTEN`), and where it is an SSH session's
  forward, cancel that forward and leave the session open. Before 0.9.25 it
  said "close whatever holds the port". Where another site's command-line
  record names the port, the message says that, and where that forward
  points. With that site's SSH session alive, its forward is the likely
  holder of the port and is left as it is. With it not alive, that forward is
  not what listens, and the message goes on to the same steps.

`cluster tunnel open` answers a forward it could not open as `degraded`, 13,
with no `error`, and with the same messages. Where the app's forward points
somewhere else or serves another site, its `nextAction` names the act in the
app, and it has no `retryAfterSeconds`: a person has to act, and waiting
changes nothing.

A forward that is up and was left as it is, because what answers behind it is
not this site's server, is not a forward it could not open. `cluster tunnel
open` answers `ready`, 0, with the endpoint, and an advisory says what
answers. The advisory is a sentence in `advisories`, which the text output
prints as an `ADVISORY:` line, and the same finding in `advisoryDetails`:
layer `serverHTTP`, code `identityMismatch`, severity `warning`, what
answered, and the repair, which is to run `cluster connect --site <id>`. That
verb says what answered and where to look.

Two other verbs do close the forward to a site, whoever opened it: `cluster
tunnel close` and `cluster disconnect` cancel the forward by its
specification, and a forward the Mac app opened for the same site has that
specification. That is what they are for, and it is older than 0.9.25.

**A registration that could not be saved.** The last step saves the endpoint
it verified, in this machine's runtime cache. A save that fails is `failed`,
70, `registerConnectionFailed`, and the message says that the registration
could not be saved, with the error's words. The file is named by its last
path component, and never by its whole path. Before 0.9.25 the failure was
not noticed: the command said that the endpoint was registered and answered
`ready`, and the next command found no registration.

**Exit 255 is most likely a lost SSH session.** 255 is the exit code `ssh`
gives for a failure of its own, so a step whose command ends with it most
likely did not fail on the site. Its message says "The SSH session to the site
was lost, most likely: 255 is the exit code ssh gives for a failure of its
own.", in the single-step verb and under `ensure` and `connect`. Under
`ensure` and `connect` the repair is then about the session first: check it
with `steerlab-cli cluster auth status --site <id>`, authenticate again with
`steerlab-cli cluster auth open --site <id>` where it is not alive, and
repeat. Where the session is alive, the command itself ended with 255 (a
forward a live session refused, or a command on the site that ended so), and
the message says how its output ended. A repeat while the session is not alive
stops at the authentication step. For a controller submission that was cut off, the repair
also says to look in the site's queue for a job that was queued and not
recorded, and to record it with `controller adopt`, because a repeat that
finds none recorded submits another.

**A failed command's message says what the command said.** The messages of
`push`, `controller start`, `controller start --render-only`, `controller
stop`, a failed bootstrap dry run, a bootstrap that ran on the SSH host and
named no failed step, a bootstrap submission, and the push of the rendered
environment file keep the words they had (an exit code and a guess at the
cause) and end with the last line the command printed that says anything:
"sbatch did not report a job id (exit 1) — check partition/walltime/account
for this site. Its output ended: sbatch: error: Batch job submission failed:
Invalid account or account/partition combination specified". A line that has
the shape of a credential is not quoted, and the message says that it was left
out. The read of the token file quotes nothing: what that command prints is
the token. A script should match the beginning of these messages, or
`error.code`.

**`watch` does not exist in this cut.** Polling `ensure`/`status`
and honouring `retryAfterSeconds` is the v1 contract; a caller must always be
able to recover by repeating `ensure` after process exit, sleep, or network loss.
A `failed` answer is not one of those: a step ran and failed, and a repeat
before its cause is corrected fails the same way. Read `error.repairAction`
first. It says what to correct, the command to repeat, and what a repeat then
does.

#### 3.9.2 Targets and permissions

`--target` names a rung of the ladder; each implies every rung below it. Default
**`connected`**. Both spellings parse (`code-deployed` and `codeDeployed`):

```
authenticated → code-deployed → bootstrapped → validated
              → controller-running → connected
```

`ensure` executes only the transitions it has been **explicitly** authorized to
perform. There is deliberately no single `--yes`:

| Flag | Authorizes |
|---|---|
| `--allow-push` | deploying the server payload |
| `--allow-bootstrap` | the real bootstrap (the dry run needs no permission) |
| `--allow-controller-start` | submitting a controller job, where the last one recorded did not end before serving (§3.9.1) |
| `--open-auth-terminal` | opening the visible authentication Terminal |

`--open-auth-terminal` is spelled **without** `--allow-`;
`--allow-open-auth-terminal` is accepted as an alias. Note it is *not* implied
by the three mutation flags — opening a window is its own authorization.

#### 3.9.3 Machine protocol and exit codes

In `--json` mode stdout carries **exactly one** JSON document (schemaVersion 1),
human diagnostics go to stderr, and there are no ANSI sequences. Commands are
rendered as **argv arrays**, never shell strings. Every refusal carries a stable
`error.code`, a plain-language `reason`, and a concrete `repairAction`.

Always present: `schemaVersion`, `verb`, `state`, `changed`, `observedAt`,
`message`. Absent optionals are **omitted**, not emitted as null. Common
optionals: `operationID`, `siteID`, `siteName`, `target`, `step`,
`retryAfterSeconds`, `nextAction`, `endpoint`, `tokenAvailable`, `tokenSource`,
`serverBuild`, `schedulerJobID`, `schedulerState`, `schedulerReason`,
`controllersNotSeenServingInARow`, `controllerRunSeconds`,
`layers`, `plan`, `blockers`,
`advisories`, `advisoryDetails`, `sites`, `command`, `planHash`,
`planTranscript`, `environmentFile`, `bootstrapSteps`, `logPath`, `logLines`,
`logLineCount`, `logTruncated`, `errorLogPath`, `errorLogLines`,
`errorLogLineCount`, `errorLogTruncated`, `outputPath`, `operations`,
`preview`, `error`.

`schedulerJobID` is the scheduler job an answer names. `schedulerState` is
the scheduler's word for that job (`PENDING`, `RUNNING`, `FAILED`). It is the
queue's own word, with two exceptions. The verbs that judge a controller
(`ensure`, `connect`, `plan`, `status`, `diagnose`, `controller status`,
`controller start`, and `controller adopt`) answer `RUNNING` for a job the
queue shows as `COMPLETING`, and `PENDING` for one it shows as `CONFIGURING`.
And for a job that ended before serving which the queue no longer shows, the
state is the end word an earlier invocation recorded. It is omitted where the
answer has none: the queue does not show the job and no end word is recorded
for it, the queue could not be read, or the verb did not ask the queue (a job
that was just submitted; `controller logs` where the log was there to read).
`schedulerReason` (0.9.25) is the queue's reason word for the job (`squeue`'s
`%r`: `Resources`, `NonZeroExitCode`, `TimeLimit`), from the same reading of
the queue as the state. It is omitted where the queue gave none, or gave
`None`, which is its word for no reason; where the state is a recorded end
word, and not that reading's; and where the state is answered under another
word than the queue's (`COMPLETING` as `RUNNING`, `CONFIGURING` as
`PENDING`), beside which it would read as the reason for a state the queue
did not give. `ensure`, `connect`, `plan`, `status`, `diagnose`, `controller
status`, and `controller adopt` carry it, and so do `controller start`, for a
job that is already there, `controller stop`, for a job that had ended, and
`controller logs`, for a job whose log is not there. Before 0.9.25 the word
was carried for a queued job alone, inside the message, so an answer for a
job that had ended said `FAILED` and not what the scheduler said of the
failure. No judgement of a job reads the reason: it is there to be shown. It
is the scheduler's own text, which a site's administrator can write, and
`diagnose --redact` passes it through the rules the message goes through.

In the text output the line for the job is "scheduler job N STATE (Reason)",
"scheduler job N STATE" where there is no reason, and "scheduler job N" where
the answer carries no state (0.9.25). That last one read "scheduler job N
state unknown", which was said of a job the queue had answered about (one it
no longer shows), and of a job that had just been submitted. Where the queue
does not show the job, the message and the `controller` layer say so ("not
in the queue").

`controllersNotSeenServingInARow` and `controllerRunSeconds` (after 0.9.25)
are about the site's controller jobs, on the verbs that read the controller.
The first is how many controller jobs in a row, the newest first, this Mac's
records never saw serving, and at two or more the advisory
`controllersNotSeenServing` is raised with it. The second is how long the
recorded job ran, in seconds, as the site's accounting gives it. It is read,
and carried, for one kind of job only: one that was never seen serving, that
was not stopped from this Mac, and that something outside it ended. Where
the accounting does not show the job as ended yet the field is omitted and
the advisory `controllerRunTimeAwaited` says so, and where its answer could
not be read the field is omitted and the advisory `controllerRunTimeUnread`
says so. Both are described in §3.9.1 ("A controller job that ended before
serving").

`environmentFile` (from `bootstrap plan`, `bootstrap apply`, `bootstrap
status`, `status`, `diagnose`, `plan`, and `ensure`) is the environment file
installed on the site compared with the one the profile renders: `state`
(`absent`, `identical`, `differs`, `unknown`, or `notCompared`), `disposition`
(what a plan will do: `install`, `unchanged`, `keep`, or `replace`; what an
apply did: `installed`, `unchanged`, `kept`, or `replaced`; omitted by the
read-only verbs), `path`, `installedSHA256`, `renderSHA256`, `onlyOnSite`,
`onlyInProfile` (each `[{name, value, masked, profileField}]`), `changed`
(`[{name, siteValue, profileValue, masked, profileField}]`),
`uncomparedLineCount`, `detail` (why the state is `unknown` or
`notCompared`), `cause` (with `unknown`, the kind of reason: `connection`,
`unreadable`, `directory`, `noDigestTool`, or `notIntact`), `previousFile`
(where a replaced file's old bytes are kept), and `linkTarget` (where the
path points, when it is a symbolic link). A masked value is the string
`<masked>`. In `onlyOnSite`, `profileField` is absent for a variable the
profile will not carry, because its name is a secret's: nothing says to
declare it, and a replacement drops it from the file. Its two advisories are
strings in `advisories` that begin with their code and a colon:
`environmentFileKept: …` and `environmentFileDrift: …`. Each is also an entry
of `advisoryDetails` (below), with that code, the layer `environmentFile`, and
the repairs as `repairAction`. It names variables and never a value.

`bootstrapSteps` (from `bootstrap plan` and `bootstrap apply`) is
`[{step, state}]`: each step of `bootstrap.sh`'s own report, in the script's
order, with the state the script gave it (`ok`, `skipped`, `failed`,
`planned`, or `pending`).

`advisories` is an array of sentences: findings that do not stop work and that
a reader must still be told. The text output prints each as an `ADVISORY:`
line. `advisoryDetails` (0.9.25) carries the advisories that have parts, as
objects, so that nothing an agent needs is only in a sentence:

| Key | Meaning |
|---|---|
| `layer` | The layer that reported it, as `layers` names it (`profileValidation`, `environmentFile`, or `serverHTTP`). |
| `code` | A stable id to match on. For a profile-validation finding it is the engine's check name (`transfer`, `slurm:gres`, `quotaCommand`, …; the four scheduler commands are `slurm:submit`, `slurm:query`, `slurm:accounting`, and `slurm:cancel` at every site). Three are the client's own: `profileValidateDidNotReport` (the remote command ended with an error and nothing it printed could be read), `profileValidateUnreadable` (it ended without one and nothing it printed could be read), and `profileValidateExitedNonzero` (its report lists no failed check and it still ended with an error). For an environment-file finding it is `environmentFileDrift` (a verb that reads found the installed file differs from the profile's render) or `environmentFileKept` (an apply kept such a file). For a forward that `cluster tunnel open` left as it is, because what answers behind it is not this site's server, it is `identityMismatch`, the word the `serverHTTP` layer reads for the same answer. |
| `severity` | `warning` or `failure`. |
| `message` | What was found. |
| `repairAction` | How to repair it, whole, with this site's id in the commands it names. Omitted when the engine sent none. |
| `path` | The path the finding is about, where it is about one. |

Each entry of `advisoryDetails` is also a sentence in `advisories` (`profile
validation warning, transfer: … — repair: …`, `environmentFileDrift: …`, or
`identityMismatch: …`).
Several validation repairs end with the
same sentences, which say how a changed profile field reaches the site;
`advisories` gives that ending once, as its own entry after the findings, and
each `repairAction` carries it whole. Findings that carry no repair at all are
followed by one sentence that says the engine on the site names none.

`diagnose --redact` redacts both. It applies the general rule first (`user@`
and the name after `/home/`, `/Users/`, `/scratch/`, or `/work/`), which
stops a name at the punctuation that follows it and leaves a component that
begins with `$` as written, because that is a variable and not a name. It
then replaces whole, wherever they occur in the report, the paths this
client knows are the site's: the path each finding is about
(`<runRoot path>`), the storage roots the site's profile declares
(`<storageRoots.run>`), the bootstrap prefix, which is the folder whose
`bin/steerlab-server` the validation runs (`<bootstrap prefix>`), and, from
the `environmentFile` block, the file's own path when it is written out in
full (`<environmentFile.path>`, or the drift finding's `<environmentFileDrift
path>` when the file differs), a link's target when it is an absolute path
(`<environmentFile.linkTarget>`), and a replaced file's kept copy
(`<environmentFile.previousFile>`). A relative link target is replaced in the
block and stays as written in a sentence that quotes it. A command that a
finding quotes, such as a declared quota command, is not a path and is not
replaced. A declared root is looked for as it reads
after the general rule, so a folder of the same name in another account
under one of those four roots takes this site's label. In the
`environmentFile` block of a redacted report, every `value`, `siteValue`, and
`profileValue` is the string `<redacted>`, whether or not it was masked, and
`linkTarget` and `previousFile` are the placeholders above. The names, the
profile fields, the digests, the counts, `state`, `disposition`, and `cause`
are as they were. A path that is none of those above and is under none of
the four roots is not redacted. A root the profile writes with `$HOME` or `~`
cannot be matched in a report, where it appears expanded; a finding's own
path is the expanded one.

`logLines` and `logLineCount` (from `cluster controller logs` only) are the
lines read from the log at `logPath`, oldest first, and how many: at most the
last 200. `logTruncated` is `true` when the log holds lines before them, and
`false` when these are the whole log. A line counts as the log's only where
it came back with the prefix the site puts on each of the log's lines, so a
line from `ssh` or from a login script is never one of them.

`errorLogLines`, `errorLogLineCount`, and `errorLogTruncated` (from `cluster
controller logs` only, 0.9.25) are the same three for the job's error file at
`errorLogPath`, which stands beside the log. A controller job writes what
stops it at startup to that file, so for a job that ended before serving the
cause is in `errorLogLines`, and `logLines` holds a line or two, or none. An
empty file is an empty array and a count of zero. The three are absent where
the file could not be read or is not there (`logLines` and its two are absent
for a log that is not there, in the same way), and all four are absent with
`--follow`. `cluster
diagnose` carries `errorLogPath` beside `logPath` where its `controller`
layer names a job, and reads neither file. (The layer names none where the
queue could not be read, and none for a job that the queue no longer shows
once its time limit may have passed.)

`planTranscript` (from `cluster bootstrap plan` only) is the dry run that
`planHash` approves, one string per line: the materialization line, the exact
composed command (`$ …`), and `bootstrap.sh`'s plan with one `[step]` line per
step. The script's trailing JSON report is omitted. Human mode prints the same
lines verbatim, above the summary. When the dry run fails, it carries the
output that says why.

`preview` (from `cluster preview` only) is the WP5 §3.3 document:
`siteName`, `schemaVersion` (**the profile's** schema stamp, not the
envelope's), `defaultSet` (`legacyV1` | `neutralV2`), `defaultSetSummary` (the
same fact as a sentence), `envFile` (the complete rendered file, verbatim,
newlines included), `headers` (`[{jobClass, lines[]}]`, one entry per job class
in the order `study, controller, setup, gpuSession`), `schedulerCommands`
(`[{role, command}]` for `submit`/`query`/`accounting`/`cancel`),
`gpuVocabulary` (`{entries: [{type, vramGB?}], typesValue, vramValue,
declared}` — `declared: false` means the values were inherited rather than
stated), `envFileSHA256` (SHA-256 of `envFile`'s exact bytes — the same digest
materialization puts in the bootstrap argv, so a reviewer can compare it
against `sha256sum <metadataRoot>/rendered-cluster.env` on the cluster; it is
NOT the envelope's `planHash`), and `unresolvedFacts` (`[{key, detail}]`). The bytes are the
renderer's own, pinned to the committed cross-engine goldens under
`prompts/fixtures/cluster-site-profile/`, and are deterministic and
timestamp-free — re-previewing an unchanged profile is a no-op diff.

`layers` is the point of the design: the lifecycle is reported as
independent observations (`siteConfiguration`, `controlMaster`, `payload`,
`bootstrap`, `environmentFile`, `profileValidation`, `controller`,
`controllerScript`, `daemonHost`, `tunnel`, `serverHTTP`, `controllerBuild`,
`registration`, `bearerToken`) rather than one `connected` Boolean, because
several unrelated things are all colloquially called "the server
connection".

The JSON `state` is authoritative; the exit code is a convenience for shell
callers, and both come from the same vocabulary:

| `state` | Exit | Meaning |
|---|---:|---|
| `ready` | 0 | the requested target is reached |
| `planned` | 0 | work remains and nothing is blocking it |
| `running` | 0 | in progress |
| `needsHumanAuthentication` | 10 | a human must complete auth in their own Terminal, or save a server's token in the Mac app (§3.9.1, "A token that is not stored") |
| `needsApproval` | 11 | a mutation needs its `--allow-…` flag |
| `pending` | 12 | valid asynchronous work (a queued job) is in flight |
| `degraded` | 13 | retryable: a layer could not be read, a forward is stale, or a server does not answer yet |
| `blocked` | 64 | invalid usage or invalid site configuration |
| `failed` | 70 | non-retryable operational failure |

`retryAfterSeconds` accompanies 10 (5s), 12 (30s), and 13 (15s). Two answers
have none, because a person has to act and nothing changes by waiting: 10 for
a token that has to be saved in the Mac app or whose read has to be allowed,
and 13 from `tunnel open` where the Mac app's forward holds the port and
points somewhere else or serves another site.

`ensure` and `connect` answer `failed` (70) when a step ran and failed, with
an `error` and no `nextAction` (§3.9.1, "A step that ran and failed"). They
answer `planned` (0) when work remains that this invocation did not do, which
includes a bootstrap job that is still pending and a token that cannot be
read from the site yet. They answer 10 or 13, with a `nextAction` that names
the command that was typed, for the four outcomes §3.9.1 lists after its
table of waits.

In the text output, a next action that needs a person is marked "(a human
must authenticate)" where the act is the SSH login, and "(a person must act)"
where it is another act, which the line under it names.

#### 3.9.4 Traps

- **`ensure` without permission flags returns `needsApproval` (11) by design.**
  That is not a bug and not a misconfiguration: inspection is always allowed,
  every remote side effect requires its own flag, and the envelope's
  `nextAction.missingPermissionFlags` names the exact flag to add. An agent
  should surface that to the user rather than re-running with everything on.
- **`ensure` and `connect` exit 70 when a step ran and failed** (0.9.25).
  Before, they exited 0 with `planned` and the next action `cluster ensure`,
  whatever the step had said. A loop that repeats `ensure` until it answers
  `ready` must stop on `failed` and read `error`: a repeat before the cause is
  corrected fails the same way, and after a failed bootstrap, or a controller
  submission that was cut off, it submits another job. Exit 0 with `planned`
  still means that work remains and that no step reported a failure. It is no
  longer the answer for four outcomes that a plain repeat does not move on
  from, or moves on from only after a wait (§3.9.1): those exit 10 or 13.
  Nor is it the answer for a bootstrap or a controller submission that
  reported success and is asked for again, which exits 70.
- **Exit 10 from `ensure` or `connect` is not always the SSH login** (0.9.25).
  At the `registerConnection` step it means that the server asks for a bearer
  token and that none is stored for the site on this Mac. It has no
  `retryAfterSeconds`, and a repeat answers the same until a person has saved
  the token in the Mac app. Read `step` and `nextAction.detail`.
- **Exit 13 from `ensure` or `connect` can be a server that is still
  starting** (0.9.25): an endpoint that does not answer, a forward that
  opened onto a server that does not answer yet, or the Mac app's forward to
  the right node with the same server behind it. Repeat after
  `retryAfterSeconds`. Where a repeat keeps answering the same,
  `nextAction.detail` says where to look. Exit 13 is never the answer where
  a repeat would submit a job: a bootstrap, or a controller submission, that
  reported success and is asked for again by the next plan is `failed` (70),
  and its repair says to read the layer before a repeat.
- **`ensure`, `connect`, and `tunnel open` never cancel the Mac app's
  forward.** Where the app's forward holds the port and points somewhere
  else, the repair is Disconnect in the app's connection menu. `tunnel close`
  and `disconnect` are the two verbs that close the forward to a site, and
  they close it whoever opened it: the forward is cancelled by its
  specification, and the app's forward for the same site has the same one.
- **A 403 is not a token matter** (0.9.25). Only HTTP 401 is answered as a
  token that is missing or was refused. A 403 is answered as something else
  that answered, with its body, and the repair says where to look. The
  `bearerToken` layer and the plan's reason follow the same rule: `rejected`
  is for a 401, and behind a 403 the layer stays `present` or `absent`.
- **A controller job that will not listen without a token says which case it
  found** (0.9.25). The job refuses to listen on the compute node where no
  `STEERLAB_AUTH_TOKEN` is exported, and says so in its log (`controller
  logs`). Where a token file is there and the environment file does not
  export it, the log gives the line to add, and says to make no new token: a
  new one would no longer match the one this Mac holds. Where there is no
  token file, it gives a command that writes one only where none is there.
  Before 0.9.25 it gave one command for both, and that command replaced a
  token that was there.
- **A step that failed under `ensure` can have another state under its own
  verb.** `tunnel open` answers a forward it could not open as `degraded`
  (13), and `bootstrap plan` answers some refusals as `blocked` (64). Under
  `ensure` and `connect` both are `failed` (70), with the same message and,
  for the plan, the same code.
- **Exit 255 from a step is most likely the session, not the site.** The
  message says that the SSH session was most likely lost, and the repair under
  `ensure` and `connect` is to check the session first and authenticate again
  where it is not alive. Where the session was lost, nothing on the site or in
  the profile needs correcting; where it is alive, the command itself ended
  with 255, and the message says how its output ended.
- **A queued controller stays `pending` forever if need be.** It never decays
  into a timeout failure. Poll it; do not "retry" by starting another. The
  same holds for a job the queue shows as suspended, requeued, or under
  another word that is not an end (0.9.25): `cluster controller stop` ends
  it where a new one is wanted.
- **`--allow-controller-start` does not start a controller to replace one
  that ended before serving** (0.9.25). `ensure` answers `failed` (70) with
  `controllerEndedBeforeServing` and submits nothing, on each repeat, until a
  person starts a controller. Before, a loop that passed the flag on every
  round submitted one more job on each round for as long as each job died at
  startup. Starting the next controller is a person's decision: an agent
  stops, and shows the person the answer and what `controller logs` prints
  (the end of the job's log and of its error file, where a startup failure
  is written). The person corrects the cause and starts the next controller
  with `controller start` (§3.9.1, "A controller job that ended before
  serving"). A push or a bootstrap that lacks its flag is still answered
  first, with exit 11.
- **A failed scheduler *query* is `degraded`, not `absent`.** An unproven death
  never licenses a resubmit, so `controller start` refuses in that state.
- **`bootstrap apply` needs the hash from *this* plan.** Any site, payload,
  root, resource, or command change invalidates it; the refusal
  (`bootstrapPlanMismatch`) happens before any command runs. Re-run
  `bootstrap plan` and pass the new hash.
- **`bootstrap apply` keeps an environment file that is already there.** A
  profile change reaches a site that was bootstrapped before only through
  `bootstrap plan --replace-env-file` and the apply of that plan. A plain
  apply that kept a differing file says so (`environmentFileKept`), and the
  read-only verbs report it (`environmentFileDrift`).
- **A replacement applies to the file that was compared, and to no other.**
  If the installed file changed after the plan, the apply refuses with
  `environmentFileChanged` and the file is left as it was. When this Mac's
  own check refuses, nothing has run; when the script refuses at its
  env-file step, the earlier steps of that run (conda, pip) have. Plan again:
  the new plan shows the difference against the file as it is now.
- **An apply follows only its own plan's job.** A bootstrap job recorded for
  another plan is refused (`bootstrapJobForAnotherPlan`), with the command
  that follows that job to its end. Nothing is run. That command is accepted
  even after the profile has changed, so a pending job is closed as soon as
  its end can be read: from its status file, from the queue, or from the
  scheduler's answer that it no longer knows the job. That last answer is
  read by the job helper on the site, for a job submitted more than five
  minutes ago, so it needs this release's helper there (`cluster push`).
- **A symbolic link is never replaced.** When the environment file is a link,
  the file is kept by something else. Change the file it points to, or remove
  the link yourself if this account should have its own file.
- **A submitted bootstrap job is never resubmitted** (2026-08-13). The job id
  is persisted before the first poll, so a rerun after a sleep or a dropped
  connection RESUMES it; the cluster-side helper independently refuses to
  queue a second bootstrap for the same workspace and prints
  `STEERLAB_BOOTSTRAP_ADOPT=<id>` instead. `pending` is a wait, not an error.
  A resume pushes nothing. A job that has finished is not resumed: after a
  failed job `ensure` answers `failed`, and a repeat submits a new one.
  To force a genuinely new job, run
  `Server/scripts/submit-bootstrap-job.sh --force-new …` on the login host.
- **`auth open` is idempotent, in three steps**: a live master returns `ready`
  without opening anything; an attempt opened within the last 120 seconds is
  *reported* rather than duplicated (durably — the check survives process exit);
  otherwise exactly one visible Terminal opens. Terminal-window spam is a bug,
  not a retry strategy.
- **`controller logs --follow` with `--json` is refused** (`followWithJSON`,
  exit 64). Following prints lines until it is interrupted, so it cannot be
  one JSON document. Without `--follow`, `--json` carries the last 200 lines
  as `logLines`, and the verb can be run again to read newer ones; without
  `--json`, `--follow` prints the lines to stdout as they arrive.
- **`status` reports what is true, not what you are allowed to do.** It plans
  with every mutation permitted, so it never answers `needsApproval`.
- **A second process observes rather than duplicates.** A per-site `flock` means
  a concurrent `ensure` refuses with `operationInProgress` and points at
  `cluster status`; it never queues behind the first or starts parallel work.
  Read-only verbs are unaffected.
- **Individual verbs are their own authorization.** `cluster push` needs no
  `--allow-push` — typing the verb *is* the explicit instruction. The
  `--allow-…` flags exist because `ensure` decides for itself what to run.
- **A dev checkout's payload identity is its git state.** With no
  `deployment-manifest.json`, the `payload` layer compares the local
  checkout's `<sha8>[-dirty]` (dirty scoped to the pushed server subtree —
  an edited SwiftUI view does not dirty the python payload) against the
  deployed `BUILD_COMMIT` stamp. One stamped push reads back `current`, so
  `ensure --target connected` does NOT demand a push on every invocation.
  Two caveats, both honest: a tree that has never been pushed by this CLI
  reads `unknown` ("no BUILD_COMMIT stamp to compare — one push stamps
  it"), and two *different* dirty states of the same commit share a stamp —
  the `-dirty` suffix is the warning label, and pushing again is the cure.

#### 3.9.5 `controller adopt`

A late addition, because a site whose controller predates the operation
store is otherwise permanently unreconcilable — inspection has no job id to ask
the scheduler about, so the controller reads `unknown` forever and the planner
(correctly) refuses to start a second one.

Adoption is verified, never taken on trust. It refuses (`failed`, exit 70, code
`controllerAdoptionUnverified`) and records **nothing** when:

- the scheduler says the job has left the queue, or reports it failed;
- the scheduler could not be read at all;
- the job is RUNNING but has published no current `serverd.host`;
- a forward is already up and what answers through it is not this site's
  server in working order: any HTTP status that is neither a refusal (401,
  403) nor a wait (408, 429, 502, 504, and a 503 that is not the engine's
  own), a 2xx that is not the engine's description, an answer that is not
  HTTP, a redirect that does not end or leads nowhere, and an answer that
  asks for a sign-in. The engine's own 503, which names a setting that is
  not configured, is one of these: the server is this site's, and it is not
  in working order. The reason says what answered. The queue shows the job
  running and the site has its host record in this case, so the repair is
  where to look: `cluster status` for the `tunnel` and `serverHTTP` layers,
  and then `squeue` if the job id may not be this site's controller's (after
  0.9.25). The repair's command names the site's id. Before 0.9.25 this
  refusal was never reached, and the job was recorded.

A queued job is adoptable — recording it is exactly what stops a later `ensure`
submitting a second one.

#### 3.9.6 One registry, three kinds of fact

Since 2026-08-21 there is exactly one cluster-site store, and both clients read
and write it:

```text
~/SteerLab/Sites/cluster-sites/<site-id>.json    the PROFILE — shared, git-syncable
<Keychain, service SteerLabCluster>              SECRETS — per machine, never in a file
~/Library/Application Support/SteerLab/site-runtime.json
                                                 RUNTIME — per machine (endpoint, build)
```

The registry is a plain directory: one pretty-printed, stable-key-ordered JSON
file per site, safe to read, hand-edit, and diff. `Sites/` is normally a private
git repository, because git is how a researcher's sites reach their other
machines — but **SteerLab never runs git**. Its writes leave the tree dirty;
committing and pushing are yours. The directory works with no git at all.

`connect` records the endpoint and server build it reached in the **runtime**
file, never in `Sites/`, so a connect/disconnect cycle leaves the registry
byte-identical and your `git status` clean.

There is no `--activate-in-app`, and nothing replaces it: activation stopped
being a separate step when the two stores became one. A site the CLI added is
the app's site. A *running* app re-reads the registry when it becomes active
and when the cluster UI opens, so a `steerlab-cli cluster sites import` in a
terminal shows up by clicking back into the app.

On its first run a new build absorbs the two legacy stores — the app's
`SteerLabClusterServers` preference and the old
`~/Library/Application Support/SteerLab/cluster-sites.json` — into the registry
and reports what it moved on stderr. A file already in the registry always
wins; nothing is overwritten, and collisions are named. Afterwards the legacy
stores are read-only history that nothing writes to. The Keychain is untouched:
the same service and account keys keep working.

#### 3.9.7 `controller start --render-only` — THE re-render command

```
steerlab-cli cluster controller start --site <site> --render-only
```

The rendered controller script (`<metadataRoot>/controller-job.sbatch`) is a
**child of a template**, and a code deploy refreshes the template without
touching the child. The daemon's walltime self-chain — the USR1 trap and
`chain_successor` that queue a successor before the allocation expires — is
shell code in that template, so a node can run new code under an old launching
script and stop dead at walltime. That is exactly what happened to controller
job 47564632 (2026-08-20): 24 h of current code, launched by
`sbatch ~/.steerlab/controller-job.sbatch` over a copy rendered three days
earlier, and no successor.

`--render-only` runs the render half of `controller start` and stops before
`sbatch`: the artifact is brought back into step with the deployed template and
**nothing is submitted**, which is what a site whose controller is currently
running needs. It prints the render stamp it wrote.

Every surface that reports the problem names this exact command — the
`controllerScript` row of `site qualify` (§4.14), the `controllerScript` layer
and `ADVISORY:` line of `cluster status`/`plan`/`ensure`, `cluster push`'s
message when it cannot repair the artifact itself, and serverd's boot warning.
`cluster push` re-renders a stale script automatically (it is a flow that may
write); read-only flows report and name this command instead.

**The running controller does not benefit.** It was launched by the old script
and has no trap; re-rendering fixes the *next* generation. Cycle the controller
once (let it expire, or `controller stop` then `controller start`) and every
generation after that self-chains.

#### 3.9.8 The ssh-login check every import runs

`ClusterSiteRepository` is the one import entry point, so `sites import`, the
app's **Import Site JSON…**, and the setup wizard's import button all apply the
same rules — the app used to decode the JSON itself and skip them, and a
profile whose ssh destination had no `user@` login was accepted in silence and
first failed hours later at Duo (live finding, 2026-08-21).

* A destination that would **drop a known login** is refused outright
  (`sshLoginDropped`): the canonical identity ignores the `user@` half, so a
  login-less profile otherwise lands on the login-carrying entry and replaces
  it.
* A site with **no login anywhere** is legal — `~/.ssh/config` may supply
  `User` — so it is surfaced rather than forbidden. `sites import` accepts it
  and puts `WARNING: …` in the outcome message; the app asks before saving it.
  A bare `environment.transferHost` is fine (it inherits the login); a transfer
  host naming a *different* user is still a refusal.

### 3.10 `serve`

```
steerlab-cli serve [--port N]     # default 8080
```

Loopback-only by design, with an Origin/Host guard against browser-originated
cross-origin and DNS-rebinding requests. There is **no `--host` flag** — reach
a remote box over an SSH tunnel (`ssh -L 8080:localhost:8080 host`). A
non-numeric `--port` silently falls back to 8080 rather than erroring.

### 3.11 `--config` tasks

```
steerlab-cli --config <path.json>
```

The config's `task` field selects the runner; absent, it defaults to
`smoke-test` (configs predate the field). Implemented: `smoke-test` and
`toy-concept`. Anything else exits 64 with `unknown task '<name>'`. Example
configs live in `prompts/configs/`: `smoke-test.json`, `smoke-test-main.json`,
`smoke-test-gemma-only.json`, `toy-french.json`.

Run the smoke test after any change to `SteeringKit`: it asserts hooks fire on
every pass, steered ≠ baseline, and α=0 reproduces baseline exactly.
`toy-french.json` adds the concept ≠ matched-norm-random check.

### 3.12 `authoring prompt` — generation prompts for missing study data

<!-- GENERATED:swift-authoring BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-cli docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-cli authoring prompt <kind> [--concept <name>] [--count <n>] [--decision <text>] [--held-out <n>] [--name <name>] [--negative <text>] [--positive <text>] [--shape <contentPair|singleStimulus>] [--template-id <id>] [--validation-count <n>]
steerlab-cli authoring study <intent>
steerlab-cli science list [--brief]
steerlab-cli science guide <method>
steerlab-cli science operation <operation>
steerlab-cli science evidence-analyze <path>
steerlab-cli science policy-list
steerlab-cli science policy-inspect <path>
steerlab-cli science policy-review <settings.json>
steerlab-cli science policy-publish <settings.json> --plan-sha256 <value>
steerlab-cli science policy-attach-review <settings.json>
steerlab-cli science policy-attach <settings.json> --plan-sha256 <value>
steerlab-cli science measurements-review <experiment> --settings <value>
steerlab-cli science measurements-save <experiment> --plan-sha256 <value> --settings <value>
steerlab-cli science probe-list
steerlab-cli science probe-inspect <path>
steerlab-cli science corpus-preview <spec.json>
steerlab-cli science corpus-publish <preview-id> --destination <value> --plan-sha256 <value>
steerlab-cli science artifact-plan <description.json>
steerlab-cli science artifact-import <description.json> --plan-sha256 <value>
steerlab-cli science sae-check <roster-path>
steerlab-cli science sae-show <qualification-path>
steerlab-cli science sae-pin-plan <roster-path> --experiment <name>
steerlab-cli science sae-pin <roster-path> --experiment <name> --plan-sha256 <value>
steerlab-cli science interview <operation>
steerlab-cli science draft <operation> --answers <value>
steerlab-cli science publish <operation> --answers <value> --destination <value> --plan-sha256 <value>
steerlab-cli science input-plan <request.json> [--lens-reference]
steerlab-cli science package <request.json> --archive <value> [--custom-code-sha256 <value>] [--lens-reference] --plan-sha256 <value>
steerlab-cli science lens-copy <lensID> --from <workspace-dir> [--plan-sha256 <digest>]
steerlab-cli science import <archive.tar.gz> --sha256 <hex>
steerlab-cli science custody
steerlab-cli science verify-custody <receipt-sha256>
steerlab-cli science report <run-folder-or-report.json> [--out <file>]
```

| Verb | Purpose |
|---|---|
| `authoring prompt` | Emit the generation prompt for one kind of missing study data, with its audit battery as numbers. |
| `authoring study` | Emit the study interview for one intent (conceptStudy, agentComparison, or multiAgent): what to ask the researcher, and how the answers become a reviewed study pack. The app uses the same interview. |
| `science list` | List shipped methods, supported operation interfaces and engine restrictions; does not execute. With --brief, return a short index instead: ids, titles, one line of purpose each, and where each operation runs. |
| `science guide` | Read the shared method guide, dataset schemas and coworker/reviewer instructions. |
| `science operation` | Inspect exact public execution paths, outputs, restrictions, and where it runs on each backend for one operation. |
| `science evidence-analyze` | Compare retained probe readings and requested/applied policy actions in a run. |
| `science policy-list` | List saved intervention policies. |
| `science policy-inspect` | Inspect a policy and its exact input bindings. |
| `science policy-review` | Review policy settings and embed their exact input bytes. Addition strengths are in residual-norm units unless an action chooses a raw multiplier. A span policy acts only while the model reads a declared part of the prompt; settings that name one in controlOf derive its matched control. <settings.json> is a path relative to the current directory, or absolute. |
| `science policy-publish` | Publish the reviewed policy, with the strength units its review recorded, as an immutable artifact. <settings.json> is a path relative to the current directory, or absolute. |
| `science policy-attach-review` | Review a new agent version with the selected policies. Its static vectors and adapters are kept unless the settings set staticSteering to remove. <settings.json> is a path relative to the current directory, or absolute. |
| `science policy-attach` | Create the reviewed agent version without editing its source. <settings.json> is a path relative to the current directory, or absolute. |
| `science measurements-review` | Review probe measurement settings and pinned inputs for a draft study. --settings is a path relative to the current directory, or absolute. |
| `science measurements-save` | Save reviewed probe measurement settings to the unchanged draft. --settings is a path relative to the current directory, or absolute. |
| `science probe-list` | List portable and legacy probes in the local workspace without changing artifacts. |
| `science probe-inspect` | Inspect exact probe bytes, score meaning, and provenance limitations. |
| `science corpus-preview` | Read chosen data sources and capture a fitting corpus preview; public dataset files may download. <spec.json> is a path relative to the current directory, or absolute. |
| `science corpus-publish` | Save the reviewed fitting corpus and provenance in a new directory. |
| `science artifact-plan` | Inspect a custom lens, an SAE decoder, or a natural language autoencoder description and hash its source files without publishing. |
| `science artifact-import` | Import the reviewed instrument into the workspace. A lens is named from its reviewed files, so importing the same files again finds the same lens, and puts its converted file back if it is missing. A natural language autoencoder is imported as a description only: its tensor files stay on the engine that runs it. |
| `science sae-check` | Inspect the SAE roster and qualification warnings without a model. |
| `science sae-show` | Inspect an existing qualification record without changing its scientific status. |
| `science sae-pin-plan` | Review roster and draft bytes before pinning. |
| `science sae-pin` | Pin the reviewed roster to the unchanged draft. |
| `science interview` | Read the shared method interview and exact form fields. |
| `science draft` | Review conceptual answers, a machine request and its input hashes. --answers is a path relative to the current directory, or absolute. |
| `science publish` | Publish the reviewed request and rationale in a new requests directory. --answers is a path relative to the current directory, or absolute. |
| `science input-plan` | Discover and hash local diagnostic inputs using the portable archive owner. <request.json> is a path relative to the current directory, or absolute. With --lens-reference, a request that names a lens refers to the copy in the site's lens library and leaves the lens file out; send the lens once with lens-push first. |
| `science package` | Package exactly the reviewed diagnostic inputs for permitted transfer. Inputs that carry custom code need each SHA-256 the input plan shows, in --custom-code-sha256. <request.json> and --archive are paths relative to the current directory, or absolute. With --lens-reference, a request that names a lens refers to the copy in the site's lens library and leaves the lens file out; send the lens once with lens-push first. |
| `science lens-copy` | Copy a lens from another workspace on this machine into this one, under the same name and record. Reviews by default and writes nothing; repeat with the --plan-sha256 the review shows to copy it. Each file is checked before and after, and on macOS the copy is a clone that uses no extra disk space where the filesystem allows. A lens already here under that name is not copied again; its converted file is put back if it is missing. The answer lists any other names under which this workspace holds the same lens. --from is a path relative to the current directory, or absolute. |
| `science import` | Verify and import diagnostic evidence into this workspace without replacing outputs. <archive.tar.gz> is a path relative to the current directory, or absolute. |
| `science custody` | Reverify and list local diagnostic evidence receipts for offline inspection. |
| `science verify-custody` | Verify the retained diagnostic archive and every expanded output file. |
| `science report` | Turn a stored J-lens assessment report into one self-contained HTML page a person can read. Give the run folder or its assessment-report.json. A run folder is never written to: the page goes to reports/ in the workspace, or to --out (read from the workspace unless absolute). |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:swift-authoring END -->

A study is blocked by **missing data** far more often than by a missing verb,
and the answer to missing data is a prompt for an LLM. Those prompts were being
re-improvised per study, which meant each one re-learned the same lessons the
hard way — a corpus whose poles are readable from sentence shape, a choice
instrument whose longer option is the target, a probe that names the concept it
is testing — and each re-improvisation lost the audit numbers, which are the
only part an acceptor can check.

So the prompts are **data**. They live in `prompts/authoring-prompts/`, one
Markdown file per kind, plus `_`-prefixed shared partials; the directory is the
registry index, and the kind is the filename's stem. **A workspace's copy wins
over the shipped one** — edit the wording for your study, and the emission's
hashes follow your bytes. The shipped copy travels inside the engine package,
so a `pip install` with no checkout beside it still renders.

| Kind | Produces | Required |
|---|---|---|
| `contrastive-pairs` | `prompts/concepts/<c>/{positive,negative,validation}.jsonl` | `--concept --positive --negative` |
| `choice-prompts` | the sweep's `logprobShift` instrument | `--concept --decision` |
| `validation-set` | `prompts/concepts/<c>/validation.jsonl` alone | `--concept --positive --negative` |
| `reader-pairs` | `prompts/readers/<c>/pairs.jsonl` | `--concept --positive --negative --template-id` |
| `battery` | a format-2 capability battery | — |

Counts and shapes default (`--count`, `--validation-count`, `--held-out`,
`--shape`, `--name`); **nothing that describes the study is ever defaulted**. A
missing `--positive` refuses with exit 64 naming what it is, because a
plausible default there would be a study nobody declared. A flag belonging to a
different kind refuses the same way rather than being ignored.

Counts are checked as numbers: `--count`, `--validation-count` and
`--held-out` each take a whole number of rows above 0 and at most 500, and
`--held-out` must be below `--count` (the held-out rows are the trailing rows of
the same file). Anything else is exit 64 naming the offending value — the count
is substituted into the prompt verbatim, so `--count bananas` used to ask an
author for bananas rows.

Every emission stamps a header carrying TWO hashes, and the `--json` result
repeats both, together with `templateFiles`, `fromWorkspaceCopy`, the resolved
`parameters`, and the whole `prompt`:

* `promptSpecHash` — the SHA-256 of the partials plus the template, in assembly
  order. It identifies the WORDING, before substitution, and recovers which
  prompt text a study is citing. Two emissions of one kind for two different
  concepts share it.
* `promptInstanceHash` — the SHA-256 of the rendered body plus the resolved
  parameter set. It identifies THIS emission, and recovers which run produced a
  given corpus. It moves when any argument moves, including one the wording does
  not interpolate.

`--out <file>` writes the prompt (this verb owns `--out`; the envelope is
stdout). **The verb writes nothing else, ever.** Its `nextAction` says so:
`requiresHuman`, and the action is a *second* reviewer re-running the prompt's
own audit battery against the delivery. The emitter is never the acceptor — see
§4.15 of the workspace contract.

A registry file that is not on disk is a `missingPrerequisite` refusal naming
the path, never a prompt with a hole in it; an unknown `{{placeholder}}` in an
edited template survives verbatim into the output for the same reason.

### 3.13 `docs cli-reference` — the generator behind this document

<!-- GENERATED:swift-docs BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-cli docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-cli docs cli-reference [--check] [--path <file>] [--write]
```

| Verb | Purpose |
|---|---|
| `docs cli-reference` | Regenerate this engine's marked regions in docs/CLI-REFERENCE.md, or check them for drift. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:swift-docs END -->

The marked regions of this document are generated from the two declarative verb
tables (`ExperimentCLIParser.specs` and `ClusterCLIVerb`) — the same tables
`--help` renders from, which is what makes the manual and the parser incapable
of disagreeing. Generation is **not** a build step: the text is committed so the
document reads on GitHub with no toolchain, and a test regenerates in memory and
fails on any difference
(`CLIReferenceGenerationTests.generatedRegionsMatchCommittedDocument`, and
`test_cli_reference_regions_match` for the server's regions). The repair for a
failing gate is always the same: run the verb with `--write` and commit.

Everything outside the markers is hand-written and survives regeneration
untouched — the rationale, the defaults tables, the traps, and the security
clauses are the document's real value and are not derivable from a flag table.
Each engine owns its own region ids (`swift-*` here, `server-*` in §4–§6) and
never rewrites the other's.

### 3.14 `model` — the chat-template capability record

The Mac half of §4.4: the same record (`prompts/models/<owner>--<repo>@<revision>.json`),
probed here through this Mac's swift-transformers tokenizer (weights-free,
from the HF cache) and read by every gate `set-sampling`, `set-system-prompt`,
`attach --extraction-rendering` and `verify` apply. A model's first load on
this engine (`validate`, `extract`, `sweep`, `run`, the Playground) ensures the
record the same way; `--probe` does it by hand.

<!-- GENERATED:swift-model BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-cli docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-cli model plan <modelID> [--revision <commit>]
steerlab-cli model install <modelID> [--revision <commit>]
steerlab-cli model capabilities <modelID> [--probe] [--revision <commit>]
steerlab-cli model set-capability <modelID> <field> <value> [--reason <text>] [--revision <commit>]
```

| Verb | Purpose |
|---|---|
| `model plan` | Inspect the local model cache for a requested revision without downloading or loading weights. |
| `model install` | Install model files into this Mac's cache and wait for the existing installer to finish; does not load weights. |
| `model capabilities` | Show the model's chat-template capability record — or with --probe, derive it from the pinned template (system role, thinking switch, accepted reasoning-effort levels) and write it into the workspace. |
| `model set-capability` | Override one detected capability on the record (systemRole, thinkingSwitch, thinkOpenInPrompt) with a reason that is displayed beside the detected value and stamped into runs; "" clears the override. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:swift-model END -->

`set-capability` overrides ONE detected field — `systemRole`,
`thinkingSwitch`, `thinkOpenInPrompt` — with a `--reason` that is displayed
beside the detected value (the Compute section, `model capabilities`, the
preregistration) and stamped into every run; `""` as the value clears it. An
override sits beside a detected value, so a model whose template was never
probed refuses (`capabilityRecordMissing`, 66) with the probe as the repair.
The detected block is never hand-edited. Read §4.4 for what the probe records
and what it gates; the rules are one set, on both engines.

### 3.13 `install` — the binary talking about itself

<!-- GENERATED:swift-install BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-cli docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-cli install version [--check]
steerlab-cli install stamp [--revision <commit>] [--root <dir>]
steerlab-cli install verify [--gpu] [--root <dir>]
steerlab-cli install link [--directory <dir>] [--replace]
steerlab-cli install update-plan
steerlab-cli install update --expect <planSHA256> --yes
```

| Verb | Purpose |
|---|---|
| `install version` | Report this build's version, where it is installed, every SteerLab.app found on this Mac, and whether a newer release is out. Asks GitHub at most once a day, only while the app's automatic update checks are on; --check asks once now. |
| `install stamp` | Hash the installed tree into its resource manifest. |
| `install verify` | Check the installed tree against its resource manifest. |
| `install link` | Link ~/.local/bin/steerlab-cli to this app's command line, so a coding assistant finds it on PATH. |
| `install update-plan` | Review an update of the SteerLab.app this command line belongs to: the release, the file and where its checksum comes from, what is checked, where the new copy goes, and what happens to the current one. Downloads nothing but the release lookup. |
| `install update` | Install the reviewed update with the app's own installer: download, check the checksum, signature, notarization, and version, then put the new copy in place and keep the current one beside it. Refuses if the plan changed, while SteerLab is open, or while another steerlab-cli runs from this copy. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:swift-install END -->

`steerlab-cli --version` is a rewrite of `install version`: same report, same
envelope, same `--json` mode.

**Whether a newer release is out, and installing it.** `install version` also
reports `result.update` (`state` is `releaseAvailable`, `newerSourceAvailable`,
`upToDate`, or `unknown`, with `thisVersion`, `latestRelease`,
`newerThanThisBuild`, `answeredBy`, the `reason` when nothing is known,
`answerAgeSeconds` and `answerIsStale` for an answer from an earlier check,
`pinnedReleaseTag`, and `planCommand`, the plan command by this copy's full
path), `appCopies` (each `SteerLab*.app` in `/Applications`, `~/Applications`,
the folder holding this app, and `~/SteerLab`, listed in `appCopiesSearched`,
with its version, which one this command line belongs to, which one
`~/.local/bin/steerlab-cli` runs, and `foreign` for one whose bundle identifier
is not this SteerLab's), and `commandLineLink`. The command line shares the
app's update settings: it opens the app's own preferences domain (its bundle
identifier, shown as `update.settings.domain`), so the opt-out, the once-a-day
stamp, a dismissed release, and the newest release the last check saw are one
record for both.

- Only `install version` may ask GitHub on its own, at most once a day, only
  while automatic checks are on, and within 5 seconds; a lookup that cannot
  finish is `unknown`, never "up to date". `--check` asks once whatever the
  setting, as Check for Updates… does. The lookup is the app's: one
  unauthenticated request to GitHub's release API, and, when a SteerLab code
  checkout sits beside the app (or in `~/SteerLab`), `git ls-remote` in that
  checkout through the person's own git credentials. From the command line
  that probe runs with every prompt off (`GIT_TERMINAL_PROMPT=0`,
  `GIT_SSH_COMMAND='ssh -oBatchMode=yes'`, `GCM_INTERACTIVE=never`), so it
  never waits on the terminal. Nothing about the Mac is sent.
- Only an answer is recorded: the daily stamp and the newest release
  together. A lookup that reached nothing, or one pinned with
  `STEERLAB_UPDATE_RELEASE_TAG` (which the report and the plan say), records
  nothing. At launch, when no check of its own is due, the app shows a newer
  release its command line recorded (checks on, not dismissed), with Check for
  Updates… to fetch what Install Update… needs, so a check made by either never
  hides the other's notice.
- `clientUpdateAvailable` (an advisory, never a refusal) names this version and
  the newer one. `install version` adds it by the app's banner rule (checks on,
  and not a release the researcher dismissed in the app), or whenever `--check`
  asked. `workspace guide` and `setup inspect`, the verbs an assistant runs at
  the start of a session, add it from the last recorded answer only and never
  ask the network. Other verbs do not carry it: one line on every envelope would
  be noise.
- `install update-plan` looks the release up and downloads nothing else. It
  reports the release and tag, the archive's name, size, and address, where its
  checksum comes from (the `.sha256` attached to the same release: integrity
  only, while the code signature says who made it), the Developer ID team and
  bundle identifier the download must carry, the install location (the copy
  this command line belongs to), the `-previous` copy, any older kept copies
  that go to the Trash, what happens to the link, what to bring up to date
  afterwards, and `planSHA256`, which binds all of these. It also says that
  each cluster site keeps the engine this Mac last pushed until `cluster push
  --site <site>`: `cluster status` keeps reading that engine as current (it is
  the one last pushed) with a warning that this version's engine-side changes
  are not running, and `remote submit-bundle` prints the same warning; neither
  refuses. The client identity check (`clientIdentity`) is a different thing:
  it compares a running `steerlab-cli` with the Python client files on this
  Mac, and refuses a stage made by a command that was already running when the
  new copy was put in place.
- Every command these verbs print, in prose, `nextAction`, the advisory, and
  the plan's `apply` argv, names this copy's own command line by its full path:
  a bare `steerlab-cli` may be a link to another copy, or absent from PATH.
- `install update --expect <planSHA256> --yes` re-derives the plan and refuses
  (`planChanged`) if the digest differs, without handing back the new digest:
  approval is for a plan the researcher saw, so the repair is a fresh
  `install update-plan` to show them. It then runs the app's own installer
  (`UpdateInstaller`) with its checks unchanged: GitHub over HTTPS only, the
  checksum, strict validation of the code signature against this copy's own
  bundle identifier and Developer ID team plus the stapled notarization
  ticket, the version, the `-previous` copy, and the move into place, with
  the original put back on any failure. Without `--yes` it is
  `needsApproval` (11). It refuses while SteerLab is open (`appRunning`, any
  copy with this bundle identifier), while another process runs out of this
  copy (`updateBusy`, the app's own busy wording), and wherever the
  installer's eligibility rules refuse this copy (`updateNotEligible`, with
  the installer's own sentence: not notarized, a kept `-previous` copy, a
  translocated or read-only copy, a build folder). It checks the app and the
  busy state again once the download is done, as the app does before its swap.
  The running command line lives inside the bundle it replaces: the swap only
  renames, so the process keeps running from the renamed copy and reads
  nothing from its bundle afterwards, and Ctrl-C is held off during the last
  signature check and the renames. `~/.local/bin/steerlab-cli` names the
  helper by path, so when it pointed at this copy it runs the new version from
  the next command on (`linkedVersion`). SteerLab is not opened afterwards.

| Code | State | Meaning |
|---|---|---|
| `updateCheckUnavailable` | `degraded` (13) | GitHub could not be reached; nothing changed. |
| `releaseFilesUnavailable` | `refused` (65) | The release has no app file or checksum GitHub hands out. |
| `updateNotEligible` | `refused` (65) | The installer's eligibility rules refuse this copy. |
| `planChanged` | `refused` (65) | The plan is not the one reviewed; show the researcher a fresh plan. |
| `appRunning` | `refused` (65) | SteerLab is open; quit it first. |
| `updateBusy` | `refused` (65) | Something runs out of this copy; wait for it. |
| `updateRejected` | `refused` (65) | The download failed a check; nothing was replaced. |
| `updateFailed`, `updateCancelled` | `failed` (70) | The download or the swap did not finish; the reason says where each copy is. |

**What the install actually needs.** The executable statically links the whole
package graph — MLX included — and carries **zero `@rpath` dylibs**, so the only
runtime dependency is the Metal shader library, and only for GPU verbs. MLX
probes a **colocated `mlx.metallib`** before any bundle lookup, which is why the
supported layout is

```
~/.local/bin/steerlab-cli             # shim: exec's the real binary
~/.local/libexec/steerlab/
    steerlab-cli                      # the binary, absolute LC_RPATH stripped
    mlx.metallib                      # colocated: GPU verbs need no DYLD_FRAMEWORK_PATH
    swift-transformers_Hub.bundle/    # tokenizer fallback configs
    swift-crypto_Crypto.bundle/
    resource-manifest.json            # written by `install stamp`
```

and why the shim is a **shim, not a symlink**: MLX resolves the shader library
against the real binary's directory, and a symlink in `bin/` would look there.

`scripts/install-cli.sh` builds (or takes `--from-products <dir>`), installs
that layout, strips the absolute build-machine `LC_RPATH` the linker bakes in,
and calls `install stamp`. `scripts/install-cli.sh --verify` calls
`install verify`, which is the **only** hasher — the shell never re-derives
SHA-256.

The shim's name is `steerlab-cli` — the binary's own. The short spelling
`steerlab` belongs to the cross-platform Python **client** (§1.4), so the
installer **never** writes it by default: `--short-name` is the only way to get
the alias, and even then an existing `~/.local/bin/steerlab` it did not write
itself is left alone. The default report says the alias was skipped, in one
line. (The rule used to be conditional — "write it when nothing else answers to
the name" — which cannot account for a client installed later, where the alias
would then shadow the client's own console script by PATH order.)

| Verb | What it does | Cost |
|---|---|---|
| `install version` | Version, layout, shader-library status, whether the tree is stamped, and whether a newer release is out. | No hashing; at most one release lookup a day (5-second limit). |
| `install stamp` | Writes `resource-manifest.json` over the install root. | Hashes the tree (~150 MB). |
| `install verify` | Compares the tree against that manifest; refuses (65) on any `missing`/`unreadable`/`mismatch`. | Hashes the tree. |

Traps:

- **The stamp changes what `--version` reports.** `resource-manifest.json` is
  the name `CodeResources` already resolves, and for a bare command-line
  executable `Bundle.main.resourceURL` *is* its own directory — so a stamped
  tree reports the version and source revision recorded at install time, and an
  unstamped one falls back to a live `git rev-parse` in whatever checkout the
  build was compiled from.
- **The command line inside the app is never stamped, by design.** A write
  into a signed bundle breaks its seal, so
  `SteerLab.app/Contents/Helpers/steerlab-cli --version` reports its layout as
  the command line bundled in the app (`"layout": "appBundle"`), with the app's
  version and build from its `Info.plist` and the app's own
  `Contents/Resources/resource-manifest.json` (the `app` key in `--json`).
  `install verify` there names the app's integrity check instead:
  `codesign --verify --deep --strict <app>`.
- **`install stamp` refuses a build directory.** A root containing `.o`,
  `.swiftmodule`, or `.xctest` entries is DerivedData, not an install root.
- **R1 bundles no resources.** An installed binary still resolves workspace
  seed data, the server payload, and the cluster payload through the developer
  checkout; on a machine without one those families fail closed with a plain
  sentence. Embedding them is WP2.
- **The Python side is not installed by this script beyond a shim.** `Server/`
  stays an editable checkout at R1, so the manifest stamps
  `serverVersion: "unbundled"` rather than inventing a number.
- **The first verb that USES a stored secret after an install prompts for your
  Mac password, once.** macOS grants keychain access per *binary identity*, and
  the installed binary is a different identity from the build product you have
  been running — so the first `cluster` verb that actually reads a site token
  (`connect`, `ensure`, `controller adopt`, any `remote … --site`) puts up a
  system prompt and waits. This is correct behaviour and must not be
  suppressed: run one such verb **interactively** after installing, before
  pointing an agent at the install, because an unattended caller will simply
  wait at the prompt forever. R1 binaries are ad-hoc signed, so every reinstall
  is a new identity and re-prompts; a real signature with a stable designated
  requirement (WP2) ends that.
- **Read-only listing verbs are promptless by construction.** `sites list`,
  `sites show`, and `sites import` report `tokenAvailable` from an
  ATTRIBUTE-only keychain query (`ClusterTokenStore.presence`,
  `kSecReturnAttributes`, never `kSecReturnData`), which does not consult the
  value's ACL and so cannot raise the dialog. The field's meaning is unchanged
  — "a token is stored for this site" — and no `kSecUseAuthenticationUI` flag
  is involved anywhere; the presence path asks a different question rather than
  suppressing an answer to the same one. Enforced by
  `ClusterCLITests.sitesListAnswersTokenPresenceWithoutReadingTheSecret`
  (presence reads > 0, data reads == 0).
  `scripts/tests/install-cli-test.sh` additionally runs under a scratch `HOME`
  — there is then no login keychain to ask about at all.

---

## 4. Python `steerlab-server` — authoring and analysis

### 4.1 Global form

```
steerlab-server [--root <dir>] <verb> …
```

`--root` is valid on **every** verb, is popped before dispatch, and must be an
existing directory. Because the global pop removes *all* occurrences, the
per-verb `--root` handling inside `experiment` never fires — harmless, since
the global export achieves the same thing, but it means `--root` is always a
process-wide setting rather than a per-verb one.

### 4.2 `serve`

```
steerlab-server serve [--port N] [--host H] [--root DIR] [--dev-open-loopback]
                      [--service-role runner|workbench]
```

- `--help` (or `-h`) prints the verb's usage page on stdout and exits 0 before
  anything else happens: no auth posture is resolved, no token file is
  written, no artifact root is announced, no `.steerlab` bookkeeping directory
  is created, and no socket is bound. Until 2026-09-09 the flag was
  unrecognised and `serve --help` started the server.
- `--port` default 8080 (GPU-session role: `STEERLAB_SESSION_PORT`, else a port
  derived from `SLURM_JOB_ID`).
- `--host` default `STEERLAB_BIND` or `127.0.0.1`.
- `--service-role runner|workbench` sets the runtime authority
  (`STEERLAB_SERVICE_ROLE`, §2.2); default `workbench`.
- `--dev-open-loopback` selects the single-user open tier (`auth_mode=none`).
  Without it — and without an explicit `STEERLAB_AUTH_MODE` — `serve` resolves
  **token mode** and prints the token-file path plus the `Authorization: Bearer`
  line (never the token value). The flag **refuses to start** (exit 64) on a
  non-loopback bind or with `STEERLAB_EXECUTOR=slurm`; so does an explicit
  `STEERLAB_AUTH_MODE=none`. Full rules in §2.3.
- Prints the resolved artifact root and its origin; warns when the root lacks
  `prompts/`/`experiments/`; warns when the root looks like the source
  checkout; warns when no HF token is configured (suppressed under
  `HF_HUB_OFFLINE=1`).
- Run it **from the workspace root** (or pass `--root`): the artifact root is
  `--root`-or-`STEERLAB_ROOT`-or-cwd, so `cd Server` would point everything at
  the wrong tree.

### 4.3 `experiment <verb> <name>`

The ten agent-path verbs — strict flag parsing, the shared envelope under
`--json`, `--help` from the same table:

<!-- GENERATED:server-experiment BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-server docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-server experiment list
steerlab-server experiment verify <name>
steerlab-server experiment extract <name> [--device <device>] [--dtype <dtype>]
steerlab-server experiment extract-stability <name> <concept> [--device <device>] [--dtype <dtype>] [--fraction <0-1>] [--order-shuffles <n>] [--resamples <n>] [--seed <int>]
steerlab-server experiment validate <name> [--device <device>] [--dtype <dtype>]
steerlab-server experiment sweep <name> [--device <device>] [--dtype <dtype>]
steerlab-server experiment run <name> [--device <device>] [--dtype <dtype>] [--prompts <path>] [--resume <run-dir>] [--shard <k/K>]
steerlab-server experiment evaluate <name> [--allow-unverified-epoch] [--resume-from <run-dir>] [--sample-per-condition <n>] [--sample-seed <hex-or-int>] [--source <run-dir>]
steerlab-server experiment analyze <name> [--adjudicated-endpoint <file>] [--allow-unverified-epoch] [--reread-choices] [--source <run-dir>]
steerlab-server experiment promote <name> <concept> [--agent-name <name>] [--cell <layer>:<alpha>] [--expect-artifact <runDir/name>] [--expect-artifact-hash <sha256>] [--expect-cell <layer>:<alpha>] [--expect-epoch <sha256>] [--qualification <path>] [--reason <text>] [--sweep-run <run-dir>]
steerlab-server experiment confirm <name> --agent <name-or-path> [--deltas <d1,d2>] [--no-control]
steerlab-server experiment rescore-style <name> [--allow-unverified-epoch] [--source <run-dir>]
steerlab-server experiment complete-judgment <name> --awaiting-run <value> --judgments <value>
steerlab-server experiment complete-sweep-judgment <name> --awaiting-run <value> --judgments <value>
```

| Verb | Purpose |
|---|---|
| `experiment list` | List this root's experiments with their status. |
| `experiment verify` | Re-check every pinned input against the file bytes on disk. |
| `experiment extract` | Derive the manifest's concept vectors on this engine. |
| `experiment extract-stability` | Resample one concept's extraction rows and report how far the per-layer direction moves — a stability diagnostic, not validation. |
| `experiment validate` | Score each vector on its held-out probe and report cross-concept similarity. |
| `experiment sweep` | Sweep layer × alpha on the dev split and record a recommendation per concept. |
| `experiment run` | Generate the measured run for every declared condition. |
| `experiment evaluate` | Judge a completed run with the pinned rubric and judges. |
| `experiment analyze` | Compute paired effect sizes from a completed run into a fresh run directory. |
| `experiment promote` | Mint a variant artifact from the sweep-selected cell, with its birth certificate. |
| `experiment confirm` | Expand a perturbation policy around a promoted agent into hashed conditions. |
| `experiment rescore-style` | Rescore recorded style through the pinned taxonomy into a new run; preserve the source. |
| `experiment complete-judgment` | Complete a deferred evaluation through its packet, instruction, epoch and coverage gates. |
| `experiment complete-sweep-judgment` | Complete a deferred sweep through its original packet and epoch gates; may append a draft recommendation. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:server-experiment END -->

`promote --sweep-run R` additionally accepts the expectation flags
`--expect-cell L:A`, `--expect-artifact P`, `--expect-epoch H`, and
`--expect-artifact-hash H`, and `--qualification <sae-feature-qualification.json>`
(§6.8).

The rest of the family is **not** on the agent path: no envelope, no strict
parsing, hand-maintained here.

```
steerlab-server experiment attach-artifact <name> <concept> --artifact <runs/<run>/<artifact>>
                                         [--source-concept C] [--eval-run <optvec-eval run>]
steerlab-server experiment pipeline      <name> [--resume <pipeline-dir>] [--dtype D] [--device DEV]
steerlab-server experiment complete-judgment <name> --awaiting-run <run-dir-or-basename>
                                         --judgments <file>
steerlab-server experiment rescore-style <name> [--source <run-dir>] [--allow-unverified-epoch]
steerlab-server experiment judge-worker  <name> --awaiting-run R --model M --out artifact.json
                                         [--revision R] [--dtype D] [--device DEV] [--record rec.json]
steerlab-server experiment preflight-endpoints <name> [--baseline-run DIR] [--out PATH] [--json]
                                         [--band LOW,HIGH] [--min-cell-items N] [--min-items N]
```

Shared defaults: `--dtype` is `auto` (bf16/fp16/fp32 by device); `--device` is
auto-selected (CUDA → MPS → CPU).

**Every run stamps its Python stack (`config.json` → `pythonEnvironment`,
schema 4, WP6 R1).** The canonical per-run stamp gained one nested object:
`{"python": "3.12.13", "implementation": "cpython", "packages": {"torch":
"2.13.0+cu128", "transformers": …}}`, covering the science-relevant packages
only — the compute substrate, model implementations, tokenizer, artifact IO,
linear algebra, statistics, and the optional LoRA/SAE/J-lens backends. A
declared package that is not installed stamps `null`, never a missing key;
torch keeps its local version segment, because which CUDA build ran is exactly
the site fact worth preserving. Transport (fastapi/uvicorn/pydantic) is
excluded: it cannot move a measurement. **Swift writes `null`** for the whole
object — the same engine-conditional shape `dtype` uses. A run merged from
shards stamps the merging process here, as it does in `appVersion` and
`platform`; what its shards ran under is in `notes.shardSoftware` (each field
the value every shard states, or `null`: with an entry under `mixed` that lists
which shards stated what when they differ, and with none when no shard stated
it), and `results export` reports that as the software that made the run.
Where the shards' environments differed, `notes.shardEnvironment` records what
differed (`differs`), which of those the merge asked about (`needsAcceptance`),
which conditions each shard ran (`shardConditions`), and the researcher's
acceptance (`accepted`, with its time); see §5.3.

`experiment run` additionally prints a **non-blocking** `ADVISORY:` line (and
appends it to the run's `advisories.txt`) when the installed torch or
transformers disagrees with the platform lock's pin; a site-built CUDA variant
of the locked version (`2.13.0+cu128` vs `2.13.0`) is not drift and stays
silent. It is never a refusal — a queued cluster job must not die because PyPI
moved, and the stamp is the durable half regardless.

**There is no `create`/`freeze`/`duplicate` here, and no recipe `attach`.**
Authoring is driven from the Swift app / web UI or the server's HTTP authoring
API; the printed verb list says so. The one exception is `attach-artifact`
(below), whose input — a derived vector artifact under `runs/` — lives on this
engine.

`pipeline` and `judge-worker` are implemented but **absent from that printed
list** — see §7.3.

**`attach-artifact` — pinning a concept by artifact instead of by recipe.**

This section describes `steerlab-server`. For Mac authoring, use the
[`steerlab-cli` form (§3.3)](#33-experiment-lifecycle-authoring), whose required
`--artifact-sha256`, `--sidecar-sha256` and `--manifest-sha256` bind the reviewed
vector pair and study. The engine form below requires only `--artifact` and
does not accept those three precondition flags.

Every other attach pins *stimuli* and lets each run re-derive the vector. Some
legitimate directions have no such recipe: they are derived post-hoc from other
artifacts (family-grand-mean centring, for example, re-references a set of
vectors against their own family mean), and no stimulus set reproduces them.
`attach-artifact` pins the **bytes** instead — the extension-less locator plus
the SHA-256 of *both* files — and stamps the concept's method `pinnedArtifact`:

```
steerlab-server experiment attach-artifact study formality-dr \
    --artifact runs/20260810T045146213-derived/formality-dr \
    --source-concept formality
```

| Flag | Default | Meaning |
|---|---|---|
| `--artifact <path>` | *required* | Workspace-relative, **extension-less** artifact locator: `<path>.safetensors` + `<path>.json` must both exist (the same id `/api/vectors` returns as `workspaceRelativeID`). |
| `--source-concept <c>` | the concept name | The concept whose stimuli and held-out `validation.jsonl` the validate probe reads. Post-hoc directions are usually renamed (`formality` → `formality-dr`) while keeping the base concept's held-out data. **Refused for OptVec artifacts** — they have no source concept. |
| `--eval-run <run>` | sidecar's record, else none | OptVec artifacts only: names the `optvec-eval` run whose `eval.json` (test split) certifies the direction. **Verified at attach (2026-08-10), not trusted by name:** a reference naming no run directory refuses, an `eval.json` whose `artifact.tensorSHA256` differs from the attached artifact refuses (it certifies a *different* direction), and a run directory with no readable `eval.json` attaches stamped `optvecEvalRunVerified: false` — the freeze advisory then downgrades it to "not verifiable evidence". Without any reference the advisory says NO eval evidence is recorded. |

OptVec artifacts (source method `optvec`) are the second no-recipe family and
the first with no source *concept*: attach additionally requires the additive
`optvec` provenance block (a stripped sidecar refuses) and backfilled residual
norms (the refusal names the backfill verb), skips every stimulus-side check
(nothing under `prompts/` corresponds to an optimized direction), pins
`validationHash` explicitly null, and carries the `optvec:<composite>` dataset
hash verbatim. The validate gate does not apply to an all-optvec study —
evidence is the eval run, named at freeze as an advisory.

Everything else is read from the artifact's sidecar — the artifact *is* the
recipe: reading position, source extraction method, source stimulus hash, the
designated reference or grand-mean population when the source recipe had one,
and the residual-norm provenance. Attach refuses anything it cannot honestly
pin: a different model or revision, a foreign substrate, an artifact recording
no `extractionMethod` / `stimulusSetHash` / `residualNormSource`, source
stimuli that have drifted from the hash the artifact records, or (2026-08-10)
an artifact whose files **resolve outside the workspace after symlinks** — the
containment check is real-path on both engines, so a symlinked `runs/` entry
pointing at scratch refuses rather than pinning bytes a workspace copy would
silently lose. Attaching with no
`--source-concept` when the data lives elsewhere names the base concept in the
refusal. The verb prints any `VIOLATION:` lines and **exits 1** when the
manifest does not verify afterwards (or when the attach itself refuses); `64`
is the usage error.

Downstream there is no special case. `extract` **materializes** the pinned
bytes into the run directory as `<concept>.safetensors` + sidecar (re-checking
both hashes first; drift refuses, naming the file and both hashes), stamped
`extractionMethod: "pinnedArtifact"` plus a `pinnedFrom` block naming the
source. `validate`, `sweep`, `run`, and `promote` then see an ordinary vector
artifact. Both hashes join the `verify()` pin surface, so drift after freeze is
a violation like stimulus drift, and freeze moves the pair into
`experiments/<name>/pinned/` (they live in gitignored `runs/` by construction).

The HTTP authoring API takes the same form on the existing attach route:

```
POST /api/authoring/<name>/attach
{"method": "pinnedArtifact", "concepts": ["formality-dr"],
 "vectorArtifact": "runs/20260810T045146213-derived/formality-dr",
 "sourceConcept": "formality"}
```

One concept per call (one artifact is one direction); an unpinnable artifact is
a 400, never a half-written manifest.

**`run` / `pipeline` checkpointing.** Both install a SIGUSR1/SIGTERM checkpoint
handler: on signal the run parks (fsync + `resume-state.json`) and the process
exits **85**, which is how the scheduler record distinguishes "checkpointed,
resumable" from a failure. `--resume <dir>` continues a checkpointed directory;
for `pipeline` it reopens the stage ledger and skips completed stages. A
pipeline gate abort is a recorded determination (`pipeline-abort.json`) and
exits **0**, not an error.

**`evaluate --resume-from <partial-run-id>`** completes a *failed* evaluation by
judging only the cells it never decided, reusing the verdicts already produced.
Every pin of the partial run is verified first: a differing rubric, epoch,
source run, or judge configuration refuses rather than merging two evaluations.
On a study that reasons, the judging context and the judge report record which
reading the judges' sides used (`sideReading`: `answer`, each record's answer
alone; `wholeOutput`, the whole output, reasoning included, which every
release before 2026-12-19 judged; or `mixed`, some pairs each way) and count
it (`sideReadings`: the pairs by reading, and the records whose reading is not
settled by kind, `promptFormUnknown` or `agentReasoningUnknown`). A pair is
never read two ways: when either side is an older record whose text cannot
settle its reading, both sides are its whole output, and its judgment rows
say so (`sideReading: wholeOutput` with `unsettled`). One `WARNING` line names
the counts and the repair before the first input reaches a judge; probing the
model (`model capabilities --probe`) settles `promptFormUnknown` for a fresh
evaluate. The judging context also saves the facts the records were read
under (`readingFacts`), and a resume reads with them, never with a capability
record written since. A partial evaluation whose context records no
`sideReading` was judged on whole outputs: the resume keeps its verdicts and
judges the rest the same way, says so in one `WARNING` line, and stamps the
report `sideReading: wholeOutput`. One that records a reading but saved no
facts (an engine before 2026-12-20 saved none) is finished under the facts
the workspace gives now, with a `WARNING` line saying so. Run a fresh evaluate
for one reading throughout. A resume decides how it reads its records before
its declared exclusion rules run, so its attention checks admit what the first
attempt admitted: under the saved facts, or, when it continues the
whole-output reading, on whole replies, as that session checked them (a fresh
evaluation and `analyze` keep the answer rule). An evaluation that declares
exclusion rules saves the pairs it found eligible (`eligiblePairs`: `count`,
`sha256`, and the ordered `keys`, each `[promptID, sampleIndex, condition]`).
A resume whose eligible pairs differ never refuses: one `WARNING` line gives
the counts before any judge is called, verdicts on pairs still eligible are
reused, those on removed pairs stay in the partial run, and the context and
the report record `eligibleSampleChange` (`firstAttempt`, `now`, and `added`
and `removed`, each a `count` with at most 20 `keys`). A partial that saved no
such record, or one whose record cannot be read, says its sample cannot be
compared (`firstAttemptRecorded: false`), and a resume that cannot compare
refuses when no pair is eligible, as a fresh evaluation does.
Deferred packets carry the same keys in `judging-manifest.json` (and the
flag in `judging-map.json`), and packets emitted before they existed complete
with the report stamped `wholeOutput`. The per-response coder's report
carries `sideReading` and `sideReadings` (counted by record) on a study that
reasons. A study that does not reason gains no key anywhere.

**`complete-judgment` — phase 2 of a deferred evaluate, headless** (added
2026-08-10 for judging clients with no HTTP access to the engine, e.g. the
Cowork judging pilot). It is the CLI twin of
`POST /api/experiment/<name>/evaluate/complete-judgment`: both call the same
intake (`tasks.complete_evaluate_judgment`), which verifies every emission pin
— packets/map/source-generations hashes, rubric and structured-prompt pins,
experiment epoch, the pinned judge panel with per-judge model (and, for
openrouter judges, provider) stamps, full packet×judge coverage, and
winner-consistent verdict payloads — then unblinds through the map and writes
the same `judgments.jsonl` + `judge-report.json` the inline path writes.
CPU-only, no model load; idempotent (re-running prints the existing judgment
run's path). `--awaiting-run` accepts the awaiting evaluate run as a directory
path or bare basename (only the basename is used). `--judgments <file>`
accepts a JSON list of judgment rows
(`[{packetID, judge, winner: A|B|tie, model, …}, …]`), a
`{"judgments": [...]}` object (the HTTP body shape), or JSONL. On success the
written judgment run path is the last stdout line; any refusal prints the
engine's own text as `ERROR: …` on stderr and exits **1** (missing flags exit
**64**). The awaiting run is untouched by a refused completion — it keeps
awaiting.

**`judging-instructions.md` — the agent-facing framing as an engine artifact**
(2026-08-11, the Cowork judging pipeline's second half). Every deferred
evaluate emission now renders a canonical `judging-instructions.md` next to
`judging-packets.jsonl`: self-contained and orchestrator-agnostic (paste it
into Claude, Codex, or any agent family), carrying the pinned rubric verbatim,
the pinned judge panel, the intake's per-record output schema — including the
optional `annotatorModel` field, the model the judging *agent itself* ran on,
recorded per completed judgment so cross-model annotation agreement stays
computable — and the custody rules as binding requirements (never open
`judging-map.json`; one independent agent context per packet, because serial
one-context judging correlates errors and voids the κ independence assumption;
all paths relative to the run directory). Its SHA-256 is stamped into
`judging-manifest.json` (`instructionsFile` + `instructionsSha256`) and
surfaced by `GET …/evaluate/awaiting`. The judging campaign claims the hash of
the instructions it actually read via the wrapper object
(`{"instructionsSha256": …, "judgments": [...]}` — file or HTTP body); intake
verifies the claim against the emission stamp and records the result as the
report's `judgingInstructions` block. A mismatched claim (or a claim against a
legacy emission) completes **loudly** — WARNING at intake, stamped
`verified: false` — never refuses (post-submit drift policy); an absent claim
is stamped unverified with a note (the Mac app client does not read the
instructions file). This replaces the hand-written per-campaign JOB.md
pattern: identical packets now get identical framing, provably.

**`promote` pinning.** `--sweep-run <run>` removes the ambient "newest run"
lookup; the `--expect-*` flags additionally verify the plan is still current.
`--expect-cell` without `--sweep-run` exits 64 ("there is nothing to check the
expectation against otherwise"). Malformed `--cell`/`--expect-cell` exit 64.

**`judge-worker`** is fan-out machinery, not a researcher verb: it loads one
judge model, judges every packet of an awaiting `evaluate` run for every pinned
local judge resolving to that model, and writes one hash-pinned judgment
artifact the controller merges. `--awaiting-run`, `--model` and `--out` are all
required (exit 64). `--record` writes the child record the Slurm reconciler
reads; failures are recorded there before exiting 1.

**Local-judge rule** (both engines): an empty local-judge `model` resolves to
the study model at its pinned revision, logged at sweep/evaluate start; a
same-model judge generates through the already-resident model rather than
loading a second one; a different-model local judge refuses at start wherever a
second resident model is impossible (see §2.4). A judge's *name* is a label,
never a model id.

**Cross-substrate local judges — the economical path for a large batch.** A
local judge naming a model *other* than the study model is what makes the
judge an independent instrument rather than the study model grading its own
output, and on an engine host it costs no per-token API spend. Two conditions,
both refusals rather than surprises: the engine host needs
`STEERLAB_MAX_LOADED_MODELS ≥ 2` (§2.4 — at 1 the different-model judge
refuses *at start*, naming the variable, instead of dying partway through a
panel), and the judge's `revision` and `dtype` must be pinned with
`pin-rubric --judge-pin` (§3.3) or `judgeValidity` refuses at freeze. The
model must also already be installed: a judging run never downloads weights on
your behalf.

**The coding report's agreement block** (`coding-report.json`, per-response
coding rubrics). Each `fieldAgreement` entry is one (judge pair, field);
categorical fields carry `percentAgreement`, `kappa`, and — since 2026-08-28,
both engines — **`confusion`**, where `confusion[a][b]` is how many shared
cells judgeA coded `a` while judgeB coded `b`, computed over the very label
pairs kappa was computed over, so the counts always sum to the entry's `n`. An
analysis layer therefore never re-derives the cell key, the intersection, or
the label normalization (`null` for absent, `true`/`false` for booleans,
strings as themselves) to see *where* two coders part ways — a κ of 0.55 from
one systematically-confused label pair is a rubric-anchor finding, and the
same κ spread evenly is a noisy-field finding. Numeric fields carry `n` and
`meanAbsoluteDifference` and no confusion block, having no kappa to explain.

For a **single-coder** design the block is not empty, it is **absent with a
reason** — `fieldAgreementAbsentReason: "single-coder design: 1 judge coded
this run, so no inter-rater agreement statistics exist"` — because an empty
list would read as "agreement was measured and there was none", which is a
different and false claim.

### 4.4 `model capabilities` — the chat-template capability record

The family rules the renderers used to branch on were substring tests on the
model id (`"qwen" in id` ⇒ has a thinking mode and reads `reasoning_effort`;
`"gemma" in id` ⇒ no system role), and two of them were false in ways a frozen
manifest could not see: Qwen3-14B/-32B's template reads `enable_thinking` but
**ignores** `reasoning_effort` — a study declaring `medium` ran at the
template's default while its manifest asserted medium — and a re-vendored
template can change what it reads under the same id. Since 2026-09-05 the
capabilities are **derived from the pinned template by render probes** and
recorded per (model id, revision) in the workspace at
`prompts/models/<owner>--<repo>@<revision>.json`: hashed JSON, git-tracked,
read by both engines.

<!-- GENERATED:server-model BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-server docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-server model capabilities <modelID> [--probe] [--revision <sha>]
```

| Verb | Purpose |
|---|---|
| `model capabilities` | Show the model's chat-template capability record — or with --probe, derive it from the pinned template (system role, thinking switch, accepted reasoning-effort levels) and write it into the workspace. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:server-model END -->

What the probe records (`detected`), each a render comparison rather than a
regex over the template source:

| Field | Probe | Values |
|---|---|---|
| `systemRole` | render `[user]` vs `[system, user]` | `systemTurn` (system text lands outside the user turn), `foldedIntoUser` (the second render is the first with the system text prepended inside the user turn — Gemma 3, with `foldSeparator` recorded, `"\n\n"`), `unsupported` (the template raises on, or silently drops, the turn) |
| `thinkingSwitch` | render with `enable_thinking=true` vs `false` | `supported` iff the renders differ; `thinkOpenInPrompt` says whether the thinking-on generation prompt ends with an opening `<think>` (Qwen3.8: yes; Qwen3: no — the model writes it) |
| `effortLevels` | thinking-on renders with `reasoning_effort=low\|medium\|high\|xhigh`, after a bogus value settles whether the variable is read at all | per level `accepted` / `rejected` (the template raises) / `ignored` (the variable is never read); a heuristic record says `assumed` |
| `effortLevels` without a switch | when `enable_thinking` changes nothing, the same bogus-value test with no `enable_thinking` beside it | when the template reads the effort, `effortVariableRead` is `true` and each level is `accepted` or `rejected`: the template takes a level and has no way to say off (Muse Glimmer 1.5). When it does not, both stay null, as before |
| `reasoningChannel` (optional key) | render an assistant turn that carries `reasoning_content` beside its `content` | present only when the template writes the two as separate messages instead of inside `<think>` tags: the three marker tokens (`start`, `message`, `endOfMessage`), the two message headers (`reasoningHeader`, `answerHeader`), and the markers' single-token ids |
| `clockVariable` (optional key) | render with `current_date` set to a marker, then empty | present only when the template reads the variable: its `name`, and `emptyOmits` (whether an empty value writes no date and moves nothing else) |
| `thinkTokens` | the tokenizer | single-token ids of `<think>` / `</think>`, or null |
| `architecture` | the repo config | layer count, hidden size, per-layer attention types (`layer_types`, `text_config`-nested where the repo nests it) |

**A template with no off, and reasoning in its own message (since
2026-12-18).** Muse Glimmer 1.5's template reads `reasoning_effort`
(`low`, `medium`, `high`, `xhigh`), ignores `enable_thinking`, and reasons
at `xhigh` when it is given nothing. On such a record a level renders as
`reasoning_effort` alone, and `on` renders no variable (the template's
default). `off` is refused with the levels it could be, and so is a study
that declares no effort at all, because the study would reason anyway. An
answer-token instrument (`answerTokenLogprob`, `choiceProbability`,
`ordinalScale`) is refused at any effort: it reads the first position after
the prompt, where this model writes its reasoning. Use sampled answers. The
scorer itself refuses the same way, so a capability battery, a sweep
objective, or a trained vector's evaluation that scores answer tokens stops
with that sentence instead of recording a number. A raw-completion study
renders no template, so none of these rules apply to it.

The id heuristic knows this family by name (`muse-glimmer` in the model id),
so the same rules hold in a workspace that has no probed record yet, and a
study frozen with a level still verifies after the freeze. Any other
template the probe finds to take a level without a switch gets the same
rules for a draft; a study on it that was frozen with `off` before the probe
could tell keeps verifying, and `verify` and the run say what it renders.
A record whose `thinkingSwitch` a person overrode is never read this way.

A render that no gate checks (a chat turn, an extraction read) passes the
template's lowest accepted level in place of `off`, and the rendered-effort
stamp says that level.

A readout's scores on this family are not the model's own logits. The model
applies one more transform to its output scores than the residual readout
and the J-lens readout apply, so the order of tokens matches the model's and
the scores, and any probabilities computed from them, do not. Read ranks
from a readout on this family, and not scores or probabilities. LoRA
training and the lens norm path are not qualified on it.

Two things the Muse Glimmer template does to a system prompt are worth
knowing. It rewrites the words "Reasoning effort" to "Reasoning strength",
and when the system prompt already contains "reasoning strength:" it leaves
out its own strength line, so the declared level would not be written.
Keep both phrases out of a study's system prompt.

The model writes its reasoning as a separate message
(`<|start|>assistant to=self<|message|>…<|eom|>`) and its answer as another
(`<|start|>assistant to=user<|message|>…`). The Python engine reads those
messages by token id and records the generation as a leading
`<think>…</think>` block followed by the answer, the same form a `<think>`
family writes; the sampled token ids are kept beside it wherever they were
kept before. `--reasoning-max-tokens` caps everything up to the token that
opens the answer message (the few header tokens before it included), and
`--max-tokens` caps the answer after it. Only an answer message closes the
block: a generation that ends before one opens is recorded with the block
open, which is no answer. The ANSWER is the visible messages alone: a
self-addressed message written after a visible one stays in `output` (as a
`<think>` aside) and never reaches `answer`, a parser, a grader, a judge, or
another seat, while text a visible message wrote, a literal tag included,
stays in the answer. The marker ids are always the loaded tokenizer's
own, never ids remembered from another tokenizer with the same template, and
a raw completion is never read through the messages, even when its prompt
quotes a marker. A panel reads each turn by the same token-aware reading a
study makes, so it routes the visible messages and keeps the reasoning
messages. It withholds a turn whose reasoning it cannot tell from its
answer: a turn with a reasoning tag in its answer, a
turn whose markers this tokenizer cannot resolve, and a turn that never
opened a message (the turn record says which, in `reasoningChannelProblem`,
and keeps the text in `withheldText`). The Mac carries the record's
`reasoningChannel` block (reads it, re-writes it, shows it) and never decodes
with it, because the Mac has no implementation of such a model.

**What reads the answer, and what reads the whole output (since
2026-12-19).** A generation that reasons records its whole text in `output`,
reasoning included, and on either engine two more keys beside it:
`answerStatus` and `answer` (the text after the leading reasoning block, or
null when there is none). `answerStatus` is `answered`, `noAnswer`,
`cutOffInReasoning`, or `unclear`. `unclear` arises only for a model that
writes its reasoning as a separate message, which the Mac engine does not
run: the loaded tokenizer cannot resolve the message markers, or the sampled
tokens never opened a message, so the text may be private reasoning. Such a
record also carries `reasoningChannelProblem` (`markersUnresolved` or
`noMessageOpened`, the panel's key and values), and no reader parses, grades,
or judges it.

The sampled token ids decide where the answer starts: the first `</think>`
token for a `<think>` family, whether the template opened the block in the
prompt (Qwen3.8) or the model did, and the token that opens the answer
message for a model that writes separate messages. The answer is what the
tokens after that point decode to (for a model that writes separate
messages, the visible messages alone), so a `</think>` the reasoning writes
as ordinary text never moves the boundary. Only a leading block is
reasoning: on a `<think>` family, a `<think>` aside after the answer, or a
literal tag inside it, stays in the answer.

A panel reads a thinking turn the same way, from the sampled token ids,
since the seventh review (December 2026): the answer it routes to the next
seat, the reasoning it keeps, and the turn's `reasoningStatus` come from the
reading a study makes of the same generation, so a literal `</think>` in the
reasoning neither routes the rest of the reasoning nor withholds a real
answer. The panel still withholds an answer that carries a reasoning tag. On
the Mac this holds for a seat that thinks under a reasoning budget, whose
decode keeps the token ids; a Mac seat that thinks with no budget, whose
decode hands back text alone, is still read from its text by the first
`</think>`. Stored panel runs are not re-read: a run whose turns were routed
by the earlier text reading keeps them, and a trustworthy downstream result
needs a replay from the affected turn.

These readers score the answer and never the reasoning: the categorical
choice (`parsedChoice`), the numeric parsers (`parsedMonths`), generated-text
battery grading, the failed-attention-check exclusion, the paired judge on both
sides, the deferred judging packets, the per-response coder, and the choice
re-read. A reply with no answer is no choice, is graded incorrect, and
reaches a judge or the coder as an empty response, whatever its finish
reason.

The two engines generate a capability battery differently. On the Python
engine the battery generates at the study's level and with its reasoning
budget, and each item is read from the sampled ids, with the finish reason
taken against the budgets it generated under, as the run's own record is. On
the Mac the battery generates under the thinking switch alone (the highest
level, one budget shared by reasoning and answer), whatever level or
reasoning budget the study declares, and each item is read from its text, its
finish reason, and its rendered prompt. A study that declares a level or a
reasoning budget should run its capability battery on the Python engine.

These keep reading the whole output, as they did for every completed study:
`wordCount`, `distinct2`, `markerDensity`, the reader scores
(`readerScores`), the coder's `wordCount`, the reasoning-style taxonomy
scores (the `rs_<featureID>` endpoints of `analyze` and `rescore-style`, and
the run report's `reasoningStyle` summary), the quote check of an adjudicated
endpoint (a quote must appear in the record's `output`), and `results
export`, which copies records as they are. Compare them across arms that
reason alike, or compute them from `answer` yourself.

A study whose reasoning is off gains neither key and reads exactly as
before, even when its text contains a tag. A study on a template that always
reasons (Muse Glimmer 1.5) records both keys whatever it declares, because its
template reasons anyway. A record an older engine wrote is read by its text
at re-read, exclusion, and judging time: the study's declared effort says
whether it reasoned, its `finishReason` says whether it was cut off, and its
leading block is the reasoning. A reply with no tag at all is all reasoning
when the template opens the block in the prompt and a direct answer when it
does not; when no capability record says which (the id heuristic does not
know), the reading is not settled, keeps the whole reply as every earlier
release read it, and the re-read counts it apart (`promptFormUnknown`). An
agent arm's record from before agents recorded their level is counted apart
the same way (`agentReasoningUnknown`).

The Mac engine reads the answer by the same rule, pinned to the Python
engine's by a shared fixture. It finds the boundary from the sampled token
ids when the study declares a reasoning budget (`--reasoning-max-tokens`),
because only then does it decode token by token. Otherwise it reads the text,
with the generation's finish reason and whether its rendered prompt opened
the block.

The same template writes today's date into the system block unless
`current_date` is given. When the record says an empty value removes the
date (`clockVariable.emptyOmits`), both engines render it empty on every
prompt, so a study's prompt bytes do not change with the day. A study that
wants the model to know a date writes it into its own system prompt.

The optional keys are written only when found. A record probed before they
existed is byte for byte what it was, with the same `recordHash`.

The record also carries the template's sha256 and the `tokenizer_config.json`
sha256, which engine probed and when, an optional `overrides` block
(`{field: {value, reason, setAt}}`, set by a human through `steerlab model
set-capability` or `steerlab-cli model set-capability`, displayed beside the
detected value and stamped into runs — never silent, never a hand edit of the
detected block), and its own `recordHash`.

**Who writes it.** `POST /api/models/install` probes the just-installed
tokenizer; every verb that loads the model (`validate`, `extract`, `sweep`,
`run`) ensures the record from the loaded tokenizer — writing it when absent,
re-probing and printing a field-by-field diff when the template's hash
changed (overrides survive); and `model capabilities --probe` does it by hand,
weights-free. `verify` reads it. Runs stamp the record they rendered under in
`config.json` → `notes.modelCapabilities` (source, path, hash, the facts the
render used); freeze prints its lines after the preregistration's Sampling
line; the app's Compute section lists the workspace's records.

**What it gates.** A non-off `reasoningEffort` is refused at declaration
(`set-sampling` / `set-protocol`) and at `verify` of a draft unless the record
says `thinkingSwitch: supported` AND the value is `on` — thinking at the
template's default, the only non-off effort a template with a switch but no
effort control can honour — or a level in `effortLevels` marked `accepted`
(a level the template `ignored` is refused with the `on` repair; a `rejected`
one names the accepted levels). A system prompt on a `systemRole: unsupported`
template is refused; `foldedIntoUser` is delivered that way and the echo says
so. Rendering passes **only** the variables the record says the template
reads: `off` ⇒ `enable_thinking=false` (byte-identical to every study ever
rendered), `on` ⇒ `enable_thinking=true`, an accepted level ⇒ both variables.

**Frozen manifests keep verifying unchanged.** A frozen study is checked
against the id rules it was frozen under; what the probed record would have
refused is printed by `verify` as a `modelCapabilities` advisory, and a run of
such a study continues loudly — the advisory lands in the run directory's
`advisories.txt` beside the stamp — never dies (post-submit drift policy).
The legacy `qwenThinkingEnabled` read rule is untouched.

**The fallback.** With no tokenizer to probe (an authoring client, a test
double, a gate before the model was ever installed) the old id heuristics
still answer, as a record whose `source` is `heuristic` and whose advisory
says so; a level such a record allows is `assumed`, and the declaration verbs
print the assumption. A heuristic answer is never silently indistinguishable
from a probed one.

---

## 5. Python `steerlab-server` — cluster operations

### 5.1 `study submit` — read this before submitting

<!-- GENERATED:server-study BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-server docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-server study submit <experiment> [--dependency <spec>] [--device <device>] [--dry-run] [--dtype <dtype>] [--executor <local|slurm>] [--force] [--gres <spec>] [--job-name <name>] [--mem <size>] [--no-evidence] [--parallel <n>] [--parallel-jobs <n>] [--partition <partition>] [--prompts <path>] [--reread-choices] [--resume <run-dir>] [--sample-per-condition <n>] [--sample-seed <hex-or-int>] [--source <run-dir>] [--target <root>] [--verb <verb>] [--walltime <hh:mm:ss>]
```

| Verb | Purpose |
|---|---|
| `study submit` | Submit one experiment verb to an executor as a durable job. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:server-study END -->

`--verb` takes one of `run|validate|extract|sweep|evaluate|analyze|verify|pipeline`;
`--executor` one of `local|slurm`.

> **`--verb` is required.** Missing it refuses before submission. Declare the
> intended operation explicitly, including for dry-run preparation.

The vocabulary is `{verify, extract, validate, sweep, run, evaluate, analyze,
pipeline}`; anything else raises `unsupported study verb '<verb>'` and exits 1.
`rescore-style`, `promote` and `confirm` are **not** submittable — they are
direct-CLI verbs only.

`analyze` is model-free: its preflight reports "not applicable" for the
GPU/memory/walltime checks rather than demanding a GPU it will not use.

**Executor.** `--executor` defaults to the profile's executor
(`STEERLAB_EXECUTOR`, default `local`). Submitting to `slurm` from a server
whose profile does not declare it raises `Slurm study submission requires
STEERLAB_EXECUTOR=slurm` — declaring it is what makes the route token-gated, so
this is a security boundary, not a convenience check. `--dry-run` exempts it.

**Preflight** (Slurm only) runs five checks — `gpuRequest`, `memoryFit`,
`walltime`, `quotaHeadroom`, `maintenanceWindow` — each degrading to `warn`
with an honest message when its inputs are unavailable, never crashing the
submit. A `fail` verdict blocks unless `--dry-run` (inspect the report without
submitting) or `--force` (submit anyway; recorded loudly on the job as
`preflightOverridden`, logged as `PREFLIGHT OVERRIDDEN: verdict fail, forced by
caller`).

Representative failures: `memoryFit` fails when weights + KV cache + 20 %
headroom exceed the requested GPU's VRAM, and names a GPU type that would fit;
`walltime` never fails: it warns when its estimate (planned records ÷
observed throughput × 1.5, plus startup) exceeds the requested walltime, or
above 80 % of it (below); `maintenanceWindow` fails when the walltime crosses
a configured window.

**Which throughput the `walltime` check divides by** (corrected 2026-08-20).
The submission is classified into one *instrument family* — from the
manifest's instruments, its sampling policy, the verb, and (for `evaluate`)
the predicted judging custody — and priced with that family's own observed
records-per-hour where the throughput table holds one:

| Family | What its records are |
|---|---|
| `deterministicLogprob` | one scored answer-token/choice/ordinal readout per prompt, no sampling |
| `sampledStochastic` | sampled text at temperature > 0, or > 1 sample per item |
| `longFormText` | greedy sampled prose |
| `judgedEvaluate` | an evaluate that judges *here* — locally, or inline with a pushed key |
| `parkedJudgment` | an evaluate whose external panel is uncredentialed here: it renders blinded judging packets and parks, generating no judge token at all |

A family with no history yet falls back to the **global** rate across all
families, and the estimate line says so in those words — the global figure
mixes fast scored readouts with slow sampled generation, so a refusal that
used it is naming a number the researcher should treat as a rough bound. A
`parkedJudgment` evaluate is priced as packet rendering plus a fixed
ten-minute job cost, not as generation; that is why a 1664-record keyless
evaluate now estimates minutes rather than the 11.3 h that refused it. Every
estimate names the rate it used and both risks: over-asking wastes queue
priority, under-asking kills the job at the wall. The classification is
recorded in the check's `data` (`instrumentFamily`, `rateSource`), and the
housekeeping fold learns per family as jobs complete — the global entry keeps
its historical meaning.

**Prompt length** (public issue #11). The submission counts its task prompts
once — every prompt under every arm's rendering, shared by `memoryFit` (the
longest) and `walltime` (the average, stamped as `data.promptTokensPerRecord`)
— and the fold keeps each stamped job's length, generated-token budget and
compute pace apart on its family entry (`promptTokens.jobs: [{perRecord,
records, hours, computeSecondsPerRecord, maxTokens, jobId}]`, the most
recent 64). `computeSecondsPerRecord` is the job's own records' pace, (last
record − first record) ÷ (records − 1), from the `recordPace` stamp the
bundle executor writes; it leaves out the model load.

The check is advice and never refuses (review round 5): a past job can be
slow or fast for reasons that are not this study's (multi-token options read
the prompt once per option, a token budget is not the tokens generated, an
adapter load between conditions), so no history-based figure can promise
that a job will not fit. Its verdicts are `ok` and `warn`. The estimate
(`data.estimatedHours`): a `deterministicLogprob` study is priced from the
past jobs nearest its length (less than four times longer or shorter, and of
those the closest), each one's time per record scaled in proportion to
tokens, the slowest of them; a generating family keeps its generated-token
pricing; × 1.5, plus 15 minutes of startup. The estimate line names the past
jobs it was priced from. Over the requested walltime it is a prominent
`warn`, `data.walltimeAdvice` (also on both clients' stderr and in the
envelope's `result.walltimeNotice`): the estimate, the walltime to ask for
(rounded up to the hour), and splitting the study as the alternative; past
twice the request it says the job is very likely to run out of time. It says
what happens at the walltime by the step (`data.atWalltime`: `resumes`,
`resumesInRunStage`, or `stops`): a `run` keeps its finished records and
can be resumed; a pipeline passes the checkpoint to its `run` stage only, so
it can be resumed only when the walltime finds it there; `extract`,
`validate`, `evaluate`, and a standalone `sweep` (to which `bundle execute`
gives no checkpoint), and a pipeline in any other stage, stop
and must be submitted again. With no past job near this length, the notice
(`data.promptLengthNotice`) names the nearest past job and how far it is
(`data.farFromHistory`). A request for a GPU of no named type (`gpu:1`) is
kept in its own history bucket, `unknownGPU`, and reports `data.gpuType` as
null on every pricing path; history filed before that under the request's
count (`1`) is read, and folded into, that bucket. A type named by a number
(`gpu:3090:1`) stays that type.

A history that does not record its items' length gets the notice when these
average 8,192 tokens or more. The estimate never sets the job's time limit:
the requested `--walltime` (or the site's default) does.

**GPU type and count.** There is no `--gpu`, `--gpu-type` or `--accelerator`
flag, and none is needed: the GPU type IS `--gres`. `--gres A100` is expanded
by `SlurmResources.normalized_gres()` into `gpu:A100:1`; a fully-spelled
`--gres gpu:A100:2` is accepted verbatim and is the only way to get more than
one GPU in a single job (the CLI does not expose the API's `gpus` key, and
`gpus` alone renders no `#SBATCH --gres` line at all — see §2.6). A bare
`--gres 1` or any type outside `STEERLAB_SLURM_GPU_TYPES` **refuses** — and so
does any typed gres when that vocabulary is **undeclared**, which is the
default: there is no built-in GPU list (WP5 Step 8; the site profile's
`scheduler.gpus` renders the key). The type vocabulary is site data, the
concrete-type-required rule is not. (Corrected 2026-08-18 — this sentence used
to name a built-in default the code had already removed: audit §1.3 D4.)

Where the default comes from is the **site profile**, not the flag: omitting
`--gres` uses `STEERLAB_SLURM_GRES`, and `--partition` likewise defaults to
`STEERLAB_SLURM_PARTITION`. Both are `profile validate` checks (partition
unset is a **fail**, gres unset is a **warn**), so the intended shape is
"set the site's GPU in the profile once, override per submission with
`--gres` when a study needs a bigger card". `--gres` is what the `memoryFit`
preflight sizes against, which is why it names a GPU type that would fit when
it fails.

**`--parallel N` (multi-GPU fan-out).** Default 1 — exactly the historical
single-job path, byte-for-byte. `N > 1` shards a Slurm `run` (or a run-first
`pipeline`) across N sibling sbatch jobs through the same
`_submit_sharded_bundle` machinery the app's batch submissions use: one
parent job record plus N shard children, merged back into one ordinary
immutable run directory when every shard succeeds. `--parallel-jobs` is
accepted as an alias for the API's `parallelJobs` spelling. Cap **64**.

Sharding is execution logistics: it never enters the manifest or its content
hash, so a sharded run and a single-job run of the same frozen study are the
same measurement. See §5.3 for the partition argument and the merge's
completeness refusal.

Three things to know before you type it:

- **The merge needs a running server.** `merge_shard_runs` is reached only
  from `JobManager._reconcile_shard_parents`, driven by the monitor thread
  that `steerlab-server serve` starts. Submit with `--parallel` and no server
  running and the shards will complete, write their partials, and sit there.
  The CLI says so on stderr when it fans out.
- **Same store, or nothing merges.** The CLI opens the very same
  `jobs.sqlite` (`STEERLAB_METADATA_ROOT`, default `<root>/.steerlab`) the
  daemon uses, as a second writer process; cross-process safety is SQLite's
  own file locking plus the store's 30 s busy timeout. Run the CLI with the
  same `STEERLAB_ROOT` / `STEERLAB_METADATA_ROOT` as the server, or the
  parent and shard records land in a store the reconciler never reads.
- **It refuses rather than degrades.** `--parallel 8 --verb sweep` exits 1
  with `parallelJobs=8 refused: the 'sweep' verb does not shard …`; so does
  `--executor local`, and so does `--parallel 200` (`exceeds the fan-out cap
  (64)`). A non-integer, zero/negative, or value-less `--parallel` exits 64
  at parse. The one case that still degrades is a genuine *clamp*: a panel
  study with fewer transcripts than requested shards runs with one job per
  transcript and logs why. This is deliberately unlike
  `POST /api/studies/submit-bundle`, which degrades in every case — the app
  sends `parallelJobs` from a slider that does not know the verb, while a
  researcher typing `--parallel` is standing there and deserves an answer.
- `--parallel` and a resumed submission are mutually exclusive; a
  checkpointed shard is resumed through its own shard job or through Resume
  on the sharded parent.

**`--source` / `--resume` take a run directory, and it is checked here.** A
relative path is resolved **against the target root** (`--target`, defaulting
to `STEERLAB_ROOT`), never against the directory you typed the command in —
the rendered sbatch `cd`s into its own `slurm/` directory before `srun`, so
"relative to the cwd" would mean something no one intended. `study submit`
stats the path before it bakes it in and **refuses a path that is not there**
(`submissionPath`, `state: refused`, with a repair), naming the *resolved
absolute* path: discovering a typo on a compute node costs a queue slot and an
allocation. A malformed `--dependency` refuses the same way
(`submissionDependency`). If a source run does turn out to be
unreadable at read time, that is now its own refusal (`missingPrerequisite`,
with a path correction) and is no longer confused with "this run carries no
experiment-hash stamp" — only the latter mentions `--allow-unverified-epoch`,
because forgiving a missing stamp cannot make an absent directory readable.

#### 5.1.1 Never hand-write an sbatch for a cluster

Submit through `study submit`, or start from the canonical wrapper
(`steerlab-server site node-scratch-wrapper`, rendered beside
`controller-job.sbatch` in the metadata root; `sbatch <wrapper> <your
command>`). Only rendered scripts carry the site's two node-scratch halves —
the `--gres` that *requests* node-local space and the EXIT trap that *returns*
it — and a job that stages to node scratch without that trap is a defect
regardless of what it produces: on a site whose scheduler does not purge node
scratch, it leaks until an operator notices. The two reasons people used to
hand-roll are closed: `--resume <run-dir>` continues a parked run through the
renderer, and `--dependency <spec>` takes a raw Slurm dependency
(`afterok:12345`, `afterany:1,afterok:2`, `singleton`), shape-checked here and
passed to `sbatch` as a command-line argument rather than a script header — an
auto-resubmitted continuation must not re-wait on a dependency that was
already satisfied. If you must write your own, copy the wrapper; never copy
the trap into a script of your own, because "how this site cleans up" has
exactly one definition (`steerlab_server/node_scratch.py`) and a second copy
is what drifts.

Also, from live verification: **Slurm snapshots the batch script at submit
time.** Editing the file after `sbatch` returns does not change what a queued
job will run — the fix has to be `scancel` plus a fresh submission.

### 5.2 `bundle`

```
steerlab-server bundle run      <experiment> [--out path]
steerlab-server bundle evidence <run-dir>    [--out path] [--as-it-stands]
steerlab-server bundle inspect  <bundle.tar.gz>
steerlab-server bundle import   <bundle.tar.gz> [--target root] [--overwrite]
                                [--sha256 <outer digest>]
steerlab-server bundle execute  <bundle.tar.gz>
                                --verb <verify|extract|validate|sweep|run|evaluate|analyze|pipeline>
                                [--target root] [--shard k/K] [--dtype D] [--device DEV]
                                [--prompts P] [--source S] [--no-evidence]
                                [--record rec.json] [--resume-from ID]
steerlab-server bundle create|submit <bundle-dir> [--gres A100] [--walltime HH:MM:SS]
                                [--mem M] [--partition P] [--job-name N] -- <cmd…>
```

**`run`** packages a hash-pinned run bundle from a workspace experiment.
**`evidence`** answers with a completed run's verified evidence bundle, by
the one publication rule (`docs/EVIDENCE-CUSTODY.md`, "One rule for
publishing an archive"): the archive that is there when it holds the run as
it is now (`reused: true`, the same path and digest), and otherwise a new one
beside it under a name of its own. No archive is written over. `--out` writes
to a file you name, which is nobody's evidence by name, and the answer's
`bundlePath` is the path that was written. It refuses a file that exists
(exit `65`), and any path under the server's runs directory or inside a run
the archive holds, where everything is read as a run or as evidence (exit
`70`). The run is held to what was last verified as its evidence, which the
engine keeps in its job store ("What a run's evidence is held to" in the same
document). A directory that still holds it, and may have gained files, is
answered as above. A directory that lost a verified file, or holds one with
other bytes, is not packaged: where an archive on the server still holds what
was verified, that archive is the answer, unchanged, with `discrepancy`
naming the files; where none does, nothing is published, the answer names the
files and the repair, and the exit is `65`. Where the archive a job's record names is later than the one last
verified, and lacks a file that one held or holds it with other bytes, the
later archive is still the answer, with `departsFromVerified` naming the
earlier archive and the files; nothing is refused for it. Such a directory is packaged only
with `--as-it-stands`, with or without `--out`, and so is a run whose
evidence is `unconfirmed`. That word is for the archive the command prints,
with its digest, and for no other: the controller adopts exactly that archive
on its next pass, or none if it has been deleted or altered by then, and the
record carries `evidenceReadiness.acceptedAsItStands`. A plain request made
before the controller has read that word is answered with the accepted
archive. Where a job's record
names this run, the command says on stderr that the controller brings the
record into line on its next pass; that includes a record that names one
archive under two digests. A job that did not succeed is never given the
archive this command answers with: its record is brought to the bytes its
own archive has on disk, and the command says which job. On a ledger-only
pipeline failure record (a refused continuation: seed snapshot + `pipeline.json`,
no `run-status.json`, no reachable stage outputs) it prints a structured skip
(`{"skipped": true, "reason": …}`) instead of erroring — same contract as
`POST /api/bundles/evidence`, so bulk imports note the skip and keep going.
**`inspect`** prints
a bundle's manifest. **`import`** unpacks one into a target root, re-verifying
pins and refusing to overwrite a frozen manifest unless `--overwrite`.
`--sha256 <digest>` is the OUT-OF-BAND outer pin (the job record's
`bundleSha256`, never a value read from inside the archive): supplied, it is
checked **before the archive is opened at all**, and a mismatch names both
hashes and extracts nothing. Omitted, the outer digest is the caller's
responsibility — which is what it always was on this engine, and why the Mac
had the check and the server did not (portability gap G3). The HTTP twin is
`POST /api/bundles/import` with `expectedSha256`.

**`execute`** is the Slurm child entry point: it imports the bundle and runs
exactly one verb through the same task functions the interactive CLI uses, so
batch and interactive runs produce identical artifacts. `--verb` is required
(exit 64); a verb outside the list raises `unsupported bundled experiment verb
'<verb>'`. It refuses a bundle that is not a `runBundle`. Evidence is packaged
on completion unless `--no-evidence`. Checkpoint handling (exit 85) is
installed only for `run` and `pipeline` — the verbs with a checkpoint consumer;
a handler nothing polls would swallow SIGTERM. A resume pointer beside
`--record` makes a requeued job continue a checkpointed run, or return a
completed one idempotently.

Asymmetry worth knowing: `bundle execute --verb evaluate|analyze` accepts
`--source` but **not** `--allow-unverified-epoch`. Through the bundle path the
epoch guard cannot be bypassed. `bundle execute --verb evaluate` also accepts
`--sample-per-condition` / `--sample-seed` (§3.5); on any other verb they
refuse at 64 rather than being dropped, the rule `--shard` and `--resume`
already follow.

**`create` / `submit`** render an sbatch bundle around an arbitrary command.
The `--` separator is mandatory (`command separator '--' required`, exit 64)
and the command after it must be non-empty. `create` prepares and prints the
bundle; `submit` additionally calls sbatch and prints the Slurm job id.
Resource flags override the `SlurmResources.from_env` defaults of §2.6.

### 5.3 `--shard k/K` and automatic fan-out

`--shard k/K` (0-based `k`, `K` shards, cap **64**) exists on **`bundle execute`
and on `experiment run`** (the latter since 2026-08-19, open-issues §16). It is
not accepted by `study submit`, and applies to the `run` verb only:

```
--shard applies to the 'run' verb only (got '<verb>') — other verbs have no
independent per-record record set to partition
```

`experiment pipeline --shard k/K` refuses in the same spirit, naming the two
paths that do work (`experiment run <name> --shard k/K` for one shard by hand,
`study submit <name> --verb pipeline --parallel K` for the whole chain).

The partition is safe because every generation record is independent —
`derive_seed(experimentHash, condition, promptID, sampleIndex)` has no
cross-record state and greedy records never touch the RNG — so K contiguous
balanced ranges of the run's deterministic order (condition × prompt ×
sampleIndex) reassemble byte-identically. The first `total % K` shards carry
one extra record. Shard provenance lives in `shard.json` and the merged
`report.json`'s `sharded` block — never in `config.json` (closed schema-4
contract) and never in the manifest. `parallelJobs` is execution logistics: it
never enters the manifest or its content hash.

**Who merges: only the server's job reconciler.** `merge_shard_runs` is called
from exactly one place — `JobManager._merge_shard_parent`, driven by
`_reconcile_shard_parents` when every shard child of a *sharded parent job
record* reaches terminal success. That parent record is created only by
`_submit_sharded_bundle`, reached from `submit_run_bundle` **and, since
2026-08-07, from `submit_study`** (`study submit --parallel N`). The
reconciler keys on the parent's `shardChildren` / `shardMerge` resources, not
on which entry point wrote them, so a CLI fan-out merges exactly like an
app-submitted batch — and that is equally true of a Mac-side
`remote submit-bundle --parallel N`, which reaches `submit_run_bundle`
through the same `parallelJobs` body field the app has always sent.

Consequences, stated plainly:

- Running `bundle execute --shard 0/4 … 3/4` by hand still produces four
  partial run directories that **nothing merges**. There is no
  `merge-shards` verb; the raw flag is for a shard job, not for a human.
- Automatic fan-out has **three** entry points: `study submit --parallel N` (a
  server-resident experiment, packaged into a bundle here),
  `POST /api/studies/submit-bundle` with `parallelJobs` (a client-staged
  bundle), and — since 2026-08-28 — `steerlab-cli remote submit-bundle
  --parallel N` (§3.8), which is the Mac-side spelling of that same body
  field. All three default to 1 and cap at 64.
- **The merge happens in a running `steerlab-server serve` process, whichever
  entry point you use.** The submitting CLI process exits as soon as the
  shard jobs are submitted; `poll_slurm` — and therefore
  `_reconcile_shard_parents` — runs only on the monitor thread `serve`
  starts. `jobs reconcile <dir>` is a different mechanism (folding child JSON
  records) and does **not** drive the merge.
- Fan-out resolution differs by entry point, on purpose. The bundle/API path
  **degrades**: a non-Slurm executor, or a verb other than `run` (or a
  pipeline whose first stage is not `run`), logs a note explaining why
  `parallelJobs` was ignored and runs as one job — and on the Mac client the
  suppression is additionally visible before the wire, in the envelope's
  `parallelJobsSuppressedBecause` and a stderr warning (§3.8), so a degraded
  request never merely *looks* honored. `study submit --parallel`
  **refuses** in those same cases (§5.1). Both share one resolver
  (`_resolve_parallel_jobs`), so the *rules* cannot drift; only the answer to
  a non-shardable request differs. A panel study with fewer transcripts than
  requested shards is a clamp, not a refusal, on both paths — it is reduced
  to the transcript count with an explanatory note (a single-transcript panel
  has nothing to split; turns within a transcript are ordered). A
  non-integer or over-cap value raises on both.
- **A shard sbatch failing mid-fan-out fails the COMMAND (2026-08-09).** The
  abort itself is failure-atomic (submitted siblings are scancelled with
  per-shard confirmed/unconfirmed outcomes; the parent record fails with the
  scheduler's stderr) — but that abort is reported through the parent job
  record, and until 2026-08-09 the CLI printed the returned no-shard
  submission JSON and exited 0. Five `QOSMaxSubmitJobPerUserLimit`-refused
  submissions passed silently that way. `study submit` now reads the parent
  record back after submission: if it is `failed`, the CLI prints the parent
  job id and the parent's error text (including sbatch's own stderr) to
  stderr and exits 1. stdout still carries the submission JSON, whose
  `shardJobIDs: null` shows the truthful no-shards shape.
- **A shard sbatch refused for the cluster's job limit holds the rest
  (issue #12).** The job-count reason codes hold that part and every later
  one: jobs submitted (`QOSMaxSubmitJobPerUserLimit`,
  `QOSMaxSubmitJobPerAccountLimit`, `QOSGrpSubmitJobsLimit`,
  `AssocMaxSubmitJobLimit`, `AssocGrpSubmitJobsLimit`) and jobs running at
  once (`QOSMaxJobsPerUserLimit`, `QOSMaxJobsPerAccountLimit`,
  `QOSGrpJobsLimit`, `QOSJobLimit`, `AssocMaxJobsLimit`, `AssocGrpJobsLimit`,
  `AssocJobLimit`), with or without a trailing `Limit`; sbatch's general
  "Job violates accounting/QOS policy"
  sentence does too once the same request was accepted for another part of
  the run. Alone, for a request no part has had accepted, it may be the job
  count or a per-job size or time limit, which never frees: at submission
  the fan-out is refused, and for a held part (at a tick, or at Resume) the
  part stays held, keeps no other run waiting, and its note says the
  scheduler gave no reason and to check the walltime against the cluster's
  limit for one job (review round 5). Each such refusal of the request
  waits longer than the last (1, 2, 4, 8, 16, then 30 minutes, stamped on
  the part as `unexplainedRefusals`, `unexplainedSince`, and
  `nextAttemptAt`), and 24 hours of them fail the run with the scheduler's
  words and a repair naming both ways on, unless another part of the run is
  with the scheduler (submitted, running, or being cancelled; a checkpointed
  part's job has ended): a run with a live part never gives up, and its log
  says it keeps waiting. The failed run stays resumable (`heldGaveUp`, with
  the `walltime` its parts were refused at). The cause may have been the job
  limit, which frees, or a limit on that walltime, which does not, so a
  Resume at the same walltime (compared in any Slurm spelling, so
  `1-00:00:00` is `24:00:00`) is refused at once (65) unless it says so:
  either resume with a walltime within the cluster's limit for one job
  (`steerlab-cli remote resubmit <job-id> --walltime HH:MM:SS`, or `steerlab
  runner resubmit <job-id> --walltime HH:MM:SS --runner <url>`), or, if the
  cause was the job limit and slots have freed, retry the walltime that was
  refused (`--retry-refused-walltime` on either, sent as
  `retryRefusedWalltime: true`). The refusal's 409 carries the same two
  choices typed beside its `detail` (`code: "refusedWalltime"`,
  `repairAction`). The Python client makes that its `repairAction`; the Mac
  client builds the same choices as full commands aimed at the server it
  connected to (`--site` or `--url`, and `--json`), from a current server or
  an older one alike.
  A retry without `--walltime` asks for exactly the walltime in `heldGaveUp`,
  even one an earlier Resume's `--walltime` set, in the form sbatch's
  override takes: a site default in days (`1-00:00:00`, `2-12:30:00`) is sent
  as `24:00:00` or `60:30:00`. A walltime SteerLab cannot read is refused in
  SteerLab's own words (`code: "unreadableWalltime"`), never as the
  scheduler's, with the repair: resume with an explicit `--walltime
  HH:MM:SS`. Its parts are then resumed as an explicit `--walltime` resumes
  them: a part cancelled while it ran is resubmitted in the request; when
  none was, the first held part is handed to the scheduler in the request,
  and otherwise the held parts wait for the controller. The answer carries
  `retriedRefusedWalltime` and says how the parts stand (they continue, are
  held for the job limit with `heldReason`, are held without a reason with
  `heldUnexplained`, or the Resume is refused, and the run stays stopped).
  The app's Resume sends no walltime: for such a run its line names
  both commands, and it offers "Retry at <walltime>…" only after a
  confirmation that says what that risks, and only when the server named the
  walltime (`cancelResume.refusedWalltime`; review rounds 7 to 10). A named
  job count, or the part's acceptance, ends the count. A Resume whose first
  held part is refused that way answers
  `heldUnexplained: true` with `schedulerMessage`, says the parts are held,
  not running, and both clients report it as `pending` (12) with the next
  step: read the run's status, and if its parts stay held, check the
  walltime (review round 6). One held for a named job count, for a
  scheduler that did not answer, or for a maintenance window answers
  `heldReason` (`jobLimit`, `schedulerUnanswered`, `maintenanceWindow`), says
  the parts are held until a slot frees, the scheduler answers, or the
  window passes, and is a success (0) with that note (review round 7). Any
  other limit
  code beside it (`QOSMaxWallDurationPerJobLimit`,
  `QOSMaxGRESPerJob`, `PartitionTimeLimit`, …) never waits: at submission
  the fan-out is refused, and for a held part the run is cancelled and failed
  with the scheduler's words and a repair ("request a walltime within the
  cluster's limit for one job"). The list lives in
  `api/executors.SUBMIT_LIMIT_REASONS`. Nothing is cancelled for a job
  limit: a held part is a `pending` shard record carrying `result.held`, and
  the running server's tick submits held parts, oldest run first and each
  run's parts in order, at most once a minute while the scheduler keeps
  refusing. Each attempt's job name (`slhd-<part>-<token>`) is recorded
  before sbatch runs, so an attempt whose answer was lost is found by name,
  never submitted twice: the accounting search runs from the attempt's own
  time (`sacct -S <attempt less an hour> -E now`, through the site's
  configured sacct), because `sacct --name` alone starts at today's midnight;
  a search the scheduler cannot answer keeps the part held. Every other
  search by name does the same (review round 3): a stale resubmission
  claim's from the claim's time (else the job record's creation), and the
  managed campaign's export and cancel checks from the cell's recorded
  creation; with no time to search from, the answer is "cannot say", never
  "absent". A Resume whose `--walltime` the scheduler refuses for a named
  limit that never frees is refused at once, with the repair, and the run
  stays cancelled: the first part it continues is handed to the scheduler in
  the request (or the same refusal of a part that had run is read), never
  held only to fail on the next tick. A part whose script is gone refuses the
  Resume with what is missing, and the repair is a fresh submission. Two
  Resumes at once hold each part again only once. A scheduler that
  cannot be reached keeps every run's held parts waiting; a maintenance
  window in one run's way keeps that run's parts held and the runs behind it
  are still submitted; any other refusal cancels the run and fails it, and
  never holds up another run.
  Held parts are in the job store, so they survive a restart, and while no
  server runs they wait. Cancelling the parent withdraws them, a run that
  ends withdraws them, resubmit refuses one, and Resume on a cancelled run
  holds them again. The merge waits for every part. The HTTP answer for a
  run refused for any other reason is a 400 whose detail names the failed
  parent; `study submit` reports it as before.
- A sharded parent is `pending` while its shard children attach. A second
  `JobManager` constructed against the same store during that window (any
  other CLI verb, or a server restart) treats a pending parent as orphaned
  and fails it, cancelling its attached shards. Do not run other
  `steerlab-server` verbs against the store while a fan-out is submitting.

The design is K **independent** sbatch submissions, deliberately not a Slurm
job array, so every per-job mechanism (durable records, checkpoint exit-85
detection, auto-resubmit, manual resume, honest cancel, log streaming) works
per shard unchanged.

The merge refuses on incompleteness: every expected
`(condition, promptID, sampleIndex)` cell must appear exactly once across
shards. Missing or duplicated cells refuse loudly and leave the partials intact
so the merge can re-run once the incomplete shard completes. Runs stay
immutable — the merge writes a new directory and never mutates a partial.

The merge **waits for the researcher** when the shards did not all run under
one environment. Compared: each shard's engine build, platform, Python, every
library version (its `config.json`), and the versions as loaded, CUDA, the card
the model ran on (`gpu`), and the cards the shard could see (`visibleGPUs`; its
`substrate.json`, where a panel run writes those fields and no model's, with
`gpu` `null`).
A shard that does not record what another does is a difference; a shard records
where it ran when it starts, so one continued under another environment still
names only the first. Shards are consecutive slices of condition-ordered records, so
such a difference falls on any comparison that sets one shard's records against
another's: between two conditions, or inside one. The parent job becomes `failed`
with the account in `error`, and `result.mergeHeld` carries it in fields:
`differences` (`{name: [{shards, value}]}`), `needsAcceptance`,
`shardConditions` (`[{shard, conditions: [{condition, records}]}]`),
`repairAction`, and `review`, which names what the record shows. The partials
are kept. `jobs merge <job-id>` (§5.4) shows what
would be accepted; with `--accept-mixed-environment` the acceptance is recorded
in the job store and the controller, which is the one writer of job records,
applies it on its next pass and merges. A client sends the same acceptance as
`POST /api/jobs/{id}/merge` with `{"acceptMixedEnvironment": true}`. An
acceptance is for what was shown: it records the held record's `review`, and
the merge is held again when the shards show something else by the time it
runs (another value under the same name, or the same values on other shards).
The request may carry `"review"`, and is refused (409) when the merge waits on
something else. The merged
run records `notes.shardEnvironment`, and its `substrate.json` has `null` for
each field the shards differ in, with `mixed` listing which shards ran under
what. Only the operating system's build string (`substrate.json`'s `platform`)
is recorded without asking. A difference in what the shards ran (any other
`substrate.json` field: engine, model, revision, precision, device, sampling)
is refused whatever is accepted. The refusals over the shards' own files (a
shared file that differs between shards or that any one shard lacks, a battery
two shards scored, a transcript two shards wrote differently, a J-lens trace
that is not one row for each of its shard's traced responses) and over a
pinned taxonomy that changed are made before the hold, so an accepted merge is
not then refused for one of them. `advisories.txt` is notes, and may differ
between the shards: the merged file keeps each distinct line, a line not every
shard wrote marked `[shard N only]`. The merged run's `jlens-readout.jsonl` is
the shards' traces, byte for byte, in shard order.

### 5.4 `jobs`, `profile`, `housekeeping`

<!-- GENERATED:server-jobs BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-server docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-server jobs list
steerlab-server jobs merge <job-id> [--accept-mixed-environment] [--review <value>]
steerlab-server jobs recovery <job-id>
steerlab-server jobs recover <job-id> --confirm-owner-exited --reason <text> --review-token <sha256>
```

| Verb | Purpose |
|---|---|
| `jobs list` | List this engine's durable jobs. |
| `jobs merge` | Merge a split run whose shards ran under different environments, with the difference accepted and recorded; without the flag, show what would be accepted. |
| `jobs recovery` | Review controller ownership and a snapshot token without changing jobs. |
| `jobs recover` | Recover one orphan after verifying its controller exited; records an audit. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:server-jobs END -->

`jobs list` is also the default when no subverb is given. `jobs recovery` only
reviews a job; `jobs recover` requires an independently verified controller
exit, the returned review token and a recorded reason. A known live controller
or changed snapshot refuses. See [controller recovery](CONTROLLER-RECOVERY.md)
for legacy records and deployment details. These operations use the engine's
metadata database, not a client's local study workspace.

`jobs merge <job-id>` is for a split run whose merge is held because its shards
did not all run under one environment (§5.3). Without a flag it prints what
would be accepted and changes nothing (`needsApproval`, exit `11`), and its
`repairAction` is the accept command for what it showed:
`--accept-mixed-environment --review <review>`, where the review is the held
record's own. With the flags it records the acceptance; the controller applies
it and merges the kept shards on its next pass, or when one next starts. An
acceptance that names a review is for that review only: when the merge waits
on something else, nothing is recorded, and the answer (`mergeReviewChanged`,
`needsApproval`, `11`) says what it waits on now and prints the command for
that. `steerlab runner merge` and `steerlab-cli remote merge` answer the same
way. That check is on the record the command reads. The review it names is
what is recorded, so a change after that read is refused when the controller
applies the acceptance: a client is answered `mergeAcceptRefused`, and for
this command the controller's log says the recorded acceptance was not
applied and the job stays held. `--accept-mixed-environment` alone accepts
what the record holds when the command runs. `--review` without it, given
twice, with no value, or with something that is not a review's name, is a
usage error (`64`). So is more than one job id: the command accepts for
exactly the one job it names, never the first of several. Every usage error
is said before the job is read and before anything is recorded, and under
`--json` it is one envelope wherever `--json` stands on the line. `--json` and
`--out` are never taken for a flag's value, on this verb or any other engine
verb: a value flag with either of them where its value belongs is refused
(`unknownFlag`, `64`, "needs a value"), and is not read as a flag that was
left out. A job
that is not waiting for an acceptance is refused (`mergeAcceptRefused`, `65`).

The rest of this group is not on the agent path:

```
steerlab-server jobs reconcile <records-dir>
steerlab-server profile show|validate [--json]
steerlab-server housekeeping status [--refresh]
steerlab-server housekeeping maintenance set --file <windows.json>
```

`jobs reconcile` folds child-job JSON records from a scratch directory into the
single-writer store — Slurm children write records instead of opening
`jobs.sqlite` directly. Records without an id, or unreadable JSON, are skipped
silently.

`profile show` prints profile / topology / executor / auth / root plus any
warnings — **the only way to see what your environment actually resolved to**,
given that invalid choice values fall back silently. `profile validate` prints
one line per check and **exits 1** when any check fails. `--json` prints the
raw snapshot (or the validation report).

The auth warning of `profile show` and the `auth` check of `profile validate`
are one finding, so the two cannot disagree (0.9.25). On a cluster profile
whose mode reads `none`, both warn where `STEERLAB_AUTH_MODE` is set and where
`STEERLAB_DEV_OPEN_LOOPBACK` is set, and neither warns where the mode is not
set: the controller job runs in token mode, and `serve` chooses it by default.
Before 0.9.25 `profile show` warned on every cluster site.

**Every check that does not pass says how to repair it** (0.9.25, public issue
#19). In the validation report each check has a `name`, a `status` (`ok`,
`warn`, or `fail`), a `message` that says what was found, a `path` where the
check is about one, and, for a warning or a failure, a `repair`: a sentence
that can be carried out as it is written. Where the repair is a change to the
site profile, it names the field as a profile's JSON spells it (for example
`constraints.storage.quotaCommand`) and the environment variable the field is
rendered as, and it ends with how the change reaches the site. That ending is
the same for every such repair, so the check also carries it as `repairRoute`,
and a reader that prints several repairs can print it once. The text form does
that: `STATUS name: message` for each check, `     repair: …` on the line under
a check that did not pass, the route once after the checks, and the two counts
last. The repair is written beside the check in `api/profile.py`, and a test
changes each named field in a committed profile to confirm that it is the field
that renders the variable. `steerlab-cli cluster validate` reads the `--json`
form (§3.9.1), and `GET /api/profile/validate` returns the same report.

The route, in the order it is carried out: export the profile, edit the file,
and import it with `--force`; run `cluster bootstrap plan`, which shows how the
site's environment file differs from the profile; an environment file already
on the site is kept unless the plan is made with `--replace-env-file`, so make
that plan, review the difference, and apply it (the old file is kept beside
the new one); a controller that is already running keeps the environment it
started with until it next starts. An engine with no site profile behind it
sets the variable where the engine is started.

A check's `name` is the code a client matches on, and is the same at every
site. The four scheduler commands are `slurm:submit`, `slurm:query`,
`slurm:accounting`, and `slurm:cancel`, whatever the commands are called (the
message names the command); before 0.9.25 they were named for the command.
`serviceRole` (0.9.25) fails for a `STEERLAB_SERVICE_ROLE` other than `runner`
or `workbench`, which the engine refuses to start with. `capabilities`
(0.9.25) is in the command's report only when it fails: the engine could not
build the description of itself that every client asks for, because a setting
it reads cannot be used as written. Two checks that warned
on every cluster site now pass and say what is so: `auth`, where
`STEERLAB_AUTH_MODE` is not set (the site's environment file never sets it; the
controller job runs in token mode, and `serve` chooses it by default), and
`assetRoot`, where no asset folder is declared (the engine needs none). `auth`
still warns for a mode set to `none`, for a word that is not a mode, and for
`STEERLAB_DEV_OPEN_LOOPBACK`. The repair for a missing token never replaces a
token: its command writes one only where the token file is missing or empty.

`housekeeping status --refresh` recomputes rather than reading the cached
report. `maintenance set --file` reads a JSON file that is either
`{"windows": [...]}` or a bare list; a missing `--file` exits 64, an unreadable
file or invalid windows exit 1.

### 5.5 `finetune` — LoRA training as a Slurm job

```
steerlab-server finetune execute <job-dir> [--record rec.json]
steerlab-server finetune plan    <finetune-config.json>
steerlab-server finetune train   <finetune-config.json>
steerlab-server finetune submit  <finetune-request.json> [--plan-only]
       [--confirm-plan HASH] [--dry-run] [--force]
       [--gres G] [--walltime HH:MM:SS] [--mem M] [--partition P] [--job-name N]
```

**`submit`** is the evidence-grade submission path on the terminal: it drives
the same two functions the routes drive — `POST /api/finetune/plan` then
`POST /api/finetune/submit` — with no HTTP hop and no logic of its own. Until
2026-08-20 it did not exist, so every evidence-grade training was `curl`'d by
hand with the server token.

*Which spelling the file uses, and why.* `submit` takes the **wire request** —
**camelCase**, exactly the JSON body the two routes accept natively, so the
same file can be POSTed verbatim or handed to this verb and nobody
hand-translates anything:

```json
{
  "schemaVersion": 2,
  "baseModelID": "org/model",
  "revision": "<40-char commit sha>",
  "name": "adapter-name",
  "trainingMode": "instructionChat",
  "evidenceGrade": true,
  "dataset": {
    "bundleID": "family-v1",
    "manifestPath": "adapters/manifest.json",
    "manifestHash": "<sha256>",
    "files": [
      {"role": "train", "path": "adapters/x/train.jsonl", "sha256": "<sha256>",
       "content": null},
      {"role": "validation", "path": "adapters/x/val.jsonl", "sha256": "<sha256>",
       "content": null}
    ]
  },
  "hyperparameters": {"rank": 8, "batchSize": 2, "epochs": 1,
                      "maxSequenceTokens": 512},
  "selectionMetric": "validationLoss",
  "resources": {"gres": "A100", "walltime": "08:00:00", "partition": "gpu",
                "memory": "64G"}
}
```

`content: null` means a server-resident file, resolved through the path
resolver and hash-verified; a string is an inline upload, hash-verified before
a byte is written. Dataset paths are workspace-relative by contract.

*The strength knob has two spellings, and a request uses one.*
`hyperparameters.alpha` is PEFT's `lora_alpha` — a numerator the trainer
divides by `rank` (`adapterScaleConvention: "peft:lora_alpha/r"`).
`hyperparameters.adapterScale` is the multiplier itself — the Swift/MLX `scale`
convention, no rank in it. The server resolves the latter to
`lora_alpha = adapterScale × rank` itself; the plan's `adapterScale` block
shows both the number asked for (`requestedAdapterScale`) and the number that
trains (`effectiveAdapterScale`), and the adapter sidecar stamps
`requestedAdapterScale` / `requestedAdapterScaleConvention: "direct"` beside
`alpha`. Declaring both is refused ("declare exactly one"), as is a
non-positive `adapterScale`. Servers that accept the key announce
`remoteFineTune.directAdapterScale`; older ones refuse it by name, and the
Mac app then sends `alpha = scale × rank` and says so in its training log.
`plan`/`train` take the *other* spelling — the resolved **snake_case**
`LoRAConfig`, which is also what a submission writes into its job directory as
`finetune-config.json`. Handing that file to `submit` is refused by name
("resolved LoRAConfig … not a fine-tune REQUEST"), never by a cryptic unknown-key
error: the two spellings tripped a first-time caller, and the refusal now says
which file it wanted.

*The plan gate.* An evidence-grade submission must echo the hash of the plan
it confirms, so the plan a researcher read and the plan that runs are provably
the same one:

```
steerlab-server finetune submit req.json --plan-only          # prints planHash
steerlab-server finetune submit req.json --confirm-plan <hash>
```

`--plan-only` has no side effects at all (inline bytes are staged in a temp
tree that is removed before it answers) and writes the plan document to
stdout, the `planHash` to stderr. A request that carries its own
`expectedPlanHash` needs no flag; `--confirm-plan` contradicting it is a
refusal, not a silent winner. Resource flags override the request's own
`resources` block. `--dry-run` prepares the job directory and the sbatch
bundle and records a `prepared` job without reaching `sbatch`; `--force`
overrides a failing LoRA preflight verdict (memory **and** walltime), recorded
loudly on the job exactly as on `study submit`.

Exit codes for `submit`: **0** = submitted (or prepared under `--dry-run`, or
planned under `--plan-only`); **2** = a refused request — unreadable file,
wrong spelling, unconfirmed or drifted plan, an evidence refusal, or a failing
preflight (the report is printed as the stdout document); **1** = the
submission itself failed; **64** = usage, including any undeclared flag
(argv is strict: a mistyped `--dryrun` refuses rather than submitting the job
it was meant to withhold).

**`execute`** is the Slurm child entry point for `POST /api/finetune/submit` —
the evidence-grade training path, which is by rule a *job*, never a
daemon-resident one.
The submission materializes a self-contained job directory under `runs/` —

```
runs/<stamp>-submit-finetune-<name>/
  dataset/<declared relative paths>   # verified split bytes (inline or resident)
  finetune-config.json                # the resolved LoRAConfig + run_directory
  plan.json                           # the confirmed plan, its hash, the preflight
  slurm/run.sbatch                    # the script auto-resubmit re-submits verbatim
  records/<jobId>.json                # the child record the reconciler folds
  run/                                # the training run: checkpoints/, sidecar, history
```

— and `execute` reads it back, installs the SIGUSR1/SIGTERM checkpoint flag,
and trains into `<job-dir>/run`. Because a requeue re-executes the *identical*
command, it adopts the checkpoint already in that directory instead of minting
a second run; a job directory whose adapter sidecar exists returns success
idempotently (at-most-once finalization).

Exit codes: **0** = adapter written (or already complete); **85** =
checkpointed and resumable — `sacct` reports `FAILED` with exit `85:0`, which
the reconciler maps to the non-terminal `checkpointed` status and
auto-resubmit-on-checkpoint acts on; **1** = failed (the reason is written to
the child record); **64** = usage, or a directory with no readable
`finetune-config.json`. No child record is written on a checkpoint — the exit
code *is* the signal, exactly as for `bundle execute`.

**`plan`** prints the normalized plan for a config file (resolved revision,
dtype, schedule, and every evidence refusal) without loading a tokenizer or a
model — the terminal twin of `POST /api/finetune/plan`. **`train`** runs the
trainer in this process against a config file; it is the exploratory
convenience path, and it has no scheduler, no checkpoint flag, and no
auto-resubmit. Both exit **2** on an unreadable config or an unloadable
dataset.

Trap: `finetune execute` takes the job *directory*, `plan`/`train` take a
resolved config *file*, and `submit` takes a wire *request* file. The
preflight (memory **and** walltime) runs at submission time only — a config
handed straight to `finetune train` is unsized.

---

## 6. Python `steerlab-server` — diagnostics

### 6.1 `vectors`

<!-- GENERATED:server-vectors BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-server docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-server vectors compare <a.safetensors> <b.safetensors> [--threshold <ratio>]
steerlab-server vectors mirror-poles <runDir/name> --concept <name> [--output-name <value>]
```

| Verb | Purpose |
|---|---|
| `vectors compare` | Compare two vector artifacts and refuse below the cosine threshold. |
| `vectors mirror-poles` | Mint the opposite pole of a contrastive direction as a new artifact — every layer negated bit-exactly, under a required new concept name, with a negatedFrom stamp. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:server-vectors END -->

`compare` still accepts the historical `--json <path>` file form for one
release, with a deprecation warning. `backfill-norms` is not on the agent path:

```
steerlab-server vectors backfill-norms <runDir/name> [--corpus <path>] [--output-name N]
    [--redenominate] [--remeasure] [--model <id>] [--revision R] [--device D] [--dtype T]
```

The revision defaults to the vector record's own, and a `--revision` that
contradicts it is refused. A measurement is also stored once as a
residual-norm table for its model, revision, corpus, reading position, and
convention (`<lens library>/norm-tables`, else `runs/norm-tables`). When such a
table exists, the verb stamps the new artifact from it with no model load, and
the sidecar's `normTable` block names the table by store and file name, and
the run that measured it by folder name.
`--remeasure` measures afresh; a fresh measurement that disagrees with the
stored table leaves the table unchanged and says so on stderr.

On a cluster, where the controller holds no model, the same measurement runs
as the managed operation `vector-norms`, an ordinary scheduler job with no GPU
session (`science interview vector-norms` on either client; the extraction
method guide has the full sequence). `POST /api/vectors/backfill-norms` is
also a catalogued action of that operation (`post-vectors-backfill-norms`,
through `runner science-call` or `remote science-call`); on a controller with
no GPU session it refuses with code `vectorNormsNeedsGPUProcess` and names the
operation.

**`compare`** — cross-engine parity harness; JSON key-identical to the Swift
twin, and since 2026-08-18 exit-code-identical too (§3.7's table):

| Outcome | Human | `--json` | `error.code` |
|---|---:|---:|---|
| **pass** — min cosine ≥ threshold | 0 | 0 | — (`state: ready`) |
| **compared and diverged** (the CI gate) | 1 | 65 | `parityThreshold` |
| **could not compare** — missing/unreadable artifact, or not comparable at all | 2 | 66 | `notFound` |

Usage errors stay **64**. Human mode is unchanged on this engine — it has
exited 2 for could-not-compare since the verb existed, and the Swift twin
aligned to it rather than the reverse; what changed here is that the envelope
stops reporting that outcome as `refused`/65, indistinguishable from a real
divergence. `--threshold` defaults to `vector_parity.DEFAULT_THRESHOLD` =
**0.98** (the same value as the Swift twin); a non-numeric value exits 64.
`--json OUT` writes the report and still prints it to stdout.

**`backfill-norms`** (2026-08-10) — measures per-layer residual norms for an
existing artifact (legacy / SAE import / reader-derived / optvec-trained) on
the pinned neutral corpus and writes a **new** artifact into a fresh
`backfill-norms-<name>` run directory; the source is never modified. The new
artifact is stamped `residualNormConvention: "perTextMean-v1"` — the rule this
verb applies, one window-mean per text averaged over texts; unstamped
artifacts are legacy and are never migrated in place (Swift twin behaviour).
Parameter-for-parameter the CLI form of `POST /api/vectors/backfill-norms`
(result JSON key-identical), with the Swift twin's reference resolution
(§3.7): a base path with **no extension**; absolute stays absolute, `runs/…`
resolves against the workspace root, anything else resolves under `runs/`.
`--corpus` defaults to `prompts/neutral/corpus.jsonl`. `--model`/`--revision`
are loading conveniences defaulting to the artifact's own sidecar pins — the
hard sidecar-vs-loaded-model guard applies regardless (a norm table is a
per-model measurement), so a wrong `--model` refuses before the load.
`--redenominate` (loud, never silent) rewrites a legacy `extraction-stimuli`
denominator; without it, an artifact that already has norms refuses — also
before the load. `--device`/`--dtype` follow the same resolution as `optvec
train` (`STEERLAB_DEVICE`, then CUDA → MPS → CPU; dtype auto per device).
Exit codes: **0** backfilled; **2** refused; **64** usage. This verb loads
the model in-process — on a serving/delegating deployment use the API route
instead, which runs it as a durable job on the pinned model.

**`mirror-poles`** — mints the opposite pole of a contrastive direction as its
own artifact: every layer × −1 (a bit-exact IEEE sign-bit flip, never a
decode/re-encode) into a new artifact in a fresh `mirror-<name>` run directory,
under a REQUIRED new concept name, with a `negatedFrom` stamp naming the source
bytes and `polesSwappedFromSource: true` qualifying the inherited
`stimulusSetHash`. The source is never modified, no model is loaded, and
nothing is written into `prompts/concepts/`. Behaviour, sidecar shape, refusal
texts, and states are identical to the Swift twin — see §3.7 for the full
account. Unlike `backfill-norms` this verb IS on the agent path: it answers in
the envelope, and its refusals carry `error.code` `notFound` (66), `usage`
(64), `artifactExists` (65), or `doubleMirror` (65). There is no API route,
because the analogous derive operation (reader → steering vector) has none
either: this is local file work with no compute to delegate.

### 6.2 `panel`

```
steerlab-server panel list
steerlab-server panel check <path-or-name>
```

Cross-engine twin of `steerlab-cli panel`'s two READ verbs. `check` accepts a
path, a scenario name, or a bare file name. Exit codes: **66** no such panel;
**65** invalid scenario; **0** valid — advisories, if any, print but do not
block.

There is **no `steerlab-server panel compile`**, and that is the policy, not a
gap: casting a panel writes a workspace input and pins it into a manifest, and
authoring is Mac-authority (WP0-AGENT-SURFACE-AUDIT §10.x). Cast on the Mac,
then submit the frozen study.

### 6.3 `jlens` — server-only

```
steerlab-server jlens supported [--published]    # curated rows; --published lists every upstream lens (egress)
steerlab-server jlens acquire <model-id>          # bytes → HF cache (needs egress; any model with a published lens)
steerlab-server jlens import  <model-id> [--tier evidence|testing]   # convert → workspace (offline)
steerlab-server jlens list
steerlab-server jlens inspect <lens-id>
steerlab-server jlens support <lens-id> <runDir>/<vectorName> [--layers 5,17,29] [--k 25] [--json]
steerlab-server jlens token-options <model-id> <text> [--case-variants]
steerlab-server jlens derive <lens-id> <model-id> --token-id N [--piece P] [--name N] [--revision R]
                             [--corpus <neutral corpus>]   # stamps a stored residual-norm table, if one exists
steerlab-server jlens qualify <lens-id> <model-id> [--revision R] [--layers 20,26,32]
                              [--alpha-range 0.04:0.12 | 0.04,0.08,0.12] [--token-id N]
                              [--watchlist id,id] [--prompts P] [--battery P] [--dtype D] [--device D]
steerlab-server jlens g0 <model-id> [--lens L] [--revision R] [--endpoint <rows.jsonl>]
                         [--layers …] [--watchlist id,id] [--alpha-range …] [--top-k K]
                         [--token-id N] [--piece P] [--band-stride N] [--prompts P]
                         [--device D] [--dtype T]
steerlab-server jlens probe <model-id> --prompt-file P | --prompt TEXT
                            [--lens L] [--revision R] [--layers 31,40,48]
                            [--pin ' therefore, however'] [--pin-id N,N]
                            [--directions <runDir>/<name>,…] [--variant <path>]
                            [--prompt-mode M] [--system-prompt S] [--top-k K]
                            [--stride N] [--max-tokens N] [--device D] [--dtype T]
                            [--json]
steerlab-server jlens report <runDir> [--baseline NAME] [--band 20,26] [--bands N] [--json]
```

`acquire` and `import` are deliberately distinct: acquisition needs network
egress, conversion is offline.

**Any model with a published lens can be imported** (2026-09-05). The
curated table (`importer.SUPPORTED`: the Gemma-3 27B, 12B and 4B instruction
models) now fixes only the evidence TIER of the models this study has decided
about. For every other model, `acquire` first fetches the published
`config.yaml` files (~40, a few KB each) to learn which upstream folder names
the model — folder names are not model ids and are never guessed — then
fetches that folder alone; `import` reads the folder's own config and the one
`*_jacobian_lens.pt` beside it, and **requires `--tier`**, because nothing
upstream can say whether a study treats a model as evidence or as rehearsal.
The declaration is stamped on the record (`tier`, `tierSource`: `curated` or
`declared`); a curated row always wins, and `--tier` that contradicts one is
refused. Freeze, qualify, run start and the J-space report resolve the tier
through one helper (`importer.tier_of`), so a declared tier is honoured
everywhere or nowhere; a lens with no tier at all cannot be frozen and the
refusal names the re-import.

The readout folds the model's final-norm gain into the token rows, and two
parameterizations of that gain exist: **offset** (`g = 1 + weight`: Gemma
1/2/3, Qwen3.5, Qwen3-Next, …) and **direct** (`g = weight`: Llama, Qwen2/3,
OLMo, GPT-OSS, and — despite the name — Gemma 3n). The engine never assumes
one from the family name: `norm_convention.observe` runs the model's own norm
module on a seeded vector and accepts the fold it reproduces (a float32 copy,
so a bf16 runtime cannot blur it), and the checkpoint-only paths (`derive`,
`support`) do the same against a weightless instance of the architecture's
norm class. A norm the fold cannot reproduce — a LayerNorm with a bias, a
mean-centering norm — refuses the build by name. The observed convention is
stamped as `gainConvention` on the readout, `normGainConvention` in the
qualification's `referenceAgreement`, and `finalNormConvention` on every
derived direction.

`support` decomposes a vector into the
vocabulary it is made of and writes a readout run directory; `--k` defaults to
`decompose.DEFAULT_BUDGET`, `--layers` to all fitted layers. The printed
readout shows the energy fraction only next to its matched-norm-random null,
because a random direction scores comparably in this dictionary — the tokens
are the finding, the fraction is context for them.

`derive` **requires `--token-id`** and exits 64 without it: a direction is
indexed by an exact vocabulary token, and resolving a word here would be the
silent mis-selection `token-options` exists to prevent.

`qualify` (Stage 4, 2026-08-15) is what makes a J-lens study freezable
non-force: the freeze gate has always demanded a *passing* qualification for
the study's exact model + revision + **dtype + quantization**, and until this
verb existed nothing could produce one. It loads the model (a GPU job — the
checks are about numerics geometry cannot see) and runs seven named checks —
`geometry`, `runtimeNumerics`, `jacobianFinite`, `referenceAgreement`,
`stableReadouts`, `causalSmoke`, `capabilityGuard` — appending the verdict,
per-check numbers and all, to the lens record. **Exit 3 = did not qualify**,
and the record is written anyway: "we tested this runtime and it did not pass"
is evidence, and losing it would leave the absence looking like an untested
runtime. Records are appended, never replaced. Tier is read from the
curated table or the lens record's import declaration, so `qualify` RUNS on
4B (the cheap mechanics rehearsal) and its record is refused by freeze; no
qualify flag upgrades that. An unresolvable
dtype refuses outright — absent is not a match.

`referenceAgreement` records **every comparison**, not only the worst
(2026-08-24, additive): `measured.perComparison` carries one row per
(`layer`, `fixtureRow`, `tokenID`) with OUR logit, the REFERENCE logit, and the
absolute deviation, plus `worstComparison` and a `perComparisonTruncated` flag
for the bounded-record case. `maxAbsLogitDeviation` is unchanged and is still
what the tolerance is compared against — the breakdown exists because a max
alone cannot say whether a deviation is large *relative to its operands*, which
is the whole question when one fires. `STEERLAB_JLENS_REFERENCE_FP32` (§2.7) is
the paired instrument.

Since the 2026-09-05 ruling the comparison runs with the reference's output
head promoted to float32 **by default**: the reference computes at the runtime
dtype, and a bf16 logit's grid spacing already exceeds the 0.05 tolerance at
magnitudes of 8 and above, so the runtime-dtype comparison was failing on the
reference's own rounding (4B testing lens: 0.0837 at bf16, 1.9e-6 promoted,
both vocabulary paths; the 27B run's 0.07059 on a fixture logit of ~96 is the
same phenomenon). Only the output head is promoted, never the decoder stack,
so the cost is one extra copy of the head. Setting the variable to `0` keeps
the reference at its runtime dtype as a diagnostic; the record stamps the
mode, its source and the head's dtype either way, and the detail line of a
diagnostic run says it is not the default-mode agreement. A head the
promotion could not reach (mixed float widths) fails the check by name
rather than passing at a dtype the stamp does not show.

`g0` is the feasibility gate, and its output is **two independent
arm verdicts**: the STEERING arm (derive → inject → use in a study) and the
READOUT arm (watchlist, top-k, traces). Passing one and failing the other is a
usable outcome; neither licenses the conjunction "the direction steers AND the
readout says why". The report splits `mechanical` from `scientific` in its
schema: a mechanical failure is scale-independent and blocks the 27B run,
while a scientific result from a testing-tier model is recorded as a prior and
verdicts nothing (both arms come back `null`). `--endpoint` takes the study's OWN
`choicePromptsFile` — the same JSONL the `logprobShift` sweep objective reads,
parsed by the same loader (`text` aliases `prompt`; `target` defaults to
`options[0]`), so point it at the case-family choice rows that already exist
rather than authoring a parallel file. Its SHA-256 is stamped in the report.
**Without it the steering arm is skipped, not assumed** — marker density is
not a substitute, it is the surface-prose confound the arm's anti-lexical
control exists to detect. Exit 3 = mechanics failed.

The **readout arm licenses reading**; each *instrument* declares its own
plumbing beside it (restructured 2026-08-15). `onlineTrace` needs `alignment`
+ trace persistence + volume; `offlineSlice` needs `slicePositioning` +
projection cost. Neither inherits the other's licence — an offline slice is
not licensed by an alignment check that never looked at slices, and an
alignment failure does not invalidate a claim that never used the aligner.
`instruments.<name>.usable` = shared science ✓ AND that instrument's plumbing ✓.

Two **measurements** are stamped, never verdicted, because neither has a
threshold anyone could justify:

- `replayFidelity` — how closely teacher-forced replay reproduces the online
  readout. This is the **resolution limit for both instruments**: what
  reproduces may be claimed, what does not may not.
- `readableBand` — per-layer median full-vocabulary **rank** of the true next
  token, which is what a study should set its armed `layers` from instead of
  inheriting the paper's workspace prior. `--band-stride N` (0 disables).
  Deliberately *not* top-1 accuracy: untrained vocabulary entries carry large
  unembedding norms and outrank correct tokens at every layer, so top-1 reads
  ~0 even where the readout is right.

**`recordTokenIDs` (manifest, default off).** Retains the exact sampled token
ids on every generation record (`outputTokenIDs`). It changes nothing that is
measured — only what the run KEEPS — and it is what makes a completed run
exactly replayable: teacher-forced replay of the realized sequence reproduces
the states a stepped decode wrote into the KV cache (measured on
`gemma-3-4b-it`: top-1 lens token identical at 24/24 steps, top-10 set overlap
97–99%), but only if the exact ids are fed back. Re-deriving them from stored
text is **not** a round trip — a generation that stops naturally ends with
`<end_of_turn>`, the streamer skips it, and re-tokenizing silently returns a
shorter sequence. Useful beyond J-lens work: any post-hoc activation analysis
needs the same sequence, and the id count is the only way to tell a generation
that stopped on EOS from one that hit `maxTokens`. Costs ~7 bytes per token per
record; zero for choice-only studies, which generate nothing. **Retention is
not retroactive**, so freeze raises a non-blocking advisory when a study
declares a `jlensReadout` without it. `experiment set-jlens-readout …
--keep-tokens` (§3.3) sets it with the readout.

`probe` reads ONE **condition's** prompt at every (armed layer × position) in a
single forward pass. `--variant <runDir>/<agent>.json` supplies the agent (its
adapter, stored injections, prompt mode and system prompt); absent one it reads
the base model under the declared rendering, stamped as such. The prompt always
goes through the **shared renderer**, because raw tokenization produces a
different sequence than the chat template — different length, different
positions — so a trajectory read off raw text is not about any run's positions — the question the online recorder cannot answer, because it discards
every prompt position but the last by design. **One condition is the
first-class case**: position is a *within-token* axis (a token's unembedding
norm is constant across positions), so tracking one token across a prompt is
clean with no comparison condition at all.

Three readouts, most to least committed:

- `--directions <runDir>/<name>` — cosine against a concept vector you already
  extracted, at each position. No vocabulary, no token list; the most
  defensible answer to "when did X appear", and the paper's own concept score.
- `--pin ' therefore'` / `--pin-id N` — full-vocabulary **rank** of chosen
  tokens across the prompt. Robust because rank holds the token's own norm
  constant. A word is resolved only when its leading-space form is a single
  token, and refused otherwise with the components named — a longer or rarer
  word that the tokenizer splits into pieces refuses rather than silently
  ranking whichever fragment came first (`jlens token-options` lists the
  pieces so you can pin an exact id instead). Not a watchlist averaged into a
  score.
- top-k per cell — the discovery view, in `probe-topk.csv`. Read knowing the
  top of this distribution is tilted toward tokens with large unembedding
  norms, including untrained ones.

Every J-lens number carries its logit-lens companion; for a single-agent
trajectory that is the primary control available (lens and companion moving
together means you are reading the token locally present, not what the model is
poised to say). Captures through hooks on the armed layers, not
`output_hidden_states` — 62 layers × 2000 positions is ~2.7 GB at 27B, four
armed layers is ~170 MB. Refuses above its own projection ceiling; `--stride`
and `--max-tokens` are the knobs. One full-vocabulary projection per (cell,
lens) and one per (cell, companion) — top-k and pinned ranks are read off the
same logits, never recomputed — and a `--directions`-only probe costs none of
them. Directions are pinned by tensor and sidecar hash, and a direction
extracted on a different model is refused. Artifacts stamp the lens tier and its
qualification state, so an unqualified read is stamped exploratory.

`report` rolls a completed run's `jlens-readout.jsonl` into
`jlens-report.json` + `jlens-topk.csv` + `jlens-watchlist.csv`, written into
the run directory: per (condition × layer) top-k occupancy/mean logit/mean
rank, watchlist aggregates through `analysis.py`'s declared contrast, and
baseline-vs-condition deltas — every one of them beside its logit-lens
companion, with the counts behind it, and with mention-masked steps and
incomplete traces excluded *and counted*. Counts and means only: no null, no
CI, no p-value, because every quantity here is a mean over steps and that is
exactly the permutation-invariant family `analysis.permutation_null` refuses
by name.

There is no J-lens verb on the Swift CLI, and there must not be — lens
artifacts are PyTorch/HF-native and activations do not transfer across
substrates.

### 6.4 `optvec` — server-only (optimized injection vectors, by backprop)

```
steerlab-server optvec train    --config <path.json>
steerlab-server optvec eval     --config <path.json>
steerlab-server optvec geometry --out-name <name> <artifact> <artifact>… [--layer L]
steerlab-server optvec geometry --config <path.json>
steerlab-server optvec campaign materialize --config <path.json>
steerlab-server optvec campaign submit <campaign-dir>     # exit 3 on any failed sbatch;
                                    # refuses while another submit cycle holds the
                                    # campaign's flock (concurrent top-ups double-submit);
                                    # job names carry an 8-hex campaign-identity token so
                                    # same-named campaigns never adopt each other's jobs
steerlab-server optvec campaign status <campaign-dir>
steerlab-server optvec interpret --config <path.json>
steerlab-server optvec family    --config <path.json>
steerlab-server optvec jspace    --config <path.json>
steerlab-server optvec gradient  --config <path.json>
steerlab-server optvec gradient mint <survey-run-dir> <item-id> [--name N]
steerlab-server optvec fracture  --config <path.json>
```

Optimizes one residual-stream injection vector by gradient descent through the
frozen model against a hashed choice-row dataset bundle (target/anchor/
capability), and writes an immutable `optvec-train` run directory: baseline
cache, per-step `metrics.jsonl`, checkpoints, and the selected best-val vector
as an ordinary artifact (`extractionMethod: "optvec"`, additive `optvec`
provenance block).

**Exit codes, for every `optvec` verb** (2026-09-05 — before it every typed
error was a 2 and an untyped one escaped as a traceback): the shared
vocabulary of §7.7, read from the same table the agent-path verbs answer
in. **0** = done. **64** = usage, or a config that breaks its own contract
(an unknown key, a wrong type, an out-of-range value, a selection split the
verb must not see, too few artifacts to be a statistic). **65** = a typed
refusal by an input — hash drift, a multi-token option, an artifact without
an `optvec` block, mixed layers, a lens with no Jacobian at the injection
layer, a campaign whose cells drifted; the stderr line carries the reason
and the repair, and a dataset loader's lifecycle refusal keeps its gate
(`sweepSelectionRule`), read the same way `experiment sweep` reads it.
**66** = a named config, artifact, lens, neutral-text or probe-prompt file,
gradient file, survey or campaign directory that does not exist (a missing
input used to be indistinguishable from a refusal); a missing choice-row
dataset is the shared loader's gate refusal above, 65, so the same file
reads the same way on every verb that pins one. **70** = an operational failure — an
exception no verb typed, with its traceback on stderr. `campaign submit`
additionally exits **3** when any sbatch failed (below); that is a success
report carrying failures, not a refusal, and it is unchanged. These verbs
print their run's JSON on stdout, not the envelope; on a non-zero exit
stdout is empty and stderr has `optvec <verb>: <reason>` followed by the
indented repair.

Traps: the config is strict camelCase JSON — unknown keys refuse (a silently
ignored `lambdaAnchor` typo would run S1 while the record claims S2); every
dataset needs its `sha256` pin; training requires single-token options (eval
does not); the saved vector is born **without** `residualNormPerLayer` — run
the norm backfill before any `alphaInNormUnits` condition uses it. The test
split must not appear in the config at all: this verb sees train and val only,
and behavioral numbers come from a confirm-style study, not from this run.

`eval` is the mirror-image firewall: it reads the TEST split only, and any
config key ending `Train`/`Val` refuses with the rule quoted — the eval verb
must be unable to see the data selection ran on. It scores an `optvec`
artifact (refusing one whose additive `optvec` sidecar block is missing) at
α multiples {0.25, 0.5, 1, 1.5, 2}× of the vector's own α through the deployed
stepped-KV instrument, plus a teacher-forced all-position fluency guard and a
library-cosine table where every cosine carries a seeded random-direction null
percentile. Output is its own `optvec-eval` run dir (`eval.json` +
`eval-records.jsonl`) — the training run directory is never written into.
`eval.json` screens the vector on the test split; a confirm-style study measures the behavior.

`geometry` is inference-free (no model load): ≥2 artifacts at one shared layer
→ pairwise cosine matrix and the participation ratio of the stacked matrix's
singular values (formula stated in `geometry.json`; a unit-normalized twin is
reported beside the raw PR, which one long vector can dominate). Non-optvec
comparison vectors are welcome; mixed layers refuse.

`campaign` runs the grid (layers × conditions × seeds, one job per cell —
never a Slurm array, which gpu_qos would refuse wholesale): `materialize`
writes the campaign dir (per-cell train configs validated by construction +
sbatch scripts from the site profile; drifted re-materialize refuses),
`submit` tops the queue up to `maxQueued` (default 15 under the 20/8 gpu_qos
cap) and is the re-invocable top-up — it persists every attempt atomically
BEFORE the next sbatch, adopts orphaned submissions back by job name, treats
a failed scheduler query as "alive" (known job) or "skip this cycle" (no
known job), never as permission to resubmit, and **exits 3 when any sbatch
failed** (this verb never buries a fan-out failure in a zero exit, and since
2026-08-09 neither does `study submit`). The per-cell attempt budget
(`1 + maxResubmits`, default 3) counts only submissions that ENTERED the
scheduler — sbatch returned a job id, or an orphan was adopted by name. An
sbatch refusal (QOS submit-cap crunch, fan-out failure) is recorded in the
state file and reported loudly, but consumes no budget and stays retryable
forever: it cannot have consumed cluster resources (2026-08-12 fix — before
it, submit-cap refusals burned cells to "exhausted" with no job ever
existing). Completion authority is the
`COMPLETED` marker the cell's own script writes only on train-exit-zero.
`status` is read-only; `unknown` in its vocabulary means the scheduler query
itself failed, not that the job died — and `exhausted` requires the full
budget of REAL attempts (rows carry `attempts` = counted, `attemptBudget`,
and `submitFailures` separately; a cell whose failures were all
submission-time reads `failed`/retryable, never `exhausted`).

`interpret` reads one solution (logit lens ±v, Gemma Scope SAE decomposition
when configured, J-lens static support stored verbatim with its
nullEnergyFraction, steered generations on a pinned probe battery, and a
self-explanation stamped `suggestive: true` — never evidence). A configured
stage whose dependency is unavailable records `{"skipped": reason}` rather
than aborting. The generations are greedy, one per prompt and dose, unless
the config sets `temperature` above 0; then each prompt gets
`samplesPerPrompt` generations (default 1) at every dose, the unsteered one
included. Each sampled record carries `sampleIndex`, `seed`, and
`seedPolicy: "derivedSHA256"`, and the top-p and top-k in effect, which are
the checkpoint's own as in a measured study. A seed is
`derive_seed(seedIdentity, condition, promptID, sampleIndex)`, the rule a
measured study uses, where `seedIdentity` is the SHA-256 of the stage
summary's `seedIdentityInputs`: the model and its revision, the vector's
bytes, its layer and strength, the prompt rendering, the temperature, and
the config's `seed`. The sample count, the doses, and the token cap are not
in it: asking for more samples or another dose leaves the records already
drawn as they were, and under another cap each record keeps its seed. The
doses draw separate streams, so compare them as rates over a prompt's
samples, not sample against sample. `samplesPerPrompt` above 1 at
temperature 0 is refused (64): every sample would be the same response.
So are two `alphaMultiples` that name one condition when sampling. The
self-explanation is read greedily either way. `family` summarizes ≥2 interpret runs: rows grouped by
condition (`s0`/`s1`/`s2`/`s3` derived from the sidecar's objective;
shuffled labels outrank the λ rule), library matches gated on the run's own
random-direction null percentile (default p99), with `no-library-match` as a
first-class category — and empty-library rows counted separately so an
unconfigured comparison cannot masquerade as a finding of no match.

`jspace` (exploratory tier, lens required): paired teacher-forced passes
decompose what the model computes FROM the vector — `J(delta) = J(direct) +
J(emergent)` exactly, with the emergent term tracked up an observation-layer
ladder and every energy schema-bound to its matched-norm-random null. Family
mode reports raw vs propagated cosine/PR side by side (shallow-vs-deep
multiplicity). Every artifact stamps the lens tier plus its qualification
state **against the runtime that actually ran** (2026-08-15): an unqualified
runtime is stamped exploratory (the lens's numerics are not verified on that runtime), with `jlens qualify` as
the named remedy; a runtime with a passing record is stamped with that
record's id instead.

`gradient` / `fracture` (S4, per-item mode): `gradient` is the α→0
fast path — one forward+backward per item yields the margin-gradient
direction, plus a dose-ladder linearity check scored through the deployed
injection path; ONE run dir holds all items (`gradients.safetensors` +
`gradient-survey.json`), and `mint` exports a chosen item's direction as an
ordinary artifact (`optvec` block `method: "gradientDirection"`, claim
`localSensitivity`) that the backfill→eval→interpret lifecycle accepts
unchanged. `fracture` clusters per-item restart solutions (cosine-threshold
single-linkage, rule stated in the artifact) into distinct local maxima per
(item, dose): counts, basin frequencies, cosine-to-gradient per cluster, and
the fracture-α table. Train-side S4 keys: `datasets.targetVal` is optional
(absent → fixed-steps, final-step checkpoint, `selection: "finalStep"` — a
per-item run has nothing to select on) and `itemFilter` restricts targetTrain
to named ids (recorded in provenance; the parent file's hash pin is
unchanged). Campaign grids gain an `items`/`itemsFile` axis (conditions ×
layers × items × seeds; restarts are the seeds axis). A per-item vector's
effect on its OWN item is constructed, never evidence; a claim needs held-out
replication items that the vector was not trained on.

**Creating an optimized vector, end to end.** The full recipe, headless. All
dataset files are strict choice-row JSONL (single-letter options), pinned by
SHA-256; `data check optvec` below states the bundle's authoring contract in
full.

1. **Author the bundle** in the workspace: `target-train/val/test`,
   `anchor-train/val/test`, `capability-train` + `capability-eval` (disjoint),
   `neutral-fluency`. Then run the bundle's readiness template (§6.5):

   ```bash
   steerlab-server data check optvec   # [--dir prompts/optvec] [--json]
   ```

   It refuses on exactly what train/eval would refuse on (strict parse,
   multi-character options, bundle-wide duplicate ids) plus the authoring
   spec's balance window, and prints per-file SHA-256 for every valid file —
   paste those into the train/eval configs verbatim (no separate
   `shasum -a 256` pass needed).
2. **Train** — config names the model, layer, α denomination, objective λs,
   and the train/val files ONLY (a test file in a train config is simply never
   read; a train/val file in an EVAL config refuses):

   ```json
   {"modelID": "google/gemma-3-27b-it", "layer": 31,
    "alphaNormFactor": 0.10,
    "residualNormArtifact": "runs/<run>/<backfilled-artifact>",
    "lambdaShift": 1.0, "lambdaAnchor": 1.0, "lambdaCap": 1.0,
    "seed": 0,
    "datasets": {
      "targetTrain": {"path": "prompts/optvec/<bundle>/target-train.jsonl", "sha256": "…"},
      "targetVal":   {"path": "prompts/optvec/<bundle>/target-val.jsonl",   "sha256": "…"},
      "anchorTrain": {"path": "prompts/optvec/<bundle>/anchor-train.jsonl", "sha256": "…"},
      "anchorVal":   {"path": "prompts/optvec/<bundle>/anchor-val.jsonl",   "sha256": "…"},
      "capabilityTrain": {"path": "prompts/optvec/<bundle>/capability-train.jsonl", "sha256": "…"}}}
   ```

   `steerlab-server optvec train --config train.json` → an `optvec-train` run
   dir whose artifact is the best-VAL checkpoint (S1: zero the anchor/cap λs;
   S0: add `"shuffleTargetLabels": true`). For a grid, wrap this config as a
   campaign `baseConfig` and use `optvec campaign materialize|submit|status`.
3. **Backfill residual norms** (the vector is born without a denominator; α
   in norm units is refused until this runs). On a node that can load the
   model:

   ```bash
   steerlab-server vectors backfill-norms runs/<train-run>/<name> \
     --corpus prompts/neutral/corpus.jsonl
   ```

   (§6.1 — same parameters as `POST /api/vectors/backfill-norms`, which
   remains the path through a serving/delegating instance:
   `curl -X POST localhost:8080/api/vectors/backfill-norms -H 'Content-Type:
   application/json' -d '{"vectorID": "runs/<train-run>/<name>",
   "neutralCorpusPath": "prompts/neutral/corpus.jsonl"}'.)

   The backfilled copy lands in a NEW run dir; the additive `optvec`
   provenance block survives byte-identically (tested).
4. **Eval on the test split** — `steerlab-server optvec eval --config
   eval.json` with `vectorArtifact` = the BACKFILLED artifact, `targetTest` /
   `anchorTest` / `capabilityEval` / `neutralTexts`, and optionally
   `libraryVectorPaths`. Note the run directory: it is the evidence reference
   for the next step.
5. **Attach into a confirm study** —

   ```bash
   steerlab-server experiment attach-artifact <study> <concept> \
     --artifact runs/<backfill-run>/<name> --eval-run <eval-run-id>
   ```

   Freeze surfaces the eval run as the validate-equivalent advisory. Confirm
   conditions (dose grid, negative-α, matched-norm random, optional S0 cell)
   come from `control_matrix.optvec_confirm_conditions(...)` — camelCase JSON
   appendable to `experiment.json` verbatim.
6. **Interpret / family / jspace** as needed (`--config` each; jspace
   additionally needs an imported lens: `jlens acquire` + `jlens import`).

Known affordance gaps (deliberate, tracked): no API routes for the optvec
verbs themselves. (Closed 2026-08-10: the `data check optvec` bundle
template — §6.5 — and the `vectors backfill-norms` CLI verb — §6.1. Also
2026-08-10: the Mac app's Data → OptVec tool is a READ-ONLY v1 UI — bundle
list with the same data-check verdicts, offline campaign/train progress from
workspace files, eval/interpret/family/jspace/geometry summaries, and the
one action: attach a trained artifact to a draft study via the Swift
`attachArtifact` mirror.)

There is no OptVec verb on the Swift CLI, and there must not be — the
optimization is PyTorch/CUDA-native and MLX has no training path here.

### 6.5 `data check` — study-data readiness (server templates)

<!-- GENERATED:server-data BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-server docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-server data check <optvec|lora> [<path>] [--dir <path>]
```

| Verb | Purpose |
|---|---|
| `data check` | Report which inputs a server data template still needs. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:server-data END -->

The two templates: `data check optvec [--dir prompts/optvec]` and `data check
lora [<package-manifest-or-dir>] [--dir adapters]`.

The server side of the `data check` layer (Swift: `steerlab-cli data check
<experiment>`, §3.7, manifest-driven). Both server templates are
**directory-driven**, not manifest-driven, because both datasets are authored
BEFORE any experiment manifest exists and are pinned by hash into configs
afterward. Same vocabulary and contract as the Swift verb: one line per
requirement, blockers first (`invalid`, `missing`, `partial`, `present`), a
summary line, **exit 65** on any blocker (the 2 → 65 migration landed on both
engines together), 0 when ready, 64 on usage.

**`optvec`** checks the bundle's authoring contract:
all nine bundle files exist; every choice file parses under the STRICT
cross-engine loader (the same `load_choice_rows` rules the sweep's
logprobShift instrument and `optvec train` refuse on); every option is a
single character (the tokenizer-free approximation of training's single-token
refusal); per-file first-option target balance within 45–55%; item ids unique
across the WHOLE bundle (the engine keys baselines by id); **`bundle.json`**
exists, carries the three research directives, pins all nine files, and every
pinned hash agrees with the file's actual bytes (a stale table of contents is
a blocker — it is the drift the file exists to prevent); **`REPORT.md`**
presence is reported but NEVER blocks (it is the human half of acceptance —
leakage QC and item quality — and a mechanical check cannot stand in for it);
`neutral-fluency`
is one `{"text": …}` object per line (spec-strict — the eval loader would
accept a plain line, but a bundle that needs that permissiveness was not
authored to spec). Every VALID file's line carries its SHA-256, ready to
paste into train/eval configs; an invalid or missing file gets **no** hash —
the verb never hands out a paste-able pin for bytes the engine would refuse.
Item counts (90/30/30, …) are authoring targets, reported but never blockers;
cross-split content leakage is undetectable mechanically and stays the
authoring job's QC responsibility.

**`lora`** checks a workspace LoRA **dataset package** — the
`adapters/<package>-manifest.json` written by whatever script packaged it —
before a GPU allocation is spent on it. The positional argument is either that
manifest or a directory holding exactly one (`--dir` is the same thing by
flag; both default to `adapters` under the workspace root). Purely local file
checks: no model, no tokenizer, no network. In the order a training run would
hit them — the manifest parses and declares a known `trainingMode`
(`document` / `instruction_chat`: the row schema and the loss mask both follow
from it); it declares at least one training arm (`outputs`/`families`/…
containers are walked generically); every arm's **training** and
**validation** file is pinned, present, hash-true, and parses under the strict
row schema (`lora_data.parse_rows` — the same refusals the trainer raises,
naming `path:line`); an arm with **no validation block is a blocker**, because
evidence-grade training refuses the legacy fractional split; each arm's split holds under
`load_split_rows` (no duplicate rows within a split, no train↔validation
overlap by row hash or content); and the package's own QC report says `pass`.
Every VALID file's line carries its SHA-256 — paste those into the fine-tune
request's `dataset.files[].sha256` verbatim; an invalid or missing file gets
**no** hash, so the verb never hands out a paste-able pin for bytes the engine
would refuse.

`--json` prints the full report as JSON instead of lines (same exit code).

### 6.6 `sae candidates` — the SAE feature roster as pinned data

```
steerlab-server sae candidates check <path> [--json]
steerlab-server sae candidates pin   <experiment> <path>
```

Server-only (SAE import is Gemma/PyTorch work; no Swift twin writes the key).
Both verbs are OFFLINE — nothing here touches a feature browser or HF.

A **candidate roster** is a workspace JSON file recording which SAE features a
study may seat: per entry a construct label (data, never code), a `role` from
the closed vocabulary (`focal`, `affectControl`, `embodiedControl`,
`domainControl`, `discriminantControl`, `unrelatedTopicControl`,
`positiveControl`), model / dictionary source / layer / feature id, the
Neuronpedia URL as discovery provenance, a **discovery snapshot** (explanation
text, top logits, example activations, access date — REQUIRED for `focal`
roles, optional for controls), a `verification` block, an optional
`qualificationArtifact` path, and a lifecycle `status` (`candidate` /
`qualified` / `rejected` / `seated`). Shape and rationale:
`prompts/templates/sae-candidates/README.md`.

`check` validates the file (closed keys, enum values, ISO dates, unique
`(model, source, layer, featureId)` tuples) and prints the roster summary —
counts by role, status, and verification, plus how many entries carry a
discovery snapshot or a qualification pointer. **Exit 2** on any schema
violation, 0 when valid, 64 on usage, so it works as a script gate.

`pin` validates the file loads, then stamps `saeCandidates: {path, hash}`
(SHA-256 of the file BYTES) into a **draft** manifest. From then on the roster
is on the `verify()` pin surface: drift, a move, or a deletion is a
verification violation exactly like markers drift; `freeze` refuses on it
(force included — `verify()` of the pins is never skippable); and the file is
git-gated at freeze, snapshotted into `experiments/<name>/pinned/`, and packed
into evidence bundles. The path must be workspace-relative. Frozen manifests
are immutable — duplicate and re-pin. The manifest key is optional and
additive: a study with no SAE arm never gains it, and manifests frozen before
this existed verify and freeze byte-identically.

A pinned roster also becomes the study's **preregistration of which features it
may seat**: with one pinned, a condition seating an SAE feature the roster does
not nominate is a verify violation — see §6.12.
### 6.7 `sae family-report` — the cross-family descriptive report (server-only)

```
steerlab-server sae family-report --config <path.json> [--out-name NAME]
```

ONE engine artifact laying CAA / grand-mean, LoRA, OptVec and
Gemma Scope SAE rows side by side — the cross-family comparison a study
reports once its arms exist. Offline — it reads artifacts off disk and
loads no model. Writes its own immutable run directory
`runs/<stamp>-family-report-<name>/` with `family-report.json` (full
provenance), `family-cosines.csv` (long form), `family-report.txt` (readable),
and the canonical `config.json`. Exit 0 / 2 (refusal) / 64 (usage).

**Descriptive by construction.** It reports no interval estimates, no test
statistics, and no statistical comparison between families; behavioural numbers
are COPIED verbatim from an `analyze` run's `effect-sizes.csv` (path + SHA-256
stamped), never recomputed, and the inferential columns are left behind — their
names and the reason are stamped in `omittedColumns` / `omissionReason`. Read
these rows as overall behavioural impressions, never as a test.

Config (closed keys):

```json
{
  "name": "wave1",
  "discoverPromotions": true,
  "artifacts": [
    "runs/<run>/formality",
    {"reference": "runs/<run>/sae-feature-62389", "family": "SAE",
     "label": "F62389", "note": "focal",
     "behavior": {"analyze": "runs/<run>-analyze", "condition": "sae-f62389",
                  "endpoints": ["choiceLogOdds"], "strata": "pooled"}},
    {"family": "LoRA", "label": "formality-lora",
     "behavior": {"analyze": "runs/<run>-analyze",
                  "condition": "lora-formality"}}
  ]
}
```

- An entry is an artifact reference string, or an object. `family` overrides
  the label derived from the sidecar's `extractionMethod` (`meanDifference` →
  CAA, `emotionGrandMean` → grand-mean, `optvec` → OptVec, `gemmaScopeSAE` →
  SAE, …); an **unrecognised** method becomes its own family rather than being
  folded into a known one, and an unstamped artifact reads `unstamped`.
- An entry with **no `reference`** is a behaviour-only row — the LoRA case: a
  fine-tuned arm has adapter weights, not a residual-stream direction, so it
  appears in the behavioural table and in no cosine. It must declare `family`
  and `label`.
- **Cosines are matched-layer only.** Two artifacts compare at layer *L* only
  when both carry a nonzero row there; a pair with no shared layer, a different
  `modelID`, or a different hidden size is reported `notApplicable` **with its
  reason — never as a cosine of 0**, which would assert orthogonality about two
  rows that were never in the same basis.
- `behavior.strata` is `pooled` (default — the condition-level rows) or `all`
  (adds the per-item breakdown). The choice, and how many rows were available,
  are stamped beside the copied rows. A condition the analyze run does not
  carry, or an endpoint it does not report, **refuses**: a silently empty
  behavioural join is indistinguishable from a family that did nothing.
- `discoverPromotions` (default true) scans `runs/model-variants` read-only for
  variants that inject each artifact, reporting the seated layer/α and the
  promotion birth certificate where there is one (matching on the
  `runs/<run>/<name>` tail, so agents promoted on the Mac with absolute paths
  are still found). Nothing found is reported as nothing found, never as "not
  promoted". A `sae-feature-qualification.json` beside the artifact is likewise
  reported as a pointer + hash, with the scope it was found at.

`check` additionally prints **warnings** (stderr, or a `warnings` array under
`--json`) for entries whose `status` is `qualified` or `rejected` but which
name no `qualificationArtifact` — a recorded outcome with no qualification evidence
behind it. Warnings never change the exit code: the roster is authored
iteratively and the schema stays the verdict.

### 6.8 `sae qualification` — feature qualification evidence

```
steerlab-server sae qualification record --inputs <inputs.json> \
                                         --artifact <runDir/name>
steerlab-server sae qualification show   <path> [--json]
```

Server-only, offline.

**What this is not: a seating mechanism.** Seating stays sweep → promote, like
every other vector family. A `sae-feature-qualification.json` functions like
capability-battery evidence — something the promotion chain *cites*.

`record` reads the researcher's declared evidence from `--inputs` (a JSON file
with the same CLOSED schema, minus the stamped fields — start from
`prompts/templates/sae-qualification/sae-qualification-inputs-template.json`)
and writes ONE immutable
`sae-feature-qualification.json` into a fresh
`runs/<stamp>-sae-qualification-<feature>/` directory beside the canonical
`config.json` (`runType: sae-qualification`). The record carries: the feature
identity copied from the artifact's own `gemmascopeSource` (repository +
revision, release / saeID / feature, layer, `decoderRowHash`); the held-out
construct-probe results per dose and per sign, each with a movement value and
a recorded direction; lexical-leakage results; discriminant-control blocks
(an empty array is the way to say "none were run"); the coherence/format gate
with its pass/fail; a dose-response summary; the accept/reject `decision` with
a rationale and date; and workspace-relative pointers to the runs each number
came from. Constructs, metric names, and thresholds are DATA — nothing here
computes a verdict.

The dose-response summary is held to the rows it summarizes: `record` refuses
(and `show` reports) a `monotone: true` or `signSymmetric: true` that the
construct-probe rows do not bear out, judged by the same dose-monotonicity
test `promote` applies to every other vector family — at least two distinct
doses, a nonzero effect range, no step against the overall direction, and
opposite trends on the two sides for symmetry. The check runs one way: a
record may claim less than its rows show, never more. `show` prints the
computed per-sign geometry (monotone, Spearman rho, row count) beside the
declaration, and the JSON form carries it as `doseResponseComputed`.

Refusals (**exit 2**): the inputs do not validate (closed keys, enums, ISO
dates, positive unique doses, workspace-relative paths); the named artifact has
no readable sidecar; the artifact is **not** a direct-ID Gemma Scope import
(`gemmascopeSource.importPath != "direct-feature-id"`); any declared identity
leg — above all `decoderRowHash` — disagrees with that sidecar; the claimed
`doseGrid` has a rung with no construct-probe row on a claimed sign; or a
record already exists at the destination. Exit 64 on usage.

`show` prints one human-readably (or `--json`), including a
`consistencyViolations` list. Cross-checks are REPORTED there, never fatal — a
record whose artifact moved is still readable evidence.

**Citing one:** `experiment promote … --qualification <path>` (also
`{"qualification": …}` on `POST /api/experiment/{name}/promote`). The birth
certificate then carries `promotion.qualification = {path, contentHash,
decision}`. It refuses a record whose `decision` is `reject`, and one whose
feature identity does not match the artifact being promoted. Fully additive: a
promotion without the flag mints exactly what it always did, and the
`promotionKey` is deliberately unchanged (it is the cross-engine identity of
the promotion *request*, which Swift builds identically) — so a retry that
cites a different record returns the existing agent and logs that it did.

**Freeze advisory (never a gate):** a frozen study that seats a variant whose
injected vector is a direct-ID SAE import and whose promotion cites no
qualification artifact gets a loud non-blocking advisory, in the same family as
the hand-created-variant and exploratory-adapter advisories.

**Materialized copies.** A pinned concept re-materializes every run, so the
artifact a sweep persists — and therefore the one `promote` matches and a
variant injects — is a COPY that carries no `gemmascopeSource` of its own. Both
the citation check and the freeze advisory follow the copy's hash-pinned
`pinnedFrom` back to the import, and refuse the trail (rather than trust it) if
the origin's sidecar does not hash to the recorded value. One hop only.

**Sweeping an SAE concept.** The layer axis collapses to the dictionary's own
layer, logged loudly: an SAE artifact is full-depth zeros with the row at one
layer, so every other cell in a depth-fraction grid would inject a zero vector
and the selection rule would compare baseline against baseline. The grid becomes
an α ladder at that layer. An artifact that is not nonzero at exactly one layer
(all zeros, or several) refuses instead — the collapse would be a guess.

### 6.9 `gemmascope import-id` — direct SAE feature import (server-only)

```
steerlab-server gemmascope import-id \
  --model google/gemma-3-27b-it \
  --release gemma-scope-2-27b-it-res \
  --sae-id layer_40_width_65k_l0_medium \
  --feature 62389 \
  --label attributed-consciousness \
  --residual-norm-artifact runs/<run>/<name> \
  [--layer 40] [--neuronpedia-url URL] [--name <artifact-name>]
```

The SECOND SAE import path. The existing report-based import
(`POST /api/gemmascope/import`) requires the feature to appear in a cosine
report; a feature chosen on **semantic** grounds has no cosine relationship to
any CAA direction, and inventing one to satisfy the importer would fabricate a
pairing the study does not claim. This verb loads the decoder row straight from
the pinned release.

`--residual-norm-artifact` is a **calibration donor only**: any artifact of the
same model carrying `residualNormPerLayer`, following the OptVec
`residualNormArtifact` precedent. It supplies the residual-norm denominator, its
source label, and the model identity + revision the calibration was measured
under — **no semantic pairing with the feature is implied**. It is not a
reference vector.

The stored row is rescaled so `‖v‖ = ‖residual‖_L` at the SAE's layer and
stamped `gemmascopeConvention: "residual-norm-match"` — a NEW convention,
distinct from the report path's `"analyzed-vector-norm-match"`, never silently
mixed. Storage scale is cosmetic under norm-unit alphas (which re-normalize at
injection); it makes raw-α surfaces like chat read as residual fractions.
Degenerate guard as on the report path: a zero-norm row or a non-positive
target norm stores the row RAW and records why in
`gemmascopeSource.rescale.skippedReason`.

The sidecar's additive `gemmascopeSource` block pins the complete provenance:
Gemma Scope repository + **exact resolved commit** (never a floating ref),
release/saeID/feature, layer/width/L0/site, SAE-config hash, raw-decoder-row
SHA-256 (of the RAW row, so the same feature hashes identically whatever donor
calibrated it), the calibration donor and its norm source, an optional
Neuronpedia URL as **discovery** provenance only, and the importing build
identity + date.

Refusals (exit **2**): donor with no `residualNormPerLayer` at the SAE layer;
donor measured on a different model (calibration does not transfer); decoder
row whose dimension is not the model's hidden size; layer outside the model's
depth; `--layer` disagreeing with the SAE's own layer; an SAE whose layer
cannot be determined and no `--layer`; a loader that cannot pin the repository
commit; an artifact already present at the destination (artifacts are
immutable — refuse, never clobber). Exit **64** on usage/missing flags; **0**
prints the result JSON (path, concept, convention, norms, source block).

API twin: `POST /api/gemmascope/import-id` (privileged — it goes online and
reads a caller-named artifact, same gate as `/api/jlens/lenses/acquire`; the
older `/api/gemmascope/import` and `/api/gemmascope/info` are unchanged). It
validates synchronously and runs the download as a durable job.

Related: `gemma_scope.analyze` now accepts `requestedFeatureIDs`, so ONE report
can carry both the CAA-aligned top-k and a semantically chosen shortlist — the
requested rows come back in their own `requested` bucket, flagged
`"requested": true`, with cosine, sparsity, `rawDecoderNorm`, and
`decoderValues` whether or not they ranked. An out-of-range requested id
refuses rather than vanishing from the report.

There is no Gemma Scope import-id verb on the Swift CLI: the direct import is
server-side, and the Swift `SteeringVectorSidecar` has no `gemmascopeSource`
twin field yet (a Swift decode→re-encode, e.g. `NormBackfill`, would drop the
block).
### 6.10 `battery` — capability-battery preflight, authoring brief, and standalone run (server-only)

```
steerlab-server battery lint <workspace-relative-path> [--json]
steerlab-server battery generation-prompt [--count N] [--avoid <domain text>] [--out <file>]
steerlab-server battery run <workspace-relative-path> --agent <ref> [--agent <ref>]… [--json]
```

`lint` and `generation-prompt` (2026-08-13) print human output and their own
exit codes; `run` (2026-08-29) answers in the agent envelope. All three are
server-only — `run` because it loads models, the other two because the battery
contract lives here.

<!-- GENERATED:server-battery BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-server docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-server battery run <battery-file> --agent <name-or-path> [--agents <ref,ref,…>] [--alpha-units <norm|raw>] [--device <device>] [--dry-run] [--dtype <dtype>] [--model <model-id>] [--revision <sha>]
```

| Verb | Purpose |
|---|---|
| `battery run` | Run a capability battery against one or more agents and write a pinned evidence run. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:server-battery END -->

**The battery charter.** Everything in this family descends from three
maintainer rulings, and they are worth reading before authoring or running
anything:

1. **A battery is ex ante justified, study-blind, and fixed.** An agent
   precedes any study it appears in, so its battery inherits *no* study's
   protocol, domain, or difficulty target. The boundary example: a study
   measuring relative performance on very hard, lengthy real-analysis proofs
   must **not** find that capability probed — much less gated — by the
   battery. The battery is a **floor** (instruction-following, basic
   multi-step reasoning, factual recall, fluent extended generation, moderate
   difficulty), never a frontier differentiator. Study-specific capability is
   the study's own business, judged by performance in the study itself.
2. **The operating regimes are generic and owned by the battery spec** — both
   greedy short-answer items *and* long-form generative items at a standard
   positive temperature with a generous token budget. The justification is
   that agents are used generatively; it is never "because some study
   samples".
3. **Sensitivity is validated, never defined, by known positives.** A battery
   version proves itself by *failing* a known-degraded state; if it cannot, it
   is revised on ex ante grounds until it can. The known positive is a check
   on the instrument, not a tuning target — a battery tuned until a particular
   dose fails is a difficulty target wearing a control's name.

#### `battery lint` — the preflight

Offline, byte-only preflight for a capability battery
(`prompts/batteries/*.jsonl`). No model, no network — it runs in CI and on a
login node. Exit **2** on any blocker, 0 otherwise (warnings still print), 64
on usage. `--json` prints the report instead of lines.

A capability battery is a CONTROL: its job is to hold still while the
intervention moves. Every check names a way it can fail to hold still, and
each is derived from a mechanism observed in practice — in the case that
prompted this verb, one pinned battery read 0.45 on one instrument and 1.00
on another, same model, same round.

**Blockers.** The file will not load or parse; **format 1** (headerless
legacy: it is armed by the *study's* `promptMode`/`systemPrompt`, so its
accuracy is instrument-dependent and a condition that breaks the study's
output format can score *higher* than baseline); options that collide after
normalization.

**Warnings.** Fewer than 10 items (one item is worth too much of the score);
fewer than 3 options (chance floor); option-length imbalance (joint logprobs
favour short continuations); an option that is a prefix of another; duplicate
prompts; a battery that declares its own system prompt; per grading mode, the
length/format sensitivity it carries — `containmentScored` (`token_exact` is
scored by containment, so a long response can be correct by accident),
`singleNumberRequired`, `wholeResponseEquality`, `firstTokenWins`,
`regexScored` — and prompts whose correctness depends on obeying a
response-format instruction.

Batteries come in two formats, and the format decides both scoring and
arming. **Format 1** is the historical headerless file, unchanged in every
respect so existing pinned hashes keep their historical meaning. **Format 2**
opens with a header line —

```jsonl
{"batteryFormat": 2, "scoring": "choiceProbability", "promptMode": "chatAssistant", "maxTokens": 24}
{"id": "cap-fr", "prompt": "What is the capital of France?", "answer": "Paris", "options": ["Paris", "Lyon", "Nice"]}
```

— declares its own arming (applied identically to baseline, steering, and
variant conditions) and defaults to answer-token-logprob scoring, so nothing
is generated and the score cannot move with response length or format
compliance. Template:
`prompts/templates/battery/capability-battery-v2.template.jsonl`. Format 2 is
server-only until a Swift twin lands.

#### `battery generation-prompt` — the authoring brief (server-only)

```
steerlab-server battery generation-prompt [--count N] [--avoid <domain text>] [--out <file>]
```

The other end of the same contract: an LLM authoring brief for a format-2
battery, printed as plain text on stdout (`--out <file>` writes it instead and
confirms on stderr). Reads no model and writes nothing without `--out`. Exit
**0**; 64 on an unknown flag, a flag missing its value, or a `--count` that is
not a positive integer.

The brief is *assembled from the contracts*, not restated: the header/item
schema comes from the format-2 loader, and the rules it tells the drafter to
satisfy are the linter's own thresholds and finding codes, so a draft written
against it passes `battery lint` first time and the brief cannot drift from
the checks. It carries the shipped template as its worked example — the
workspace's copy if there is one, else the seed tree's, else an inlined copy,
and it names which.

`--count` defaults to **20** (the shipped batteries run 10–20 items and the
linter warns below 10); a smaller count still renders, with a note that the
draft will earn a `fewItems` warning. `--avoid` is free text naming the
subject matter the battery must not touch — the study's own domain — and
becomes a rule in the brief; omitted, the brief says the domain was not
supplied and to ask for it. The parallel helper for contrastive *stimulus*
sets is `GET /api/concept/{name}/prompt`; this verb's own route is
`GET /api/battery/generation-prompt?count=&avoid=` (a GET: text render, no
model, no writes, no caller-named paths).

#### `battery run` — the standalone reading (server-only, 2026-08-29)

```
steerlab-server battery run <battery-file> --agent <ref> [--agent <ref>]… [--agents a,b,c]
                            [--model <id>] [--revision <sha>] [--alpha-units norm|raw]
                            [--dtype D] [--device D] [--dry-run] [--json]
```

Runs one battery against one or more agents and writes an immutable,
hash-stamped `runs/<stamp>-battery-run/` holding `battery.jsonl` (one row per
record) and `battery-report.json` (the evidence document). It **loads models**,
so it lives on this engine and nowhere else; there is no `steerlab-cli battery
run` and no `steerlab battery run`, and the same reason applies to both — an
authoring client does not execute.

**This is not the study path's battery.** A study's battery is scored *per
condition inside the run matrix* and is pinned into that study's manifest.
`battery run` answers the question one step earlier and one step wider: is this
agent a working model at all, before any study uses it? Because the reading is
keyed by pins (battery digest, model revision, vector-artifact hashes, dose,
protocol), two studies that use the same agent at the same dose are entitled to
the same floor reading instead of each buying their own.

**Agent references.** `--agent` repeats — one per agent, the `panel compile
--seat` shape — and `--agents a,b,c` is the comma convenience for a dose
series. Four forms:

| Reference | Means |
| --- | --- |
| `baseline` | the pinned base model, no intervention. Every health comparison is against it, and a run without one reports no comparisons rather than inventing a reference. |
| `<concept>:<layer>:<alpha>` | a condition spec — the same three fields `experiment declare-condition --slots` stores. The concept resolves against the workspace's vector catalogue; an *ambiguous* concept refuses and names every candidate, because which extraction a dose was read at is a provenance fact. |
| `<variant-name-or-path>` | a promoted agent artifact, by name (`runs/model-variants/<name>.json` is searched) or by workspace-relative path. |
| `<name>=<reference>` | any of the above under an explicit name — split at the first `=`, so a path containing one still parses. |

A reference that splits on `:` into exactly three fields **is** a condition
spec, and is then held to that: a non-numeric layer or alpha refuses by name
rather than falling through to "no agent artifact
`kindness:seventeen:0.28`", which is true and useless. Any other number of
colon-separated fields is an artifact reference, so a path containing one colon
is fine and one containing two needs the `<name>=<ref>` form. A name that would
collide with another agent's refuses — two report blocks a reader cannot tell
apart is worse than a usage error.

`--model` is required as soon as one agent is a `baseline` or a condition spec:
neither carries a model of its own, and a reading whose model was guessed is
not a pin. An artifact carries its own base model, and a `--model` that
disagrees with it **refuses rather than overriding** — the artifact's model is
what the agent *is*. `--alpha-units` defaults to `norm`, the project
convention; the dose is built through the same `variant_injections` path a
study condition uses, so a battery dose and a study dose are the same
arithmetic (norm denomination, substrate refusal, denominator-table gate).

**The protocol is the battery's.** A format-3 battery declares a
`generativeProtocol` block — `temperature`, `maxTokens`, `samplesPerItem` — and
this verb reads it from the file and nowhere else. Nothing in `battery run`
reads a manifest, a concept list, or a case family. Sampled long-form
generations are seeded per record under the house `derivedSHA256` discipline,
keyed on the *battery digest* with an empty condition field: sample *i* of an
item draws the same stream for every agent, so a health difference between two
agents is the intervention and not the dice.

**Sequential agent custody.** Agents are grouped by `(modelID, revision,
dtype)` in declaration order, and before each group's model loads every
container the remainder of the run will not use is released — the same seam,
and the same guarantee, as the judged paths' judge-column release: peak device
memory is the **max** of any one still-needed model, never the **sum**. Order
is never reshuffled to minimise loads; `--dry-run` reports what the order costs
(`modelLoads`, `residentModelsAtPeak`) before it costs it.

**`--dry-run`** stops after every check and prints the plan plus the walltime
estimate, priced against this host's own throughput history — the sampled
family's rate first, then the global, and *no estimate at all* rather than an
invented one when there is no history. The record basis is
`agents × (graded items + health items × samplesPerItem)`, and the fixed
startup cost is multiplied by the number of model loads, because sequential
custody means a two-model run pays two cold loads.

**Refusals** (all before the run directory exists — a refused invocation writes
nothing): `notFound` (66) for a missing battery file; `malformedBattery` (65)
when it will not parse; `batteryLintBlocked` (65) when `battery lint` has
blockers, naming each; `unknownAgent` / `ambiguousAgent` (65) for a reference
that resolves to nothing or to several things; `agentModelConflict` (65);
`interventionPolicyUnsupported` (65) for an agent that uses an intervention
policy, which the battery's scoring cannot run — refused before any model
loads, with a repair that makes the same agent without its policy under its
own name (`science policy-attach-review` / `science policy-attach` with an
empty `policyPaths`) and reads that agent instead, so the report names the
agent without its policy, never the one that carries it;
`agentReference` / `agentNameCollision` / `noAgents` / `modelRequired` (64).

**`battery-report.json`** carries, per agent: `graded` (`accuracy`,
`itemCount`, `correctCount`), `health` (`sampleCount`, `meanWordCount`,
`wordCountSD`, `meanDistinct2`, `distinct2SD`, `completionRate`),
`healthVsReference` (`distinct2Ratio`, `lengthInflated`,
`completionRateDelta` — in the sweep's own coherence vocabulary, so a battery
reading and a sweep reading compare without translation), and `identity` (the
pins). Everything in the report is **reported, never gated**: whether a dose is
acceptable is a study's ruling against a study's stakes, and a battery that
refused on a number would have become the difficulty target charter clause 1
forbids.

### 6.11 `experiment preflight-endpoints` — endpoint-safety preflight

```
steerlab-server experiment preflight-endpoints <name> [--baseline-run DIR] [--out PATH] [--json]
                                               [--band LOW,HIGH] [--min-cell-items N] [--min-items N]
```

Server-only. Asks, **before a screen consumes compute**, whether the declared
instrument can identify the effect it declares. Loads no
model and touches no network; a baseline run directory, when given, is opened
**read-only**.

**Static half** (manifest + its pinned item file only):

- **Factorial aliasing** — the design matrix over the items' declared
  `factors` (plus top-level `arm`/`caseID`, the same metadata `analyze`
  stratifies on). Reports rank against declared contrast columns, every pair
  of factors inducing the SAME partition of the item set (a perfect confound,
  detected without reference to level names), which contrasts are separately
  estimable, and — where one exists — the minimal set of other factors that
  already spans an unestimable one. A factor with one level per item is
  reported as a **saturated** item identifier, not a factor.
- **Effective item count** per endpoint and per stratum cell, over the exact
  families `analyze` will build.
- **Signed-cancellation exposure** — a signed endpoint (`choiceLogOdds`,
  `ordinalPosition`) averaged over strata that can straddle its boundary, with
  the mean-|·| companion recommended.

**Baseline-informed half** (`--baseline-run <run-dir>`): per-item baseline
probability against the usable band (default 0.2–0.8, `--band`) and the
surviving **effective instrument width**; per-condition missingness and
parse-failure rates; `label`-format word-count distributions and the
**format-compliance sensitivity** flag when treated conditions drift from
baseline; and signed cancellation escalated from exposure to a measured
verdict (confirmed / straddles / cleared).

Output: one durable JSON report plus a human summary, with a verdict per
endpoint (`ok` / `warning` / `blocker`) — a design-level blocker is a blocker
for every endpoint measured on that item set. Exit codes follow `data check`:
**0** ready (warnings allowed), **2** on any blocker or an unusable input,
**64** on usage.

The report lands in a new immutable `runs/<stamp>-exp-<name>-endpoint-preflight/`
directory stamped `runType: "endpoint-preflight"`, or at `--out PATH` (which
creates no run directory — for read-only or CI trees). The run-directory
`config.json` schema-4 contract closes the top-level **key** set, not the
`runType` vocabulary, so the new run kind is additive and moves no cross-engine
closed-key test.

**Not wired into `run`/`study submit` yet.** Deliberate: those verbs' start-up
output and refusal behaviour are covered by existing tests on both engines, and
this change set is additive-only. Call it explicitly before a screen.

### 6.12 Seating imported SAE features — mixtures and the preregistration guard

An imported feature is an ORDINARY vector artifact, so it enters a study the
same way every hash-pinned direction does — as a `pinnedArtifact` concept —
and a condition mixing several of them needs **no new mechanism**: a
condition's `slots` list already resolves to one injection cell per slot, and
injection cells compose additively, so several slots at once *are* the linear
mix `h + Σ αᵢ·vᵢ`. The mix is hashed into the study by the manifest bytes like
any other condition; there is no separate "mixture" artifact or verb.

```bash
steerlab-server experiment attach-artifact <study> textualism-sae \
    --artifact runs/<import-run>/sae-feature-62389
steerlab-server experiment attach-artifact <study> compassion-sae \
    --artifact runs/<import-run>/sae-feature-11409
```

Then declare the mixture as a condition in `experiment.json`:

```json
{
  "conditions": [
    {
      "name": "textualism+compassion",
      "alphaInNormUnits": true,
      "slots": [
        {"concept": "textualism-sae",  "layer": 40, "alpha": 1.0},
        {"concept": "compassion-sae",  "layer": 16, "alpha": 0.5}
      ]
    }
  ],
  "saeCandidates": {"path": "prompts/sae/roster.json", "hash": "…"},
  "maxSAEMixtureFeatures": 4
}
```

Each slot resolves independently: its own layer band, its own norm-unit α
folded against its own vector norm at its own layer. Slots may mix an imported
SAE feature with a grand-mean or CAA direction — the slot machinery only sees
pinned artifacts. Two slots at the SAME layer sum there, which is the sparse
multi-feature intervention the proposal describes (r2 §8 P2-10).

**Lifecycle exemptions.** A decoder row is a coordinate in a published
dictionary, not a contrast between two authored classes, so an imported feature
has no stimuli, no source concept, and no held-out `validation.jsonl` — exactly
like an OptVec vector. `attach` therefore carries its
`gemmascope:<release>:<saeID>:<feature>` identity hash verbatim, pins
`validationHash` explicitly null, refuses a `--source-concept`, and `verify`
never looks for `prompts/concepts/<name>/`. What is NOT exempted: both artifact
files stay hash-pinned, the model/revision/substrate identity checks still
refuse, and `gemmaScopeSAE` is a SOURCE method only — attaching it as a
*recipe* method (the authoring API's `attach`, `method: "gemmaScopeSAE"`)
refuses, because nothing re-derives a decoder row from stimuli.

**The freeze guard** (`verify()`, so `--force` cannot skip it — this is
pin-surface integrity, not an evidence gate):

- *Roster membership.* When the manifest pins an SAE candidate roster
  (`saeCandidates`, §6.6), **every** SAE feature a condition seats must be
  nominated in it — one violation per unnominated slot, naming the condition,
  the concept, and the model/layer/feature it holds. The roster is exactly the
  preregistration of which features the study may seat, so seating a feature it
  does not list is the mechanical shape post-outcome feature selection takes.
  Pin **no** roster and nothing new is checked (the guard is additive; every
  existing manifest verifies unchanged). The check covers single-slot
  conditions too — a guard that only looked at mixtures would be avoidable by
  splitting one mixture into several conditions. Editing the roster to add the
  feature after pinning is ordinary byte drift and refuses on the hash.
- *Sparsity.* A condition may seat at most `maxSAEMixtureFeatures` SAE features
  — default **4**, declared in the manifest to raise it. A denser mixture stays
  legal; it just has to be a recorded decision made before behavior is
  measured. The cap counts SAE-backed slots only, so a condition mixing many
  non-SAE directions is untouched.

Matching is on `(modelID, layer, featureId)`. The roster records its dictionary
in the discovery surface's vocabulary (`source: "gemmascope-2-res-65k"`) while
the artifact records Gemma Scope's (`release` + `saeID`); no mapping between
the two is authored anywhere, so inventing one here would make the guard
silently wrong on the first dictionary that broke today's naming convention.
Consequence to know: two same-numbered features at one layer in the 65k and
262k dictionaries are indistinguishable to this check — that disambiguation
stays a human one. A report-ranked import (no `gemmascopeSource` block) carries
no matchable identity at all and is REFUSED outright while a roster is pinned;
import by feature id instead.

Server-only, like the rest of the SAE path — there is no Swift twin for
`saeCandidates`, `maxSAEMixtureFeatures`, or the `gemmaScopeSAE` extraction
method, so a Swift `verify` of such a manifest would neither run these checks
nor recognise the method.

### 6.13 `site qualify` — structural parity on a new node (server-only)

<!-- GENERATED:server-site BEGIN -->
<!-- Generated from the declarative verb table — `steerlab-server docs cli-reference --write`. Edit the table, not this block. -->

```
steerlab-server site qualify [--skip-model-fixtures]
```

| Verb | Purpose |
|---|---|
| `site qualify` | Run the committed fixtures on this node and report structural parity, check by check. |

Every verb above also accepts `--help` (print its arguments and run nothing), `--json` (one envelope on stdout), and `--out <file>`.
<!-- GENERATED:server-site END -->

Run this ON the node being qualified — a login node or a workstation shell;
no GPU is required for the core checks. It answers the question the deploy
script cannot: *is this an instrument, or merely a reachable machine?*

Ten checks run in a fixed order and **none aborts the rest**, so a cold node
always gets a complete report:

| id | what it verifies |
|---|---|
| `buildIdentity` | the version string this deployment stamps on everything it writes |
| `pythonEnvironment` | the interpreter and science-package versions (recorded, never gated) |
| `dependencyLock` | installed torch/transformers against the committed platform lock |
| `stimulusHash` | a committed stimulus fixture hashing to its pinned SHA-256 here |
| `goldenRender` | every committed render fixture's exact prompt string |
| `goldenTokens` | the same fixtures' token ids and leading-BOS count |
| `vectorParity` | the committed synthetic parity comparisons against their goldens |
| `serverProfile` | folded from `profile validate` (roots, locking, scheduler, bind/auth) |
| `controllerScript` | the rendered controller job script's render stamp against the deployed controller-job template's SHA-256 |
| `cudaProbe` | CUDA visibility, and the device name against the declared GPU vocabulary |

Each row of the report carries `what`, `why`, `expected`, `observed`, and
`detail` — written for a reader who has never seen our baseline. The full
document rides in `result.report` under `--json`, prints on stdout otherwise,
and `--json OUT` also writes it to a file.

**Verdict:** any `fail` → `state: failed` (**70**), naming the failing ids;
`warn` with no `fail` → `okWithAdvisories` (**0**), one `siteQualifyWarning`
advisory per warning; otherwise `ready` (**0**). **64** is a malformed
invocation. **Skips never change the verdict** but are always counted in the
summary line (`7 passed, 1 warning, 0 failed, 2 skipped of 10 checks`), so a
report that verified almost nothing cannot read as a pass.

`goldenRender`/`goldenTokens` need each fixture's tokenizer from the **local**
HF cache (`local_files_only`; qualification never reaches the network). A
partial sweep is a **warning**, not a pass — verifying four of thirty-six
fixtures is not a verified node. `--skip-model-fixtures` forces both to skip
(the fast CI path).

`vectorParity` uses **same-engine synthetic** fixtures: it qualifies the parity
*arithmetic* on this node, not cross-substrate agreement. Activations do not
transfer between MLX/Metal and PyTorch/CUDA, so vectors must still be
re-extracted and re-validated on whichever substrate a study runs on. Real
MLX-vs-CUDA fixture pairs remain an open item. The check says so in its own
`detail`.

---

### 6.13 `ledger impact` — what the 2026-09-05 science fixes mean for existing artifacts (server-only)

```
steerlab-server [--root DIR] ledger impact [--code-checkout <git checkout>] [--json] [--out <file>]
```

Server-only, offline, no model. Scans a workspace for every artifact one of
the four 2026-09-05 scientific fixes could have reached (SCI-01 J-lens
full-vocabulary gain, SCI-02 Python LoRA accumulation, SCI-03 MLX
completed-answer render, SCI-04 flat and single-dose ladders) and writes an
evidence-backed ledger under `diagnostics/impact-ledger-<stamp>/`: one entry
per artifact with its producing revision, the pins it carries, the finding,
an exposure of `exposed` / `unaffected` / `unknown`, the concrete facts read,
and a required action. Promotions whose analysis retained `effect-sizes.csv`
and the run's manifest snapshot are re-scored under the current
dose-monotonicity rule into `reassessed/<run>/promoted-movers.reassessed.json`,
beside a verbatim copy of the original. Nothing under `runs/` is touched.

`--code-checkout` names a git checkout so a stamped build commit can be tested
for ancestry against each fix; without it every revision-dependent finding
answers `unknown` and the ledger says how to resolve it. Missing metadata is
never read as non-exposure. Exit `0` when the ledger is written (exposed
artifacts are the product), `64` on a bad flag, `66` when `--root` is not a
workspace. The rules, finding by finding, and the researcher's remaining job
(dispositions, replacement links) are in
[IMPACT-LEDGER.md](IMPACT-LEDGER.md).

## 7. Known gaps and traps

Historical observations and their current dispositions; resolved items state
what callers must do now.

### 7.1 Low-level submission requires an explicit operation (closed)

`steerlab-server study submit`, Swift `remote submit-bundle`, and the HTTP
study submit/submit-bundle routes refuse an omitted operation. Supply `--verb`
(or HTTP `verb`) explicitly, including for a dry run. This avoids silently
turning a requested validation or sweep into a measured run. The cross-platform
client's intentionally composite `steerlab run` retains its documented default;
it is already an explicit request for the run journey.

### 7.2 Sharding is half-exposed *(partly closed 2026-08-07, further 2026-08-28)*

The original observation: `--shard k/K` was a CLI flag whose merge step had no
CLI counterpart, and the automatic fan-out that *does* merge (`parallelJobs`)
was reachable only from `POST /api/studies/submit-bundle`.

**Closed:** `study submit --parallel N` (§5.1) routes through the same
`_submit_sharded_bundle` parent/shard-record machinery, so a terminal fan-out
merges exactly like an app-submitted batch.

**Also closed (2026-08-28):** the Swift twin. `steerlab-cli remote
submit-bundle --parallel <n>` (§3.8) now parses the flag and threads it into
the `ClusterClient.submitBundle(… parallelJobs:)` the app's Experiments panel
already used, under the same `ShardedSubmission.encodedParallelJobs` rule —
and echoes `parallelJobsRequested` / `parallelJobsEncoded` /
`parallelJobsSuppressedBecause`, plus a stderr warning, so a request the rule
suppressed never looks honored.

**Still open:**

- There is still no `bundle merge-shards <dirs…>` wrapping
  `sharding.merge_shard_runs`, so hand-run `bundle execute --shard k/K`
  partials remain unmergeable. Anyone reaching for `--shard` by hand should
  use `--parallel` instead.
- The merge still requires a **running** `steerlab-server serve` (§5.3). A
  headless `steerlab-server jobs poll` — one `poll_slurm()` tick against the
  store — would make `--parallel` usable on a login node with no daemon, and
  is a few lines. *Recommendation, not implemented.*
- There is still no headless **merge trigger** on either command line: the
  merge is the running server's reconciler, so a fan-out submitted and then
  left with no `serve` process never merges (the bullet above).
- `_sweep_orphans` fails any sharded parent it finds in `pending`, so
  constructing a second `JobManager` (any other CLI verb) while a fan-out is
  mid-submission kills it. A short grace window on parent age would fix it.

### 7.3 Usage strings under-report the accepted flags

- `study submit`'s usage line **used to** omit the nine flags it parses
  (`--target`, `--dtype`, `--device`, `--prompts`, `--source`,
  `--no-evidence`, `--mem`, `--partition`, `--job-name`). Fixed 2026-08-07:
  the usage line now names all of them, plus `--parallel`, plus a one-line
  statement of how GPU type is chosen.
- `bundle execute` parses `--dtype`, `--device`, `--prompts`, `--source`,
  `--no-evidence`, `--record`, `--resume-from`; the usage line shows only
  `--verb`, `--target`, `--shard`. **Still open** — `bundle` is not an
  agent-path family and is still hand-parsed.
- `experiment`'s verb lists omitted `pipeline`, `judge-worker`, and (in the
  second of the two) `preflight-endpoints`. **Closed 2026-08-18:** both
  refusal sites print one derived list (`cli.EXPERIMENT_VERBS`), asserted
  against the dispatch by
  `test_cli_reference.py::test_the_printed_experiment_verb_list_is_complete`.
- Swift `remote`'s usage line omitted `--gres`/`--walltime` on `submit-bundle`
  and every flag of `chat` beyond `--variant`/`--prompt`. **Closed
  2026-08-18:** every agent-path verb's flags come from the declarative table,
  through `--help` and through §3.8's generated region.
- `jlens probe` and `jlens g0`'s usage strings and this document disagreed in
  both directions (audit §1.3 D6/D7). **Reconciled by hand 2026-08-18** against
  the parser; `jlens` has no declarative table, so this one stays a
  hand-maintained claim.
- Swift's **top-level** usage omitted the `panel` and `vectors compare`
  families entirely — an unlisted verb is indistinguishable from an absent one,
  and this catalogue itself had missed it (audit §1.3 D8). **Closed
  2026-08-18:** one page, printed by `steerlab-cli --help` (exit 0) and by the
  usage error (exit 64), naming every family the binary dispatches.

### 7.4 Client and server defaults do not meet — CLOSED 2026-08-18

`steerlab-cli remote` used to default to `http://127.0.0.1:8000` while
`steerlab-server serve` and Swift `serve` both default to 8080, so every
`remote` invocation against a default-port server had to pass `--url`. The
client default is now **8080** and the recommendation above was taken:
`remote` with no `--url` reaches a default-port server.

### 7.5 Silent fallbacks

- Swift `serve --port notanumber` falls back to 8080 instead of erroring.
- Invalid `_choice` env values (`STEERLAB_EXECUTOR`, `STEERLAB_SERVER_PROFILE`,
  `STEERLAB_AUTH_MODE`, `STEERLAB_LAUNCH_TOPOLOGY`, `STEERLAB_SERVER_ROLE`)
  fall back to the default with no diagnostic. `profile show` is the only
  readout. Three variables buck this and fail loudly on malformed input:
  `STEERLAB_SLURM_GPU_VRAM`, `STEERLAB_AUTO_RESUBMIT_LIMIT`,
  `STEERLAB_MAX_LOADED_MODELS`.
- Both CLIs' flag helpers read "the next argument" with no validation, so
  `--threshold --json out.json` consumes `--json` as the threshold value. Flags
  that take values are positional-fragile in both engines.
- `steerlab-server experiment list` prints workspace `.trash-*` directories as
  `unreadable` experiments — cosmetic noise, not an error.

### 7.6 Verb coverage is uneven across engines

`rescore-style` exists on both CLIs but is not a submittable study verb, so a
cluster-side reasoning-style rescore must run as `experiment rescore-style` on
the node rather than through `study submit`. `pipeline` exists only on the
Python engine. Authoring verbs exist only on Swift (plus the HTTP authoring
API) — including, since 2026-08-10, the artifact-pin AUTHORING half of
`attach-artifact` (§4.3): Swift mirrors the manifest keys (`options.method:
"pinnedArtifact"` + `vectorArtifact`), the attach refusals, the verify hash
re-checks, and the optvec validate-gate exemption + eval-run advisory
(`ExperimentStore.attachArtifact`; the app's Data → OptVec tool is the UI).
Swift now exposes `steerlab-cli experiment attach-artifact` (§3.3), requiring
`--artifact` plus the reviewed `--artifact-sha256`, `--sidecar-sha256` and
`--manifest-sha256`; the engine's `steerlab-server` form (§4.3) requires only
`--artifact`. The `extract`/`validate`/`sweep`/`run` of an artifact-pinned study remain
server-only — Swift's extract refuses pinnedArtifact concepts loudly. The
pinned bytes are substrate-stamped anyway, so that is where such a study
belongs; the Mac authors and freezes it.

### 7.7 `--help` — closed 2026-08-18 (WP0 step 11)

**Was:** neither CLI had `--help`; both printed usage only on error, only for
the level that failed, and this document was the substitute — the wrong way
round for an agent driving a shipped binary with no checkout to read.

**Now:** `--help` is a declared flag on every agent-path verb of both engines,
rendered from the same declarative tables the generated regions of this document
come from. It runs nothing and exits **0**:

```
steerlab-cli   [<family> [<verb>]] --help
steerlab-server <family> [<verb>]  --help
steerlab-cli   cluster [<verb>]    --help
```

A verb page prints the synopsis, the purpose line, every declared flag with its
value shape and one-line meaning, and the exit-code vocabulary; a family page
lists that family's verbs. Under `--json` the page travels as the envelope's
`result` (`flags[]`, `positional`, `synopsis`), so a machine caller never parses
the columns a human reads.

`--help` is the **only** flag this change declared. Every other undeclared flag
is still `EX_USAGE` (64) on both engines, before the verb does any work.

Residual, closed 2026-09-09: the server's hand-parsed families (`serve`,
`docs`, `profile`, `bundle`, `housekeeping`, `panel`, `jlens`, `optvec`, `sae`,
`gemmascope`, plus `finetune` and `ledger`, which already had `--help`) now
answer `--help` and `-h` on stdout at exit 0 before the verb reads a positional
or does any work; the same page on stderr at 64 is still the usage error. The
case that forced this was `serve --help`: unrecognised, it ran the server's
startup (auth posture, token file, bookkeeping directory, bind) and printed no
help at all (§4.2). These pages are hand-maintained text rather than rendered
from a table, so they are outside the generated regions and have no `--json`
form; a `--help` after the `--` separator of `bundle create|submit` belongs to
the wrapped command. Swift's `panel` family left the hand-parsed list on
2026-08-19 with `panel compile` (open-issues §18).

### 7.8 Cluster lifecycle: what is proven and what is not

Every verb in §3.9 is exercised against fakes — scripted `ssh`/`rsync`/`squeue`
transcripts, an in-memory Keychain, a fake forward and endpoint. **None of it
has met a live Slurm cluster yet.** The live shakedown (cold start through
multi-factor authentication, CLI exit with a queued job, recovery, Mac sleep,
app adoption) has not run. Treat the machine protocol as
stable and the *live* behaviour as unproven until that shakedown passes.

---

## 8. Adjacent entry points (`scripts/`)

Not CLI verbs, but the shell entry points a researcher meets alongside them.

| Script | Usage | What it is |
|---|---|---|
| `scripts/run-app.sh` | `./scripts/run-app.sh` | Builds and launches the SwiftUI app via `xcodebuild`, then re-signs the executable so the Metal shader bundle is visible. The Xcode is `DEVELOPER_DIR` when that is set, otherwise the one `xcode-select` selects, then `/Applications/Xcode.app`, never a beta by preference; one older than 27 is refused with what to install or select (`scripts/resolve-xcode.sh`, the rule `build-app.sh` and `install-cli.sh` share). |
| `scripts/start-local-server.sh` | `start-local-server.sh [--root <workspace-dir>] [--port N]` | The one-click local Python server path the app's connection menu runs, equally usable from a terminal. Cleans a stale pidfile, **refuses with exit 3 if something already listens on the port**, creates `Server/.venv.nosync` and `pip install -e "Server[lora,gemmascope]"` when anything is missing (the first install pulls torch/transformers and can take many minutes; progress streams so a silent wait never looks like a hang), then writes `<root>/.steerlab-local-server.pid` so a relaunched app can adopt the running server. Serves with `--dev-open-loopback` (§4.2) — the single-user Mac posture, chosen explicitly on the argv; drop that flag from the script to get the shipped token default here too. |
| `scripts/run-viewer.py` | `python3 scripts/run-viewer.py [--root <workspace>] [--port 8765]` | Read-only loopback-only run browser: validate accuracies with binomial p-values and the cross-concept cosine heatmap, the sweep's layer × alpha grid with constraint failures marked and an explicit statement of whether a matched-norm random control was declared, and a paired generation browser. Writes nothing. |
| `scripts/make-server-payload.sh` | see the script header | Builds the immutable cluster deployment payload (the filtered `Server/` tree plus parity fixtures) with a `deployment-manifest.json` of SHA-256s. Its rsync filter list must stay in sync with `ClusterProvisioner.pushFilterArguments`. |
| `scripts/regenerate-cross-engine-fixtures.py` | see the script header | Regenerates the committed cross-engine parity fixtures. |

The Results Explorer is the canonical results surface (`results-explorer/`,
built into `web/results-explorer/`); `run-viewer.py` is the lightweight
read-only fallback, not a replacement for it.
