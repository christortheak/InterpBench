# Freezing a study

<!-- client: mac -->

## `freeze` — one-way

```bash
steerlab-cli experiment freeze <name> [--force] [--run-substrate local|server]
```

<!-- client: python -->

## `freeze` — one-way

```bash
steerlab experiment verify <name>
steerlab experiment freeze <name> [--force]
```

<!-- client: all -->

Freeze verifies every pin, stamps the manifest's content hash and the
workspace git commit, snapshots every pinned input into
`experiments/<name>/pinned/` — concept stimulus directories, task prompts,
judge rubric, capability battery, reasoning-style taxonomy, human tables, and
the neutral corpus that denominates norm-unit α — writes the generated
settings summary beside the manifest (`experiments/<name>/preregistration.md`
when that path is free or holds a file that is *provably* a previous freeze's
own untouched output; a researcher-authored preregistration there is preserved
untouched, frozen — its SHA-256 is stamped into the manifest, it is
snapshotted into `pinned/`, `verify` re-hashes it from then on, and it travels
in run bundles — and the generated summary lands as
`preregistration-frozen-settings.md` instead), and makes the manifest
read-only. There is no unfreeze. **Iterate by `experiment duplicate <name>
<new-name>`, never by editing.**

A file at `preregistration.md` counts as the freeze's own only when the
manifest's stamped hash of what it last generated matches the bytes exactly,
or — for files predating those stamps — when the first line is the generated
header and the marker line `*Generated at freeze; do not edit.` is the last
non-empty line. Quoting that marker anywhere else in your own document is
safe: when in doubt the file is preserved, never overwritten.

The snapshot is taken at freeze time only: it is the no-git reproducibility
floor, not a live mirror. A study frozen before a pin joined the snapshot
keeps whatever its own freeze wrote.

<!-- client: mac -->

`--run-substrate server` matches the evidence gates against evidence produced
on the *server* engine — the substrate the measured runs will execute on —
instead of this one.

<!-- client: all -->

Two classes of check, and the difference matters:

- **`verify()` pin integrity** — always runs, **never skippable**, owns no gate
  id. Drift in any pinned file's bytes is a violation here. `--force` does not
  reach it.
- **The eight gates below** — force-skippable, each with a stable id.

### The eight freeze gates

<!-- client: mac -->

| Gate id | What it demands | Repair |
|---|---|---|
| `revision` | a pinned, immutable model commit — not absent, not symbolic | `steerlab-cli experiment pin-revision <name> <commit>`. For a study that names no revision, loading the model once so it is cached also pins it; a branch or tag the study names is replaced only by `pin-revision` or the app's Model Revision row. A local judge on a branch or tag: `pin-rubric <name> <rubric-file> --judge-pin <judge>=<commit>` |
| `measurementPins` | pins that determine *what is measured* are present and valid (e.g. a loadable study dtype) | repoint the invalid pin at a loadable value |
| `validateEvidence` | a `validate` run matching the exact pins on the run substrate, **and** that evidence is not vacuous (`workspace guide lifecycle`). Not asked of a study of the baseline alone | author the named `validation.jsonl` files, **re-attach** their concepts, then `experiment validate <name>` (the refusal's own `repairAction` names this full sequence). When the matching run came from the other engine, the repair leads with `experiment freeze <name> --run-substrate server` (or `local`) instead |
| `variantValidity` | attached variants carry hashed adapter weights and a pinnable dataset manifest | re-save the variant with hashed weights and re-attach it |
| `batteryEvidence` | baseline and each agent condition the battery can run have scope-matched capability-battery evidence. Asked only of a study with agents, so a study of the baseline alone owes none. A condition whose agent uses an intervention policy is recorded as not applicable, because the battery cannot run a policy; the frozen study records it in `capabilityBatteryNotApplied` and is not forced. When that agent also carries vectors or adapters, the evidence must include the reading of that steering alone, labelled `<agent> without its policy` | re-run `experiment validate <name>` (each condition the battery can run is scored, and a policy agent's vectors and adapters are scored without the policy) |
| `judgeValidity` | a rubric **file** and at least one judge the pipeline can actually run (a panel of two or more must be distinct) | `experiment pin-rubric <name> prompts/rubrics/default-paired-v1.md --judges a:local[,b:claude]` |
| `gitClean` | every pinned input is committed in the workspace git repo | commit the pinned inputs (freeze auto-commits in most workspaces; this gate speaks when it could not) |
| `selectionEvidence` | no condition the study runs is a sweep's recommendation whose grid was scored, in whole or in part, before the answer rules (the server engine no longer writes one into a draft; an older one, or a client, may have) | the refusal names three ways: declare the cell as your own condition under the same name (`experiment declare-condition <name> <concept>-recommended --slots <concept>:<layer>:<alpha> --alpha-units norm`), promote the cell to an agent by hand with your reason (`experiment promote <name> <concept> --cell <layer>:<alpha> --reason "…"`), or sweep again on the engine. Where the sweep's run is not in `runs/`, a block that says nothing of its scoring is not refused, and freeze says it could not be checked |

<!-- client: python -->

| Gate id | What it demands | Repair |
|---|---|---|
| `revision` | a pinned, immutable model commit — not absent, not symbolic | `steerlab experiment pin-revision <name> <commit>`. For a study that names no revision, validating on a runner also pins the commit it resolved; a branch or tag the study names is replaced only by `pin-revision`. A local judge on a branch or tag: `pin-rubric <name> <rubric-file> --judge-pin <judge>=<commit>` |
| `measurementPins` | pins that determine *what is measured* are present and valid (e.g. a loadable study dtype) | repoint the invalid pin at a loadable value |
| `validateEvidence` | a validation run matching the exact pins on the run substrate, **and** that evidence is not vacuous (`workspace guide lifecycle`). Not asked of a study of the baseline alone | author the named `validation.jsonl` files, **re-attach** their concepts, then `steerlab run <name> --runner <url> --verb validate` (a draft is accepted for this step) |
| `variantValidity` | attached variants carry hashed adapter weights and a pinnable dataset manifest | re-save the variant with hashed weights and re-attach it |
| `batteryEvidence` | baseline and each agent condition the battery can run have scope-matched capability-battery evidence. Asked only of a study with agents, so a study of the baseline alone owes none. A condition whose agent uses an intervention policy is recorded as not applicable, because the battery cannot run a policy; the frozen study records it in `capabilityBatteryNotApplied` and is not forced. When that agent also carries vectors or adapters, the evidence must include the reading of that steering alone, labelled `<agent> without its policy` | `steerlab run <name> --runner <url> --verb validate` again (each condition the battery can run is scored, and a policy agent's vectors and adapters are scored without the policy) |
| `judgeValidity` | a rubric **file** and at least one judge the pipeline can actually run (a panel of two or more must be distinct) | declare the rubric file and judges (`workspace guide evaluation`) |
| `gitClean` | every pinned input is committed in the workspace git repo | commit the pinned inputs |
| `selectionEvidence` | no condition the study runs is a sweep's recommendation whose grid was scored, in whole or in part, before the answer rules (the engine no longer writes one into a draft; an older one may have) | the refusal names three ways: declare the cell as your own condition under the same name (`steerlab experiment declare-condition <name> <concept>-recommended --slots <concept>:<layer>:<alpha> --alpha-units norm`), promote the cell to an agent by hand with your reason, on the engine that holds the sweep's run, or sweep again there. Where the sweep's run is not in `runs/`, a block that says nothing of its scoring is not refused, and freeze says it could not be checked |

Every refusal this client shows names this client's commands, and the
freeze repairs above are the ones its `error.repairAction` carries. The route
from a draft to a frozen study without `--force` is: validate on a runner,
read `result.validateEvidence`, then freeze.

<!-- client: all -->

In `--json` mode a refusal gives you `error.gate` (the gate whose message is in
`error.reason`), `error.gates[]` (**every** gate that failed, not just the
first), and `error.repairAction`. Fix the gate; do not retry the same command.

**`validateEvidence` is keyed by PINS, not by the experiment's name — so a
duplicate inherits its donor's evidence.** The gate matches on a validation
scope hash built from the model id and pinned revision, the attached concepts
with their pins, the neutral-corpus hash, the grand-mean corpus, the
capability-battery hash (when variant conditions exist), and any declared
validation depths. Conditions, sampling settings and the name are deliberately
outside it. Practically: **do not re-run `validate` on a duplicate that
changed only measurement-side declarations** — a new rubric, a different judge
panel, new exclusion rules — because the donor's evidence already satisfies
the gate and re-validating spends GPU time for nothing. Change something the
scope covers (re-attach a concept, re-pin the revision, point at a different
battery) and the inheritance correctly stops; then validate.

**`--force` skips the eight gates and stamps the manifest** `freezeForced: true`
plus `forcedGatesSkipped: [<gate ids>]`, and emits one `freezeGateSkipped`
advisory per gate. The stamps are permanent and checkable, and every results
page and export of the study names the skipped gates; the generated settings
summary of a forced freeze says so too. **Do not `--force` to get past a
gate.** If a human explicitly asks for it, do it and report exactly which gates
were skipped.

**A study with nothing to run.** A draft that has concepts but no condition and
no agent can be frozen, as a preregistration may be, but its run is refused.
The freeze says so, and why. A frozen study takes no new condition, so if a run
comes next, add one first.

**A study whose agent uses an intervention policy.** The capability battery
cannot run a policy, so there is no capability control for that agent as it
runs, and the study's results pages say so for that condition. Such a study
can still compare outcomes and decision records across its arms, and its own
descriptive measures (distinct-2, word counts, and finish reasons) show
general degradation where it appears in the responses. When the agent also
carries fixed steering (vectors or adapters), the battery reads that steering
alone, labelled `<agent> without its policy`, and the freeze gate requires
that reading; it covers the fixed steering only. Only validate from SteerLab
0.9.16 or later takes that reading, so a runner on an older engine must be
updated before it validates again. Nothing in the study rules out
general degradation caused by the policy's own actions. `CONDUCTING-A-STUDY.md`
§5.2 in the repository says more.

## What stays immutable after freeze

- **`runs/` is append-only.** Never edit, overwrite, or delete a run directory.
  A run carries enough to rebuild its tables without rerunning the model, and
  that is only true if nobody touches it. `runs/` is gitignored.
- **Three subtrees under `runs/` are deliberately mutable libraries**:
  `runs/model-variants/`, `runs/neutral-pcs/`, `runs/jlens-lenses/`. A promoted
  agent's artifact is editable in place there; frozen studies are protected by
  the manifest snapshot and the artifact hash, not by the directory.

<!-- client: mac -->

- **Frozen manifests are read-only** — the verbs that WRITE the manifest
  (`attach`, `detach`, `pin-prompts`, `pin-rubric`, `declare-condition`,
  `set-style-taxonomy`, `confirm`) refuse on a frozen or complete one;
  `duplicate`, then edit the copy. The verbs that only read it stay legal,
  including two that surprise people: **`sweep`**, which records its
  recommendations in its own run directory rather than in the manifest, and
  **`promote`**, which mints its agent into the mutable `runs/model-variants/`
  library. Both are confirmation-stage gestures a frozen study must still be
  able to make, and neither can change what the study means.

<!-- client: python -->

- **Frozen manifests are read-only** — the verbs that WRITE the manifest
  (`attach`, `detach`, `declare-condition`, `remove-condition`,
  `set-protocol`, and the other `set-*` and `pin-*` verbs) refuse on a frozen
  or complete one; `duplicate`, then edit the copy. Submitting a frozen study
  for a sweep stays legal: the sweep records its recommendations in its own
  run directory rather than in the manifest.

<!-- client: all -->

- **`experiments/<name>/pinned/`** is the freeze-time snapshot of every pinned
  input — the reproducibility floor when git is unavailable. Do not edit it.
- Do not hand-edit `experiment.json`. Its bytes *are* the content hash; an edit
  that bypasses the verbs surfaces as a verify violation, which is the good
  outcome, or as a silently different study, which is not.
