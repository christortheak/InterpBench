# Importing a natural language autoencoder (draft design, revision 2)

Status: design draft, 2026-12-18. **Landings 1 and 2 are built** (the engine
core and direct-mode `nla-describe`, tested on a tiny random model and run
once on a public checkpoint; and the record-only import on both command
lines and in the app); the rest is not.
"Landing 1 as built" and "Landing 2 as built" below say what they settled and
where they depart from this draft. [NLA-INSTRUMENTS.md](NLA-INSTRUMENTS.md) is the guide to what exists.
Base: `7934bf50` (0.9.26). Revision 2 follows three checks made the same day:
an independent review against the code, a comparison with a second public
checkpoint, and a fetch through the engine's installer. "What the checks
changed" lists the differences from the first draft.

A natural language autoencoder (NLA) is a pair of trained readers on a base
model. The **verbalizer** turns one residual activation into a short
description. The **reconstructor** turns that description back into an
activation, which gives a reconstruction score. This plan covers bringing in
an NLA that someone else trained and using it to describe a steering
direction. Training an NLA is a separate feature and is out of scope.

## What a pilot on a public checkpoint showed

Two one-GPU pilots ran a public 27B checkpoint (adapters for a verbalizer and
a reconstructor at one layer, about 4.5 GB) outside SteerLab. The design
follows what they supported.

- **Supported: describing a direction.** Read alone, a mean-difference
  direction gave the same sensible theme in five of five samples, its negation
  gave the opposite theme, an obvious control concept read as itself, and a
  random direction read as noise.
- **Partly supported: confirming strong steering.** With the text held
  identical, the planted theme was reported at 35% of positions at the largest
  study strength, against 9% unsteered and 6% for a random direction. At the
  two smaller strengths it was not detectable.
- **Not supported: finding considerations the visible reasoning omits.** On
  unsteered reasoning the descriptions tracked a text-only reader, more weakly.
- **Known failures.** Names, quotations, and case details are often invented.
  The position just before an answer reads as an unrelated puzzle.

So the first use is "describe this direction", with controls, and every result
states that specifics are unreliable.

## What the checks changed

1. **Import is two steps on two machines.** The existing `science
   artifact-plan` and `artifact-import` verbs run on the authoring machine and
   hash local files. They cannot run on the executing engine, and a runner
   refuses their HTTP routes. So the record is imported locally, and a
   separate engine-side step places the bytes.
2. **Running the instrument is new engine code.** Nothing in the engine loads
   two stacked adapters, adds a vector at one token position in an early
   block, or runs a truncated model with a linear head. This is the riskiest
   work and is built first.
3. **Propagated mode is redefined.** The run-time injector adds only at the
   last position of each pass. Run unchanged over a neutral prompt, it would
   change one position. The mode is now defined as a replay.
4. **A second public checkpoint has another form.** It is two full fine-tuned
   models (about 146 GB), injects by replacing a token's embedding, and stores
   its prompt as a template. The description names the form and convention,
   and forms that are not implemented are refused by name.
5. **The fetch works, with a stricter contract than its precedent.** The
   engine's scoped installer fetched the piloted checkpoint's files (4.5 GB in
   41 seconds) and every file matched earlier verified copies. A folder
   pattern also pulled a README and training logs, so files are named exactly.

## Two steps

### Step 1: import the record (authoring machine, existing verbs)

`science artifact-plan` and `science artifact-import` accept `kind: "nla"`.
They read the description and the small configuration files beside it, and
publish `runs/nla-instruments/<id>/` with the effective description, the file
declarations, and an import receipt. No large file is read or moved.

- The plan hash covers the description, the local small files, and each remote
  file's declared repository, revision, path, size, and SHA-256.
- The instrument is named from those reviewed facts: `nla-` followed by 32
  hexadecimal characters. The same reviewed import gives the same name on any
  machine. A repeated import finds the existing instrument.
- The plan checks the adapter configuration against a whitelist (below) and
  that declared layer indices are inside the model. It cannot check tensor
  shapes, because it holds no tensors.
- The record starts unqualified.

### Step 2: place the bytes (executing engine, new verbs)

New verbs modeled on `model plan`, `install`, `status`, and `cancel`, with
runner-role routes: `nla plan`, `nla place`, `nla status`, and `nla cancel`
(names to be settled). They are keyed by the instrument ID and each file's
SHA-256, so the step verifies itself and does not depend on the local plan
hash.

- **Fetch.** The engine downloads the named files from the declared
  repository in the installer's online child, then copies each into the
  library, hashes it, and publishes it only if the hash is the declared one.
  The contract is stricter than the published-lens acquisition it resembles:
  a 40-character revision is required, a reviewed plan hash is required, file
  names are exact (a name with a pattern character is refused), and the copy
  in the model cache is removed after publication. Where a site's egress is
  undeclared, the fetch is attempted and a network failure names the adopt
  repair. Where it is declared absent, the fetch is refused before it starts.
- **Adopt.** The researcher copies the files beneath the engine's run root
  with the site's transfer tool, and each is adopted by path: copied, hashed,
  and published create-only, as `lens_library.adopt` does for a lens.
- **After the bytes land,** the engine reads tensor headers and checks every
  adapter's module names and shapes against the base model's cached
  configuration, and that values are finite. A file that fails is not
  published.
- A cancelled fetch removes its partial files. `nla status` says what a site
  holds.

## The description

`schemaVersion: 1`, `kind: "nla"`, `modelID`, `modelRevision` (null if
unknown), `hiddenSize`, `layerCount`, and optional advisory `source` as for
lenses. Then:

- `nla.weights`: `adapters` or `fullModel`. Only `adapters` is implemented at
  first. `fullModel` is refused by name, with the reason: its components are
  whole models that belong in the model cache through `model install`, and
  that route is not built.
- `nla.convention`: a named injection convention. Implemented first:
  `additive-norm-matched-v1` (the activation is added at one token position at
  the output of a named block, scaled to the norm of the hidden state there;
  only its direction is used). Known and refused as not implemented:
  `embedding-replace-fixed-scale-v1`. An unknown name is refused with the list.
- **Layer sites are named.** `nla.readSite` and `nla.injectionSite` each give
  a 0-based block index and the site `resid_post` (that block's output), as
  `sae.site` does. An off-by-one here still produces text, so the description
  must say it and tests must pin it.
- `nla.verbalizer`: an ordered list of adapters (the piloted checkpoint stacks
  two), the injection token ID, and the prompt, either as rendered token IDs
  or as a template to render with the base model's own chat template.
- `nla.reconstructor` (optional): its adapter, head, prompt template, block
  count, and normalization. Without it no reconstruction score is reported,
  and the report says so.
- `nla.files[]`: the operative list. Each entry gives a role, the repository,
  a 40-character revision, the exact path, the size, and the SHA-256.
  Components may come from different repositories.
- Optional `nla.trainingCorpus` and `nla.reportedScores`, recorded as the
  source's declarations.

### What the loader refuses

A checkpoint's own loader code is never fetched or run. Beyond that:

- An adapter is built from whitelisted fields only: type LoRA, rank, scaling
  (including the rank-stabilized rule, which the piloted checkpoint uses), an
  explicit list of target modules, and an optional list of layers.
- Refused: saved extra modules, layer replication, automatic class mapping,
  weight-decomposed and other variants, target patterns, and a base model
  name that differs from the declared model.
- Every tensor file is safetensors. A file ending in `.py`, `.bin`, `.pt`, or
  `.pkl` is refused in the description.
- Tokenizer files and chat templates are never taken from a checkpoint.
- A checkpoint directory is never handed to a library loader. Adapters are
  built from the whitelisted configuration and a safetensors state dictionary.

## Where the files live

The files live where the instrument runs. The authoring workspace holds the
record, not the bytes.

- **On a cluster site,** the bytes go in the storage the profile declares for
  lenses (`constraints.storageRoots.lensLibrary`), in a subfolder of it. Each
  large file is one entry under its own SHA-256, as a lens's converted file
  is. No new storage role is declared. A site with no declared library has
  none; nothing is guessed.
- **A runner on its own machine** keeps a library beside its records.
- **A workbench engine** has a library only when one is declared. Without one
  the operation is refused, and the repair is to declare a library folder.
- The subfolder is safe beside existing entries: the library's clean-up lists
  only its `.incoming` folder, and an entry is found by a 64-character hash
  name.
- **Recorded limitation.** No workspace holds the bytes, and no verb deletes a
  library entry. If a site loses the files and the source repository is gone,
  the instrument is gone. This departs from "the workspace is the source", by
  the researcher's decision, to keep large files off the authoring machine.
  The existing upload in parts could later serve a researcher who keeps
  copies.

Changes to the library code: the root, the stored file name, the entry key,
the wording and refusal codes, new routes with census rows, and a capability
key so a client can tell an engine that understands instruments from one that
does not. The lens record registration and keeping a finished fit are not
used.

## The engine core (built first)

One owner module under `experiment/`, and one new intervention module under
`steering/`. The pinned intervention files (`injector.py`, `plan.py`,
`ablator.py`, `trainable_injector.py`, and `sae_latent.py`) are not edited.

- **Adapter loading** as "What the loader refuses" states. An agent's own
  adapter is unloaded before the instrument's adapters load.
- **The injection** is a new `LayerIntervention` with a scope descriptor and a
  row in [INTERVENTION-SCOPE.md](INTERVENTION-SCOPE.md). The owner computes
  the token position from the prompt and requires exactly one occurrence of
  the injection token. It fires in prefill only, and must be correct under
  chunked prefill.
- **The reconstructor** is a truncated forward pass with a different adapter
  and a linear head. It is the second piece of the core, after description
  works.
- **Refuse before the queue.** The prompt's tokens are checked against the
  base model's cached tokenizer in the operation's preflight, with a recheck
  at load.
- **One sequence at a time.** The engine generates one unpadded sequence per
  call, so the first version does too. The pilot's speed (about one
  description per 1.3 seconds) was at batch 32 and does not apply. The first
  live run measured about 32 seconds per description at batch one (see
  "Landing 1 as built").
- **Memory.** An estimate function for the base model plus adapters feeds the
  existing memory check. The pilot measured about 57 GB loaded for a 27B model
  in bfloat16.
- **Revision.** A GPU request needs a 40-character base model revision. When
  the description's `modelRevision` is null, the run proceeds and records
  "trained-on revision unknown". A declared revision that differs is refused.

## Describing a direction (`nla-describe`)

A managed GPU operation, with an operation spec, an owner binding, and a new
`instrument` input role. The record files are the carried inputs, and the
large files are always referred to, never carried. Staging checks that every
file is held, the queued job hashes each once, and the job reads only what its
plan named.

- **Inputs:** the instrument, and one or more vectors or agents.
- **Direct mode:** the direction is read at the instrument's read site. A
  vector file qualifies when its norm at that layer is not zero (an imported
  SAE row is zero at every other layer). An agent contributes its direction
  only, and the report says strength does not enter.
- **Substrate:** a vector extracted on another substrate is refused, as it is
  for a study run. A direction extracted under MLX cannot be described on the
  Python engine.
- **Controls, on by default:** the negated direction, and three random
  directions drawn with the stamped `gaussian-isotropic-v1` rule.
- **Samples:** five descriptions per direction (one greedy, and four sampled
  at temperature 0.7), each with a seed derived by the existing seed rule and
  recorded. A single description is not shown alone. All counts are request
  fields.
- **Reconstruction:** when present, each description's cosine to the
  direction that was described, labelled a consistency score and not a
  measure of truth.
- **Output:** structured rows (direction, control, sample, seed, raw text,
  and parsed description), unparsed outputs counted and kept, the effective
  configuration, and fixed limitation text. No theme scoring.
- **Identity:** the report binds the instrument ID, the base model revision,
  each vector's hash, and the mode. It is exploratory evidence, enters no
  frozen manifest, and adds no freeze gate.
- An interrupted run publishes nothing and is run again.

## Propagated mode (in scope, built last)

This lets an agent at one layer be read by an instrument trained at another.
It answers "what does this agent do to the layer the instrument reads?"

- **Why a replay.** In a study run the agent's vector is added at the last
  prompt position and then at each generated token. Replaying a fixed text
  with the vector added at every position from a start point onward gives the
  same residuals, for a plain additive agent. The pilot measured its
  propagated direction this way. Running the injector unchanged over a prompt
  would instead change one position.
- **Computation:** for each text in a declared corpus, run the base model
  with and without the replayed addition, and take the read-site residual at
  the positions after the start point. The propagated direction is the mean
  difference.
- **To settle in this landing's own brief:** the corpus and the start point.
  The pilot used the model's own reasoning on study prompts, starting at the
  last prompt token. The neutral corpus has no prompt boundary, so a rule
  (such as the midpoint) would be a new choice the pilot did not test.
- **Strength enters here,** in norm units as in a run, so the vector needs
  measured residual norms. A vector without them is refused with the repair.
- **Refused, each with its repair:** an agent with adapters, ablation,
  policies, more than one injection, or a band that reaches the read site; a
  source layer at or after the read site; and a propagated direction of zero
  norm.
- **Controls are propagated, not derived.** The negation and each random
  direction are replayed at the source layer at the same strength.
- **Diagnostics:** the size of the change at the read site, the agreement
  between texts, and the cosine to the direct direction when both exist.
- The reconstruction cosine is to the propagated direction.

## Surfaces

- **Both clients:** the `nla` kind in the two import verbs; the new placement
  verbs with status and cancel; the "always referred" rule for the
  `instrument` role in packaging.
- **Engine:** the operation spec and binding; the `instrument` role wherever
  the `lens` role's reference closure is handled (input inventory, staging,
  admission, and the job's pinned reads); routes with census rows; an online
  route's privilege; the engine CLI reference.
- **App:** the import dialog's kinds; the workspace's library subtrees, so
  `runs/nla-instruments` is listed; the Research methods entry.
- **Registration:** a catalog category ("Describe activations in words") and
  its method guide; the interview fixture census; generated resources and the
  client identity; the changelog.
- **Audit allowances:** the operation-registration audit pins dispatch,
  validation, and existing operations' input roles, and the operation-spec
  check fixes the role vocabulary. A new operation and a new role need a
  reviewed allowance in each.
- **Substrates:** `cuda: implementedUnqualified`, `mlx: unsupported`, and
  `mps` to be decided. The Mac authors, imports the record, and reads reports.

## Landing order

1. **Engine core, direct mode.** The loader, the injection, the tokenizer
   preflight, and `nla-describe` with controls. Tested on CPU with a tiny
   random model against hand-computed injection arithmetic. On a site, the
   files are placed by hand for this landing only.
2. **Record-only import** on both clients and in the app.
3. **Engine-side adopt,** with the library subfolder and the `instrument`
   role's reference closure.
4. **Fetch.**
5. **Propagated mode.**
6. **The reconstructor** may move earlier if landing 1 has room.

Later, each separate: a check operation that reproduces a source's reported
reconstruction score; reading positions in a stored run; the full-model form;
and training.

## Landing 1 as built

- **Adapters are applied by this engine's own arithmetic,** not by an adapter
  library: each targeted linear layer computes `W x + Σ s·B(A x)` over the
  adapters in their declared order, through hooks that are removed
  afterwards. A test reproduces the adapter library's own forward pass over
  two active adapters to within 1e-6 in float32. This settles open question
  2. Both real adapter files' headers pass the layout check: 496 adapted
  layers each, which are exactly the plain linear layers the model's
  architecture has under the adapters' target names.
- **The request names the description file,** by a `file` input role
  (`instrumentRecord`), so no new input role was needed yet. The `instrument`
  role and an instrument ID arrive with the import and placement landings.
- **The files are found at** `<lens library>/nla/<sha256>/tensors.safetensors`
  and are placed there by hand. The stored name may change when placement is
  built.
- **Vectors only.** A request names vector artifacts. Naming an agent arrives
  with propagated mode, where its layer and strength matter; in direct mode
  an agent contributes only the vector it injects.
- **Refusal on the engine, facts on the author's machine.** The operation's
  review reports which files are held and never refuses for it; the engine's
  plan refuses.
- **An adapter is described by SHA-256,** not by path, because two
  repositories can use one path.
- **The reconstructor is recorded and not run.** Its part of the description
  is an unchecked object until it is built.
- **Memory:** the plan compares the weights plus the adapters' size on disk
  with the selected GPU, and refuses only when that certain part does not
  fit. Activations are not estimated.
- **The prompt is rendered text plus token ids, both required.** The
  template form this draft allows is refused as not built.
- **Two keys this draft did not have:** `verbalizer.stopTokenIDs` and
  `verbalizer.explanation` (the marks around a description).
- **Generation uses the library's defaults,** not the base model's own
  generation settings, because the source instruments decode from a model
  built without them. A description still ends at the base model's own end
  tokens.
- **A tensor's path to the blocks** must be one the engine's block finder
  knows, so a file for another stack of blocks is refused. The path is not
  required to equal the loaded model's, because a text-only loader and a
  multimodal wrapper name one decoder stack differently.
- **MPS is listed as implemented and unqualified** (open item 5), on the
  strength of a tiny-model run whose greedy output equals the CPU's. No real
  instrument has run there.
- **The Mac app shows no review lines** for this operation yet; the review is
  complete in `--json`.
- **Seeds and random directions are bound to the whole description,**
  including its free-form notes, so editing a note draws new samples.
- **One live GPU run on the public checkpoint,** on one 80 GB GPU, through
  the engine's own plan and job code:
  - The greedy description of the second pilot's direction is the same text,
    character for character, as the one the checkpoint's own code wrote
    there. The negation's greedy description keeps the pilot's theme and
    departs from its text at one word; the pilot generated in batches of 32,
    which is the likely cause and is not proven.
  - Each of three random directions drew its own consistent topic across all
    five of its descriptions, and one of the three read as legal writing.
    Agreement among a direction's samples is therefore not evidence that the
    direction means something. Only the contrast with the controls is.
  - About 32 seconds per description of about 200 tokens, one at a time, so
    about 13 minutes per direction at the defaults, after about 3.5 minutes
    to stage and load a 27B model. Hashing two 1.7 GiB files took 13 seconds.
    One run is not a basis for a walltime estimate, so the review still
    states none.
  - Four of the 25 descriptions reached the 256-token cap before their
    closing mark. The default is now 384.
  - The plan could not size the base model's weights, so memory was not
    compared with the GPU. The shared geometry reader does not accept a
    checkpoint index whose total size is written as a decimal, and it looks
    for the stored precision under one key only. Lens plans for the same
    model share the gap. Not changed here.

## Landing 2 as built

- **One owner, three callers.** `kind: "nla"` is a branch in the existing
  import owner, so `science artifact-plan` and `science artifact-import` on
  both command lines, and the workbench's staging, plan, and import routes,
  all reach it. The Mac command line runs the Python owner, as it does for
  lenses.
- **What is published:** `runs/nla-instruments/<name>/` with `instrument.json`
  (the effective description), `import-receipt.json`, and `source/`. No
  separate record file is written yet; nothing reads one. A qualification
  record arrives with whatever first writes a qualification.
- **The name comes from the effective description,** not from the source
  files' bytes as a lens's does. So key order, whitespace, and whether an
  adapter's numbers were written out or read from a configuration file do
  not change the instrument, and a description published by an import reads
  back under the same name. Free-form notes are part of the description and
  do change it, as they change a run's seeds.
- **An adapter may name its configuration file** (`configFile`, beside the
  description) in place of its numbers. The file is reduced through the
  whitelist from landing 1 and retained under `source/`.
- **A request still names the description file,** now the imported
  `instrument.json`. The `instrument` input role and a request that names an
  instrument ID stay with landing 3, with the audit allowances they need.
  Until then a description at `runs/nla-instruments/<name>/instrument.json`
  is refused when its contents make another name, so an imported description
  cannot be edited in place unnoticed. The place is matched without regard
  to case, and a description written there by hand is refused the same way.
- **The name is a contract.** It is a digest of what `parse` keeps and how
  `to_dict` writes it. Changing either renames every instrument, and each
  imported one would then be refused as edited, so such a change needs a
  migration. A test pins the name of a fixed description to catch it.
- **A plan that passes can be imported.** The plan makes the bytes of
  `instrument.json` and reads them back, so a record that would be too
  large, too deeply nested, or not UTF-8 is refused before the review.
- **After an independent review,** before this landing was committed: a
  configuration file is refused by size before it is hashed; an adapter
  whose `init_lora_weights` rewrites the base weights is refused (the
  whitelist from landing 1 had passed it); the workbench's plan route
  answers with a refusal's own repair; and an empty folder at an
  instrument's name is reported as a possible import in progress.
- **The file-placement advice is in the plan and the answer:** each declared
  tensor file with its library path. Placement is still by hand.
- **The app:** `runs/nla-instruments` is one of the workspace's library
  folders, and the method's page in Research methods and guides has an
  import dialog. It is its own sheet, not a third kind in the lens dialog.
  The lens dialog uploads a tensor file to the connected workbench and
  publishes there. An instrument's description is named by a workspace path
  in a request that is authored in the workspace on the Mac, so the app
  imports it there, through the local owner the Mac command line uses, with
  no upload and no workbench; it needs the Python client that Research
  Setup installs. A lens or SAE description chosen there is turned away
  before anything is read. The workbench's routes still accept the kind for
  a client that stages files.
- **Run on the real checkpoint's own files** (its description and its two
  published adapter configurations): the import gives the same effective
  description the live run of landing 1 used.

## After an independent review (2026-12-18)

A review of landings 1 and 2 on one commit found six defects. They are
repaired in the code that had them, before any release. The live run of
landing 1 predates these repairs.

- **A report names the inputs the job used.** An adapter file was hashed,
  then fingerprinted, so a file put in its place between the two was checked
  against itself, and a report could name the first file for the second's
  bytes. A job now reads each adapter file once, hashes those bytes, and
  builds the tensors from the same bytes, so nothing done to the file or to
  a folder above it can come between the hash and the read. (A second
  review of the first repair, which checked the file's fingerprint around
  the hash and the read, showed that a folder moved aside and back was not
  seen; that repair was replaced by this one.) A queued job read the vector and the description again
  after the queue's own comparison and used whatever it found. The plan now
  states each vector's and sidecar's hash, each is read once and loaded from
  the bytes that were hashed, and the job compares them and the description
  with the reviewed plan before the model loads.
- **One model revision.** A vector's extraction revision was not compared,
  and an adapter configuration's `revision` was ignored. Both are now
  compared with the pinned revision; a conflict is refused, and an absent
  revision or a branch name is reported and recorded, never read as a match.
  A vector that names no model is refused, and the row at the read layer
  must be one row of the model's width.
- **Memory.** Adapter files' length on disk was added to the memory that can
  refuse a GPU type. It is now reported under its own name, and the
  adapters count by their tensors at the run precision where their headers
  were read. The cached-geometry reader the plan shares with probe batches
  missed a checkpoint size written as a whole decimal and a precision kept
  with the language model.
- **The Mac's request review** shows the engine's sentences for a describe
  request, and for any operation it has no words of its own for.
- **Guidance** follows the controls a run has, and no longer calls a theme
  shared with random directions the verbalizer's habit.
- **A repeated import** says when the record of the first import is missing
  or changed, and rewrites nothing.

Not built by these repairs: a Results view in the app that groups each
direction with its controls.

## Decisions so far

- Import first; training is a separate feature.
- Files live where the instrument runs.
- Propagated mode is in scope.
- Defaults: five descriptions per direction, one negation, and three random
  directions.
- No theme scoring at first; reports keep structured rows.

## Still open

1. The replay corpus and start point for propagated mode.
2. Settled by landing 1: the adapters are summed by this engine's own
   arithmetic, which a test holds equal to the adapter library's.
3. The generation rate at one sequence at a time.
4. A gated or private repository's credential on the engine.
5. `mps`.
6. Whether the app lists the library root anywhere; the review checked the
   Python engine fully and the app by file name only.

## Verification

A tiny random base model with matching adapters exercises every path on CPU:
the injection arithmetic against a hand-computed example, the layer-site
indexing, the one-occurrence rule, chunked prefill, the tokenizer preflight,
each loader refusal, each convention and form refusal, the substrate and
zero-norm refusals, stale bytes between review and placement, a repeated
import, a cancelled fetch, and (for propagated mode) the replay against a
hand-computed difference with separately propagated controls. A live GPU run
on the public checkpoint, reproducing its reported score and the pilot's
direction reads, is recorded acceptance work.
