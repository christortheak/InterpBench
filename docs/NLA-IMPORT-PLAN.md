# Importing a natural language autoencoder (draft design)

Status: draft for discussion, 2026-12-18. Nothing here is implemented.
Base: `7934bf50` (0.9.26).

A natural language autoencoder (NLA) is a pair of adapters on a base model. The
**verbalizer** turns one residual activation into a short description. The
**reconstructor** turns that description back into an activation, which gives a
reconstruction score. This plan covers bringing in an NLA that someone else
trained and using it to describe a steering direction. Training an NLA is a
separate feature and is out of scope.

## What a pilot on a public checkpoint showed

Two one-GPU pilots ran a public 27B checkpoint (verbalizer and reconstructor at
one layer, about 5 GB of adapters) outside SteerLab. The design follows what
they supported.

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

## How it resembles a lens import, and where it differs

It is an **instrument**, like a J-lens, and not a steering vector, like an SAE
decoder row. It should use the same owner and the same two steps:
`science artifact-plan`, then `science artifact-import` with the reviewed hash.
The contracts in [GENERAL-ARTIFACT-IMPORTS.md](GENERAL-ARTIFACT-IMPORTS.md)
carry over: a JSON description beside the original files, hashes captured at
review and checked again at publication, source declarations recorded and not
fetched, unknown revisions left unknown, and no qualification inherited.

Four differences need their own contracts.

1. **It is not one tensor.** An NLA is several adapter files, an optional
   reconstructor head, and a fixed prompt. The description lists every file by
   role.
2. **It has an execution convention.** How the activation enters the verbalizer
   (site, token, and scaling) and how the reconstructor reads out are part of
   the instrument. A lens is `J @ h`; an NLA needs these stated. SteerLab
   implements named conventions itself and never runs loader code shipped with
   a checkpoint.
3. **Import cannot prove it works.** A lens import checks shapes and finiteness.
   An NLA's adapters can be checked for shape against the declared model, but
   whether it describes anything is only known after a GPU run. The record
   starts unqualified, and a separate check operation supplies evidence.
4. **Using it needs the base model on a GPU.** Import stays a CPU operation.
   Description is a managed GPU operation. The pilot measured about 57 GB
   loaded and 63 GB while generating at batch 32 for a 27B model in bfloat16.

## Contracts before implementation

### The description

`schemaVersion: 1`, `kind: "nla"`, `modelID`, `modelRevision` (null if unknown),
`hiddenSize`, `layerCount`, and optional `source` as for lenses. Then:

- `nla.readLayer`: the one residual layer the NLA was trained to read.
- `nla.convention`: a named convention. The first is
  `additive-norm-matched-v1`: the activation is added at the output of
  `nla.injectionBlock`, at the position of `nla.injectionTokenID`, scaled to
  the norm of the hidden state already there. Only the direction of the
  activation is used. An unknown convention is refused with the list of known
  ones, because the computation cannot be performed as described.
- `nla.verbalizer.adapters`: an ordered list of adapters (the pilot's
  checkpoint stacks two). Each names its small configuration file, which sits
  beside the description, and its tensor file by repository path, size, and
  SHA-256. The model hub lists that hash for every large file at a revision,
  so a description can be written, reviewed, and named before any large file
  moves.
- `nla.verbalizer.prompt`: the rendered prompt and its token IDs. The tokens
  are checked against the base model's tokenizer when the instrument is first
  loaded, and a mismatch is refused.
- `nla.reconstructor` (optional): adapters, the head tensor, its own prompt
  template, the number of blocks it runs, and its normalization. Without it,
  description still works
  and no reconstruction score is reported.
- `nla.trainingCorpus` and `nla.reportedScores` (optional): recorded as the
  source's declarations.

### Import

- Plan runs wherever the description is, and moves no large file. It checks
  the adapter configurations against `hiddenSize` and `layerCount`, that every
  tensor file is declared with a size and a SHA-256, and that paths stay
  inside the description's folder. It reports whether the executing engine
  already holds each file.
- Import runs on the executing engine. After the files arrive and match their
  hashes, it reads tensor headers and checks every adapter's module names and
  shapes against the declared model, and that values are finite. A file that
  fails is not published.
- The instrument is named from the reviewed files, as lenses are:
  `nla-` followed by 32 hexadecimal characters of the hash over the description
  and every file hash. The same reviewed import gives the same name anywhere.
- It publishes the bytes to the executing engine's library (see "Where the
  files live") and the record to `runs/nla-instruments/<id>/`: the effective
  description, the file hashes, and an import receipt. Nothing is converted.
- A repeated import finds the existing instrument. Nothing is ever replaced.

### Where the files live

The files live where the instrument runs, and nowhere else. A machine that
only authors and reads results holds the instrument's record, not its bytes.

- **Precedent.** Base models already work this way: `model plan` and
  `model install` put a pinned revision on the machine that executes, and the
  authoring machine never holds the weights. Lenses are close: runs on a site
  read the site's lens library, a request carries a reference and no lens
  bytes, and a lens fitted on a site stays there. The one difference is that a
  lens imported on the authoring machine also stays in that workspace as the
  source. An NLA does not: its source is the declared repository revision and
  the reviewed file hashes.
- **On a cluster site,** the bytes go in the permanent storage the profile
  already declares for lenses (`constraints.storageRoots.lensLibrary`), in a
  subfolder of it. Each large tensor file is one entry, filed under its own
  SHA-256, exactly as a lens's converted file is. The instrument's record
  lists its files by role and hash; the small configuration files travel in
  the record. No new storage role is declared, so a site's environment file
  does not change. A site with no declared library has none; nothing is
  guessed.
- **On a machine that runs its own work** (a workbench or runner with a GPU),
  the bytes sit in that engine's own library, as lenses do.
- **Getting the bytes there.** Two routes, neither through the authoring
  machine, and both built from code that exists.
  - *Fetch.* The engine downloads the named files, and only those, from the
    declared repository at an exact revision, in the installer's online child.
    This is how a published lens is acquired today (`jlens/acquire.py` calls
    `model_install.run_install` with a revision and a list of file patterns).
    Each file is then copied into the library and hashed, and is published
    only if the hash is the one reviewed. Because only named files are
    fetched, a checkpoint's loader code never arrives.
  - *Adopt.* On a site that declares no compute-node internet, the researcher
    copies the files beneath the engine's run root with the site's transfer
    tool, and the import adopts each by path. `lens_library.adopt` already
    does this for one file: copy, hash, and publish create-only.
- **What the authoring workspace keeps.** `runs/nla-instruments/<id>/` holds
  the description, the file hashes, the source declaration, and the import
  receipt. A status read says which sites hold the bytes.
- **If a site loses the bytes,** every request that names the instrument is
  refused with the repair: fetch or adopt again. The same files give the same
  instrument, so nothing downstream changes.

The custom lens importer does no network access. Fetching here follows the
contract of the model installer and of published lens acquisition: an exact
revision, a reviewed plan, and the engine as the only downloader.

### Describing a direction (`nla-describe`, managed GPU operation)

- **Inputs:** the instrument, and one or more vectors or agents from the
  workspace. In direct mode an agent contributes its direction only. Strength
  does not enter, because the convention uses direction alone, and the report
  says so.
- **Layer rule:** the NLA reads one layer, `nla.readLayer`. A vector file that
  carries that layer is read there directly (**direct** mode). Any direction
  can instead be read in **propagated** mode, described below, and a direction
  that exists only at another layer must be. When both are possible the
  request chooses, and the default is direct.
- **Controls, on by default:** the negated direction, and matched random
  directions. The report shows them beside the result. In propagated mode each
  control is propagated in its own right (see below).
- **Samples:** five descriptions per direction by default (one greedy, and
  four sampled at temperature 0.7), with the seed recorded. A single
  description is not shown alone. The pilot's five-of-five agreement is what
  made its direction reads credible.
- **Default controls:** one negation and three random directions, each with
  the same five samples. One random direction, as in the pilot, cannot show
  whether "noise" looks the same twice. The pilot generated about one
  description per 1.3 seconds at batch 32, so a direction with its controls
  is about half a minute after the model has loaded. All counts are request
  fields.
- **Reconstruction:** when a reconstructor is present, each description's
  cosine to the input direction is reported, labelled as a consistency score
  and not as a measure of truth.
- **Output:** a report under the run's output folder with the raw generated
  text, the parsed description, unparsed outputs counted and kept, the
  effective configuration, and fixed limitation text.
- **Identity:** the report binds the instrument's ID, the model revision, each
  vector's hash, the mode, and in propagated mode the strength and the
  neutral prompt file's hash. It is exploratory evidence. It does
  not enter a frozen study's manifest and adds no freeze gate.

### Propagated mode (in the first slice)

This is what lets an agent at one layer be read by an NLA trained at another.
It answers "what does adding this direction at its own layer do to the layer
the NLA reads?"

- **Computation:** over a declared set of neutral prompts, run the base model
  with and without the intervention and take the read-layer residual at the
  same positions. The propagated direction is the mean of the differences. The
  intervention uses the run-time injector unchanged, so the layer, the norm
  units, and the positions touched are those of a study run.
- **Strength enters here.** The effect at the read layer is not linear in the
  dose, so the request names a strength, or takes the agent's own. The report
  records it. This is the one place the direct-mode rule "direction only" does
  not hold, and the report says which mode produced each description.
- **Neutral prompts:** a workspace file with a recorded hash, in the role the
  managed input closure calls `file`. The default is the workspace's neutral
  corpus, `prompts/neutral/corpus.jsonl`. A set of fewer than a stated minimum is an advisory, not a
  refusal.
- **Controls are propagated, not derived.** The negated direction and each
  random direction are injected at the source layer at the same strength and
  propagated separately. Negating the propagated result, or drawing a random
  direction at the read layer, would not be a fair comparison.
- **Diagnostics in the report:** the size of the change at the read layer
  relative to the residual norm; the agreement between prompts (mean pairwise
  cosine of the per-prompt differences), so an unstable propagation is visible;
  and, when the vector file also carries the read layer, the cosine between
  the propagated and the direct direction.
- **Cost:** two forward passes per neutral prompt for each direction and each
  control, before any description is generated. No extra model is loaded.
- **Refusals:** a source layer at or after the read layer (the intervention
  cannot reach it), and a propagated direction of zero norm.

### Substrates

Python on CUDA is the only measured combination. The Mac can author the
request, import the files, and read the report. MLX execution is not
implemented, and the app says so and offers the Python route. This goes in
`docs/substrate-capabilities.json` as unmeasured elsewhere.

### Surfaces

Both clients gain nothing new for import: the existing `science artifact-plan`
and `artifact-import` accept the new kind. `nla-describe` is an ordinary
managed operation (`docs/techniques/operations/nla-describe.json`, an owner
module under `experiment/`), reached through the existing science plan and
submit verbs and the app's Research methods entry. A new catalog category,
"Describe activations in words", gets a method guide that a coding agent can
use to prepare the description.

## Later slices, each separate

1. **`nla-check`.** Reproduce the source's reported reconstruction score and a
   shuffled control on a declared corpus, and record the result as the
   instrument's qualification.
2. **Reading positions in a run.** Describe activations at chosen token
   positions of stored generations, with a text-only control. The pilot
   supports this only for confirming strong steering.
3. **Training.** A different feature with its own plan.

## Decisions so far

- Import first; training is a separate feature.
- Propagated mode is in the first slice.
- Files live where the instrument runs (above).
- Defaults: five descriptions per direction, one negation, and three random
  directions. Every count is a request field.
- No theme scoring in the first slice; the report keeps structured rows so
  themes can be scored later.

## Theme scoring: left out of the first slice

The pilot scored fixed themes by asking the base model yes or no about each
description. The first slice ships text only, for three reasons.

- Themes must be chosen before looking, which works against exploring.
- The judge adds its own error. In the pilot it flagged the planted theme at
  18% of positions where a keyword check found 44%.
- What persuaded in the pilot was the text beside its controls, not a score.

The report keeps every description as structured rows (direction, control,
sample, seed, and text), so themes can be scored later by any judge without
running the NLA again.

## Settled by reading the code and one site (2026-12-18)

**How much of the lens library carries over.** Most of it, with two names made
into parameters.

- The store in `jlens/lens_library.py` is content-addressed and holds one file
  per entry. Its entry check, create-only publication, staging, clean-up of
  idle debris, adoption, hash verification, and "is it held" checks do not
  depend on what the file is.
- What is specific to lenses: the fixed file name `jacobians.safetensors`, the
  entry key `convertedSHA256`, the wording and codes of its refusals, the
  lens record registration (`register`), and keeping a finished fit
  (`keep_fitted`). The last two are not needed here.
- Upload in parts from a researcher's machine is not needed either, since no
  route passes through that machine.
- A subfolder of the library root is safe beside existing entries: the
  library's clean-up lists only its `.incoming` folder, and an entry is found
  by a 64-character hash name, so no engine, old or new, reads or removes a
  folder with another name.
- New work: an `instrument` input role in `experiment/managed_inputs.py`
  beside the `lens` role. It is always a reference and never carried. Staging
  checks that every file is held, the queued job hashes each file once, and
  the job reads only what its plan named, as `artifact_paths` does for lenses.
- The lens library is covered by its tests, not by the pinned audits, so
  making the file name and wording parameters needs no audit allowance.

**Whether a site's engine can fetch.** On the one cluster site checked, yes.

- Its profile declares compute-node internet. The installer refuses only when
  a profile declares none, and runs stay offline either way.
- Its login node reached the model hub, and a compute node downloaded the
  public checkpoint's four large files and matched each to the hub's listed
  SHA-256, without a credential.
- Its lens library is on permanent storage and holds one lens (about 6 GB),
  with several hundred gigabytes free. The public checkpoint's reinforcement
  stage needs three files, about 4.5 GB.

## Still open

1. A fetch of an instrument through the engine's own installer has not been
   run; the download above was a hand-written job.
2. A gated or private repository needs a credential on the engine. The
   existing rule applies (reached by path or the keychain, never a value in a
   file or on a command line), and has not been exercised for this.

## Verification

A tiny random base model with matching adapters exercises every path on CPU.
Check the injection arithmetic against a hand-computed example, the prompt
token check, refusals for an unknown convention and a wrong-layer direction,
stale bytes between review and import, repeated import, propagated mode
against a hand-computed difference on the tiny model (including separately
propagated controls and the source-layer refusal), and that no loader
code from a checkpoint is ever imported or run. A live GPU run on the public
checkpoint, reproducing its card score, is recorded acceptance work.
