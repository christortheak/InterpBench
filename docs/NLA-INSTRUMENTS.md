# Natural language autoencoders: describing a direction in words

A natural language autoencoder (NLA) is a pair of readers trained on one base
model at one layer. Its **verbalizer** turns a residual activation into a
short description. SteerLab can use an NLA that someone else trained to
describe a steering direction. It does not train one.

This page covers what is built now: importing an instrument's description
into a workspace, and the `nla-describe` operation in direct mode on the
Python engine. The design for the rest (placement verbs, propagated mode, and
the reconstruction score) is in [NLA-IMPORT-PLAN.md](NLA-IMPORT-PLAN.md).

## What a description is, and is not

A description is text written by a separately trained model about a
direction. It is a lead, not a measurement.

- It can state specifics (names, places, cases, and numbers) that the
  direction does not carry. Read the gist; do not trust the details.
- Each direction is described several times, and so are its negation and
  some random directions. A theme that also appears for the random
  directions may be less specific to your chosen vector. Three random
  directions is a small comparison: each is one direction described several
  times, so a theme they lack is weak evidence that it is specific. A
  promising difference suggests a hypothesis to test on fresh prompts.
- A vector made to steer can lie far from the activations the verbalizer
  was trained on, and fluent text does not show that it was read as
  intended.
- Only the direction enters. A vector's length, and the strength an agent
  applies to it, do not change the description.
- Direct mode reads a vector at the layer the instrument was trained to read.
  It does not show what an agent that steers at another layer does to that
  layer.
- No reconstruction score is computed yet, so no description carries a
  consistency score.
- The result is exploratory. It enters no frozen manifest, and running an
  instrument does not qualify it.

## The description file

An instrument is described by one JSON file. You write it (or a coding
assistant does, from the source's own files), and then import it; see
"Importing a description" below. Every key set
that the engine acts on is closed: an unknown key is refused, never ignored.
The four objects that only record the source's own statements (`source`,
`nla.reconstructor`, `nla.trainingCorpus`, and `nla.reportedScores`) may hold
any keys. The example is shortened in two places: `targetModules` must name
every module the adapter file adapts, and `tokenIDs` must be the whole prompt.

```json
{
  "schemaVersion": 1,
  "kind": "nla",
  "modelID": "example/base-model",
  "modelRevision": null,
  "hiddenSize": 5120,
  "layerCount": 64,
  "source": {"repository": "example/base-model-nla-L42"},
  "nla": {
    "weights": "adapters",
    "convention": "additive-norm-matched-v1",
    "readSite": {"block": 42, "site": "resid_post"},
    "injectionSite": {"block": 1, "site": "resid_post"},
    "verbalizer": {
      "adapters": [
        {"fileSHA256": "<sha256 of the first adapter file>", "type": "lora",
         "rank": 64, "alpha": 16, "rankStabilized": true,
         "targetModules": ["q_proj", "k_proj", "v_proj", "o_proj"], "layers": null},
        {"fileSHA256": "<sha256 of the second adapter file>", "type": "lora",
         "rank": 64, "alpha": 16, "rankStabilized": true,
         "targetModules": ["q_proj", "k_proj", "v_proj", "o_proj"], "layers": null}
      ],
      "injectionTokenID": 158983,
      "prompt": {"rendered": "<the verbalizer's prompt text>", "tokenIDs": [1, 158983, 3]},
      "stopTokenIDs": [],
      "explanation": {"open": "<explanation>", "close": "</explanation>"}
    },
    "files": [
      {"role": "verbalizerAdapter", "repository": "example/base-model-nla-L42",
       "revision": "<40-character commit>", "path": "av_sft_lora/adapter_model.safetensors",
       "bytes": 1867782664, "sha256": "<sha256 of the first adapter file>"},
      {"role": "verbalizerAdapter", "repository": "example/base-model-nla-L42",
       "revision": "<40-character commit>", "path": "av_rl_lora/adapter_model.safetensors",
       "bytes": 1867782664, "sha256": "<sha256 of the second adapter file>"}
    ]
  }
}
```

| Key | Meaning |
|---|---|
| `modelID`, `modelRevision` | The base model the instrument was trained on. A declared revision must be the request's pinned revision. `null` means the source does not say; the run proceeds and records that. |
| `hiddenSize`, `layerCount` | The base model's width and number of blocks. They are checked against the model. |
| `nla.weights` | `adapters`: the verbalizer is the base model plus low-rank adapters. `fullModel` (whole fine-tuned models) is refused by name; it is not built. |
| `nla.convention` | How the activation enters the verbalizer. `additive-norm-matched-v1` is built: at one token, `h + ‖h‖ · v/‖v‖`. `embedding-replace-fixed-scale-v1` is known and refused. |
| `nla.readSite`, `nla.injectionSite` | A **0-based block index** and the site `resid_post`, that block's output. A source that numbers layers from 1, or names a block's input, must be converted. A wrong index still produces text, so check this against the source's own code. |
| `verbalizer.adapters` | The adapters, in the order they are applied. Each names its file by SHA-256 and gives its rank, `alpha`, whether scaling is rank-stabilized (`alpha / sqrt(rank)` when true, `alpha / rank` when false), and its target modules as plain names. `layers` limits it to some blocks; `null` means every block. |
| `verbalizer.injectionTokenID` | The token whose position receives the activation. It must occur exactly once in the prompt. |
| `verbalizer.prompt` | The prompt as the source rendered it, and its token ids. The base model's own tokenizer must render the text to exactly those ids. A `template` form is refused; it is not built. |
| `verbalizer.stopTokenIDs` | Optional extra stop tokens. The base tokenizer's end token, and any end tokens the base model's own generation settings list, always stop a description. |
| `verbalizer.explanation` | Optional marks around the description in the verbalizer's output. An output without them is kept and counted as unparsed. Without this key the whole output is the description. |
| `nla.files` | Every tensor file, by repository, 40-character commit, exact path, size, and SHA-256. Only `.safetensors` files are read. A `.py`, `.bin`, `.pt`, or `.pkl` path is refused, and so is a verbalizer file that no adapter names. |
| `nla.reconstructor`, `nla.trainingCorpus`, `nla.reportedScores`, `source` | Optional objects, recorded as the source's statements. The reconstructor is not checked or run in this version. |

### From a published adapter configuration

A published adapter usually comes with an `adapter_config.json`. Keep that
file beside the description and name it, and the import reads the adapter's
numbers from it:

```json
{"fileSHA256": "<sha256 of the adapter file>", "configFile": "av_sft_lora/adapter_config.json"}
```

An entry that names a `configFile` carries exactly those two keys. The path
is relative to the description's folder, without parent traversal or
symbolic links, and the file is read as data: `r` is `rank`, `lora_alpha` is
`alpha`, `use_rslora` is `rankStabilized`, `target_modules` is
`targetModules`, and `layers_to_transform` is `layers`. An adapter that asks
for anything else is not plain low-rank adaptation and is refused: saved
extra modules, layer replication, automatic class mapping, weight-decomposed
and other variants, per-module ranks, target patterns, bias terms, an
initialization that rewrites the base weights (`init_lora_weights` of
`pissa`, `olora`, `corda`, `eva`, `loftq`, or anything other than `true`,
`false`, `gaussian`, or `orthogonal`), and a base model name that differs. A
field this version does not know is refused too. The file must be an
ordinary file of at most 1 MiB; a larger one is refused unread.
The imported description holds the numbers and no file name.

A configuration file can also name the revision of the base model the
adapter was trained against (`revision`). That is a second statement of the
description's `modelRevision`, so the import compares them, without regard
to case. Two adapters that name different commits are refused, and so is a
commit that differs from the description's. Where the description gives no
revision and an adapter's file names a commit, the instrument records that
commit, the plan says so, and a request that uses the instrument must pin
it. A branch or tag name identifies no version: the plan reports it, and it
is neither compared nor recorded. The plan's `details.baseRevision` lists
what each source named and where the instrument's revision came from.

### What is never read

A checkpoint's own loader code, tokenizer, and chat template are never
fetched or run. No checkpoint folder is handed to a library loader. An
adapter is built from the description's numbers and a safetensors file, and a
file holding anything other than plain low-rank pairs on declared modules is
refused. The tensors must be named for the language model's decoder blocks; a
file whose tensors are named for another stack, such as a vision encoder, is
refused. The base model's own generation settings (a repetition penalty, for
example) are set aside while a description is written, as the source
instruments decode without them; the report records what was set aside.

## Importing a description

The import is the same two verbs that import a lens or an SAE decoder, on
either command line. It reads the description and any adapter configuration
files it names. It reads and moves **no tensor file**, so the machine that
imports does not need to hold them.

```text
science artifact-plan <description.json> --json
science artifact-import <description.json> --plan-sha256 <hash from the plan> --json
```

The plan shows the instrument's name, each adapter's numbers and where they
came from, the read and injection sites, and every declared tensor file with
the place it goes on an engine. Its hash covers the description, each
configuration file, and every tensor file's repository, commit, path, size,
and SHA-256. A source that changes after the review publishes nothing.

The import publishes one folder:

```text
runs/nla-instruments/<instrument name>/
  instrument.json        the effective description: what a run reads
  import-receipt.json    the reviewed plan
  source/                the reviewed description and configuration files,
                         each named for its role (the receipt maps them)
```

- **One description, one name.** The name is `nla-` and 32 hexadecimal
  characters taken from the effective description. The same description
  gives the same name on any machine, whatever its key order or spacing, and
  whether an adapter's numbers were written out or read from its
  configuration file. Importing it again finds the instrument and writes
  nothing. The name follows the text, not the weights: listing the files in
  another order, or spelling an optional key another way, makes another name
  for the same tensor files.
- **A changed description is another instrument.** That includes its
  free-form notes, because a run's seeds are bound to the whole description.
- **An imported description is never edited in place.** A request that names
  `runs/nla-instruments/<name>/instrument.json` is refused when the file's
  contents no longer make that name. Import the description you mean to use.
- **Something else at the name is refused and left alone:** a link, a file,
  or a folder that does not hold this description. The repair is to move it
  aside. An empty folder there may be another import that is publishing; the
  repair is to import again in a moment.
- **A plan that passes can be imported.** A description whose record would
  be larger than 4 MiB, or could not be written as UTF-8, is refused at the
  plan.
- **An instrument already held keeps the record it has.** Importing it again
  writes nothing. The result's `importHistory` is `verified` when three
  things hold, which `importHistory.covers` lists: the receipt is the plan
  it records (the plan's hash, computed again from the receipt's own fields,
  is the hash the receipt carries), the receipt names this instrument with
  the model and revision the instrument's own record names, and each source
  file the receipt says was kept is there with the bytes the receipt names.
  What the import added to the receipt afterwards (when it ran, and where it
  put things) is outside that hash.
  That is a check of a record against itself and the instrument. It is not
  a seal, and it does not say who wrote the receipt. When any of the three
  fails, the result says which, and the instrument is still used: it is its
  own description, and that is checked on every use. Nothing is restored, because a receipt
  written now would not be the record of the import that was made. To keep a
  full record, move the folder aside and import again from the source.
- **What an import cannot check.** It holds no tensors, so it cannot check
  tensor names or shapes. The engine that runs the instrument does that.
- **The record is unqualified.** Import establishes nothing about how
  accurate the instrument's descriptions are.

A description you wrote by hand and did not import still works: name its
workspace-relative path in a request. The report says whether the
description was imported, and gives the instrument's name either way.

**In the app:** open Research methods and guides, choose "Describe a
direction in words", and click "Import an instrument's description…". The
dialog reviews and imports the description in the workspace on this Mac,
through the same owner as the command line, and shows the same plan: the
instrument's name, the model, the read and injection sites, each adapter's
numbers, and every tensor file with the place it goes on an engine. Nothing
is uploaded, and no workbench connection is needed; the dialog uses the
Python client on the Mac, which Workspace → Research Setup installs. This
differs from the
lens dialog, which uploads a tensor file to the connected workbench: a
request is authored in this workspace and names the description by a
workspace path, so the description is imported here. The app treats the
folder as one of the workspace's libraries, not as a run.

## Where the tensor files live

The files are large and are kept where the instrument runs, not in the
workspace. An engine keeps them in a subfolder of its lens library, each
under its own SHA-256:

```text
<lens library>/nla/<sha256>/tensors.safetensors
```

In this version the files are placed by hand. Download the exact commit the
description names, check each file's SHA-256, and copy it to that path on the
engine. The lens library's folder is the engine's `STEERLAB_LENS_LIBRARY_ROOT`
(a site profile sets it from its `lensLibrary` folder). An engine with no
lens library holds no instrument files; give it one to use an instrument.

- A machine that only authors the request holds none of the files. Its draft
  says so and is not refused.
- The engine that runs the job refuses a plan whose files it does not hold,
  and names each missing file and where to put it. To plan, it checks each
  file's size and reads its header (tensor names, shapes, and types)
  against the description. It hashes a file then only when the header is
  not the declared layout, to say whether the file is the wrong file.
- The job reads each file whole, hashes those bytes, and builds the tensors
  from the same bytes, before the model loads. A file with other bytes, or
  of another length, is refused and no tensor is made from it.

No verb deletes a library entry, and no workspace holds the bytes. If a site
loses the files and the source repository is gone, the instrument is gone.

## Running it

`nla-describe` is a managed method, authored like the others:

```text
science interview nla-describe --json
science draft nla-describe --answers answers.json --json
science publish nla-describe --answers answers.json --destination requests/<name> --plan-sha256 <hash>
```

| Field | Default | Meaning |
|---|---|---|
| `modelID`, `revision` | required | The base model and its exact commit. |
| `instrumentRecord` | required | The description file, workspace-relative: for an imported instrument, `runs/nla-instruments/<name>/instrument.json`. It travels with the request; the receipt and the retained sources do not. |
| `directions` | required | Vector artifacts extracted on this model by the Python engine, each nonzero at the instrument's read layer. To describe an agent's direction, name the vector it injects. |
| `negation` | `true` | Also describe each negated direction. |
| `randomDirections` | `3` | Random directions per vector, drawn by the stamped `gaussian-isotropic-v1` rule. |
| `sampledDescriptions` | `4` | Sampled descriptions per direction, beside one greedy description. At least 1. |
| `temperature` | `0.7` | For the sampled descriptions. No nucleus or top-k cut is applied. |
| `maxNewTokens` | `384` | A description that reaches this is kept and marked truncated. With a cap of 256, four of the 25 descriptions in the first live run were cut off before their closing mark. |
| `seed` | `0` | Every sampling seed and random direction derives from this, the instrument, and the model revision. |
| `dtype`, `device` | `bfloat16`, engine's choice | As for other model operations. |

Refused before the queue, each with its repair: an instrument for another
model or revision; a direction from another model, from another commit of
this model, from the MLX engine, that names no model, that is zero at the
read layer, or whose row there is not one row of the model's width; a prompt
the base tokenizer does not render to the declared ids; and, on the engine,
files that are not held or weights that no declared GPU holds.

**One model revision.** The request pins a commit. The instrument's
`modelRevision` must be that commit, and so must each vector's recorded
extraction revision, compared without regard to case. Two commits that
differ are refused. A vector that records no revision, or records a branch
or tag name, cannot be compared: the plan says so, the run proceeds, and the
report records `unknown` or `notComparable` for that vector under
`revisions`. Equal width is never read as compatibility.

**The inputs a job used.** Each vector file and its sidecar are read once;
the hash the plan and the report state is of those bytes, and the direction
is loaded from them. A queued job reads the workspace again when it starts,
so it compares the instrument's description and every vector with the plan
that was reviewed, and refuses (`nlaInputsChanged`) before the model loads if
any differs. The report's `reviewedInputs` says what was compared.

The job reads each adapter file whole into the engine's host memory. Its
SHA-256 is of those bytes, and its tensors are built from those same bytes,
in one read, so the hash a report names is of what was used, whatever
happens to the file or to a folder above it before, during, or after that
read. (The worker checks the plan again before the job starts, and that
check reads the files' headers; nothing it reads is used to describe.) A
file with other bytes stops the job (`nlaFileBytesDiffer`), and a file the
engine's account cannot open is said to be unreadable (`nlaFileUnreadable`).
The cost is host memory, which the plan states: the job holds every file's
tensors while the model loads, and for a moment the bytes of the file it is
reading as well. For two files of 1.7 GiB each that is about 3.5 GiB held
and about 5.2 GiB for a moment.

**Memory.** The plan's estimate counts the base model's weights at the run
precision and, where the engine has read the adapter files' headers, each
adapter's tensors at that precision. A file's length on disk is reported as
`adapterFileBytes` and is not part of the sum: a float32 adapter on a
bfloat16 model takes about half its file's length. Only what is known can
refuse a GPU type. Where the checkpoint's size or stored precision is not in
the local cache, the estimate is partial and nothing is compared.

The run precision is the one the request names. With `dtype: "auto"` it is
the loader's choice for the request's device: bfloat16 on CUDA, float32 on a
CPU, and float16 on an Apple GPU (Gemma 3 takes bfloat16 there, or float32
where the build has none). It is never read from the precision
the checkpoint is stored in. A request with `auto` and no device has no
certain figure of its own, because the engine picks the device where the job
runs. When the job is placed on one of the site's GPU types, the estimate for
a CUDA GPU (`onCUDA`) is the one compared, and the plan's memory review says
it was counted at bfloat16.

The adapter files a job holds on the host (`hostBytesAtPeak`) are compared
with the job's Slurm memory request in `memoryReview.host`. That comparison
is an advisory and never refuses. When the files may not fit, the repair is
to raise the site's memory request.

The run directory holds `report.json`, `descriptions.jsonl`, and the usual
`config.json` stamp (engine build, platform, and library versions). Each row
gives the direction, its role (`direction`, `negation`, or `random`), the
sample number, the seed, the raw text, and the parsed description. An
interrupted run publishes nothing and is run again.

## What is not built yet

- Verbs that place the files on an engine by fetch or by adoption, and an
  instrument named by its ID in a request (a request names the description
  file).
- Naming an agent instead of its vector, and propagated mode for an agent
  that steers at another layer.
- A prompt given as a template to render.
- A view of a finished run in the Mac app's Results that groups each
  direction with its controls and marks truncated or unparsed samples. The
  run's `descriptions.jsonl` carries each row's role, `truncated`, and a
  null `description` when the text did not parse.
- The reconstructor and its consistency score.
- Instruments published as whole fine-tuned models, or under the
  embedding-replacement convention.
- A check against a public checkpoint's reported score, which needs the
  reconstructor. One live run on a public checkpoint for a 27B model wrote,
  for a direction on its own, the same greedy description as that
  checkpoint's own code, character for character. That is one direction on
  one instrument; the automated tests use a tiny random model.
