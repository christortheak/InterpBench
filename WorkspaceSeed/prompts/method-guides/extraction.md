# Choose and extract a steering direction

Compare declared activation populations before testing an intervention.

Choose the contrast with the researcher. Record the construct, counter-construct or reference population, model revision, rendering, reading position and intended claim before generating data.

| Method declaration | Inputs | Meaning and limitation |
|---|---|---|
| meanDifference | prompts/concepts/<concept>/positive.jsonl and negative.jsonl; each line has a text string | Difference of class means. Equal counts are not required by the arithmetic. Match nuisance features such as topic and register. |
| lat | The same files, aligned row by row with equal lengths | Paired-difference PCA with normalization and alternating orientation. Order is part of this implementation's recipe. RepE-inspired, not an unchanged RepE replication. |
| emotionGrandMean | prompts/emotions/<concept>/stories.jsonl for every named corpus member; text rows | Concept mean minus the pooled corpus mean, including the target. Corpus membership defines the comparison. |
| designatedReference | Target and explicitly chosen reference stories.jsonl files | Difference from that reference population. Do not select a reference merely because a file exists. |

A minimal stimulus row is {"text":"A statement expressing the declared position."}. It is a schema example, not a validated stimulus set. Keep extraction stimuli, held-out probes, development tasks and final evaluation tasks separate. A neutral corpus used to denominate norm-unit alpha is another pinned input, not the negative class.

Use `authoring prompt contrastive-pairs --concept <concept> --positive <definition> --negative <definition>` for paired stimuli. For story and neutral corpora, hand the coworker the text-row schema and author instructions in this guide; the prompt emitter has no dedicated kind for those corpora. Hand the resulting prompt to a coworker; independently review topic, length, register, polarity leakage, duplication and split overlap before importing. Do not treat generated data as validated evidence.

Declare with experiment attach --method and the explicit rendering/reading/reference/corpus flags shown by that client's help. Authoring is local; execution is steerlab-cli experiment extract on supported Mac cells or steerlab-server experiment extract on the Python engine. Use the client bundle workflow for supported remote stages. A template-aware reading position under raw rendering refuses; assistant-voice extraction is Python-only.

Inspect recipe and input pins in the vector sidecar. Then use held-out validation, a development sweep, baseline and declared controls before freezing final measurement. Cosine alignment or a stable vector alone does not establish a construct or a causal behavioral effect.

## Residual norms for a vector that has none

A strength in residual-norm units is a fraction of the model's typical
residual-stream norm at the injection layer. The vector's record must carry
that norm for each layer (`residualNormPerLayer`), measured on a pinned
neutral corpus. A J-lens direction, a reader-derived vector, an imported SAE
feature, and a vector from before the stamp are written without one, and
`agent create`, a policy action, and attach refuse them until it is measured.
Each route below writes a NEW vector artifact; the original never changes.

**A residual-norm table is a measurement of the model.** It depends on the
model, its pinned revision, the corpus bytes, the reading position, and the
averaging convention, and not on the vector: five directions read at the last
token on one model and corpus share one table. An engine keeps each table it
measures once, in its lens library's `norm-tables` folder, or else in
`runs/norm-tables`. A record whose norms were taken from a table carries a
`normTable` block: the table's store and file name, its file SHA-256, its
identity, and the run folder that measured it. It names no path on any
machine.

In this order:

1. **A J-lens direction: derive it with the neutral corpus.**
   `steerlab-server jlens derive <lens-id> <model-id> --token-id N --revision
   <commit> --corpus prompts/neutral/corpus.jsonl` on the engine, or
   `neutralCorpusPath` on `POST /api/jlens/directions/derive`. When the engine
   holds a table for that model, revision, and corpus, the new direction is
   stamped with its norms at derive time, without loading the model. When it
   does not, the result says so and names the next two routes.
2. **On a cluster: the managed operation `vector-norms`.** An ordinary
   scheduler job, with no interactive GPU session and no token handling. If
   the engine already holds a table of the vector's identity, the job stamps
   from it and loads no model, and its plan says so (`modelLoad`). After the
   job succeeds, the engine keeps the table it used in its own store, so the
   next derivation with this corpus is stamped without a model (route 1).
3. **Where the model is installed:** `steerlab-cli vectors backfill-norms
   <runDir/name>` on the Mac, or `steerlab-server vectors backfill-norms
   <runDir/name> --corpus <path>` on an engine.

The answers for `vector-norms` name the vector's own model, its 40-character
revision (the record's own, when it names one), the vector, and the corpus:

```json
{
  "purpose": "Give the direction residual norms so its strength is in residual-norm units.",
  "claim": "A measurement of the model on this corpus, not a property of the direction.",
  "controls": "The same neutral corpus as the study's other vectors.",
  "selection": "Does not apply: nothing is fitted or selected.",
  "fields": {
    "modelID": "<the model the record names>",
    "revision": "<its 40-character commit>",
    "vectorArtifact": "runs/<run>/<name>",
    "neutralCorpus": "prompts/neutral/corpus.jsonl"
  },
  "advanced": {}
}
```

On the Python client:

```sh
steerlab science interview vector-norms --root <workspace> --json
steerlab science draft vector-norms --answers answers.json --root <workspace> --json
steerlab science publish vector-norms --answers answers.json --destination requests/<new-name> --plan-sha256 <draft planSHA256> --root <workspace> --json
steerlab science input-plan <requestFile> --root <workspace> --json
steerlab science package <requestFile> --archive <archive.tar.gz> --plan-sha256 <input planSHA256> --root <workspace> --json
steerlab runner science-stage <archive path on the runner> --sha256 <bundleSha256> --runner <url> --root <workspace> --json
steerlab runner science-plan <localRequestPath> --runner <url> --root <workspace> --json
steerlab runner science-submit <localRequestPath> --plan-sha256 <planSHA256> --runner <url> --root <workspace> --json
steerlab runner status <job-id> --runner <url> --json
steerlab runner science-fetch <job-id> --runner <url> --root <workspace> --json
```

On the Mac, the same steps are `steerlab-cli science interview vector-norms
--workspace <workspace> --json`, then `science draft`, `science publish`,
`science input-plan`, and `science package` with `--workspace <workspace>`,
then `steerlab-cli remote science-stage`, `remote science-plan`,
`remote science-submit`, `remote status <job-id>`, and
`remote science-fetch <job-id>`, each with `--site <id> --json`. Between
`package` and `science-stage`, move the archive beneath the runner's run root
by the transfer that machine permits.

`science-fetch` exports the job's run folder on the engine, downloads it,
verifies every file against the export, and imports it into the workspace with
a custody receipt: `runs/<vector-norms run>/` holds the new artifact (the same
name, or `outputName`), `residual-norm-table.json` (the table its norms came
from; absent, with the reason in the report, when no table could be written),
`norms-report.json`, and `config.json` with the pinned revision. Use
the new artifact. A J-lens direction reaches a study by either of two routes.
When the layer and strength are already known, `agent create <name> --model
<id> --revision <commit> --vector runs/<vector-norms run>/<name>
--vector-sha256 <its .safetensors SHA-256> --layer <n> --strength <s>` makes
the agent by hand: it previews, and the same command with `--review-sha256
<digest>` writes it. When a sweep should choose them, `experiment
attach-artifact <study> <concept> --artifact runs/<vector-norms run>/<name>
--artifact-sha256 <digest> --manifest-sha256 <digest> --sidecar-sha256
<digest>` pins it as a concept, and `sweep` and `promote` mint the agent.

On a controller with no GPU session, `POST /api/vectors/backfill-norms`
(`steerlab runner science-call vector-norms --action
post-vectors-backfill-norms --request <body.json> --runner <url>`, or
`steerlab-cli remote science-call` with the same operation, action, and
request and `--site <id>`) stamps from a stored table when there is one, and
otherwise refuses and names `vector-norms`. The body names `vectorID`
(`runs/<run>/<name>`), `neutralCorpusPath`, and `modelID`.

## Coworker author prompt

Help author the inputs for this method. First restate the researcher-approved construct, comparison, model/revision, input roles and proposed claim. List unresolved scientific choices as questions; do not choose them silently. Use the schema and public operations above and the selected authoring prompt. Return proposed files separately from an audit describing split independence, labels, nuisance balance, applicability and missing facts. Do not execute, invent pins, or overwrite evidence.

## Independent review prompt

Review the proposed inputs without assuming the author is correct. Check the declared method, schema, labels, split overlap, source/identity pins, baseline and controls, rendering/sampling settings and whether the requested claim follows from the planned measurements. Separate mechanical checks from scientific judgment. Name each blocker and its repair; passing a parser is not scientific validation.
