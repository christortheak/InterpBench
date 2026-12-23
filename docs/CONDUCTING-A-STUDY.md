# Conducting a Study

The operating manual for a study whose result has to survive review — one level
deeper than [ONBOARDING.md](ONBOARDING.md), which gets you to a first frozen
experiment, and beside [METHODS.md](METHODS.md), which carries the math and the
validity rationale for each recipe. The subject here is the sequence of
**decisions** a study forces, in the order the lifecycle forces them, and what
each costs if you make it late. The command line is the source of truth: a
result you cannot reproduce headlessly is a result you cannot hand to anyone,
and the app drives the same engine through the same store (§8).

The running example is **formality** — the register difference between "I
regret to inform you" and "bad news, sorry" — the concept in a source
checkout's [SampleWorkspace](../SampleWorkspace/README.md). Substitute your
own; nothing in the engine knows the difference.

Companions: [GENERAL-INTRODUCTION.md](GENERAL-INTRODUCTION.md),
[RESULTS-ARCHITECTURE.md](RESULTS-ARCHITECTURE.md) (what each layer of result
licenses you to claim), [CLI-REFERENCE.md](CLI-REFERENCE.md) (every verb, flag
and refusal), [Server/README.md](../Server/README.md) (the Python engine and
the cluster path), [SECURITY.md](../SECURITY.md).

Every Mac lifecycle command below is typed `steerlab-cli` — the Swift CLI's own
name. `steerlab` and `steerlab-cli` are **two products, not two spellings**:
the short name is the cross-platform Python client, with a smaller verb surface
(CLI-REFERENCE §1.4), and `steerlab-server` is the Python engine (§7 here).

---

## 1. The decisions, and where each is made

| # | Decision | Made at | Cost of making it late |
|---|---|---|---|
| 1 | concept family, task, endpoint | before any file exists (§2) | a confound no statistic repairs |
| 2 | stimulus texts, and their independence from the outcome | authoring (§2.2) | the whole result |
| 3 | which instrument measures the endpoint | `set-instruments` (§2.4) | prose parsing, and a parser confound |
| 4 | extraction recipe and reading position | `attach` (§4.1) | re-extract, re-validate, re-freeze |
| 5 | dose (layer × α), and how it was chosen | `set-sweep-grid` → `set-sweep-selection` → `sweep` → `promote` (§4.4) | selection on the confound you meant to rule out |
| 6 | the control set | `declare-condition` (§5.1) | an effect indistinguishable from perturbation |
| 7 | all of the above, jointly | `freeze` (§4.6) | the firewall itself |
| 8 | the substrate the measured run executes on | before `validate` (§6) | evidence that does not satisfy its own gate |

Everything from #1 to #7 happens **before any behavioral outcome is measured**.
That ordering is the discipline:

> You choose and freeze every setting — stimuli, recipe, layer, α, model
> revision, instrument, controls, judges — *before* you measure the behavior
> you will report.

Mechanically an experiment is a **recipe, not a vector**:
`experiments/<name>/experiment.json` pins its inputs by SHA-256 and its options
by value, and runs re-derive vectors deterministically into immutable
directories that stamp the manifest hash they ran against. Drift in any pinned
byte is a `verify()` violation, never a silent change. **Freeze before you run,
and iterate by `duplicate`, never by editing.**

---

## 2. Design before data

### 2.1 Concept family, task, endpoint

**The concept family.** A single direction is hard to interpret: you can show
it moves an endpoint, but not that the *direction* rather than any perturbation
of that size did it. Design at least the concept of interest, one or more
**control concepts** that should not move the endpoint, and — where the claim
admits one — a **positive-control concept** that plainly should, without which
a null on the concept of interest is uninformative rather than interesting.

**The task.** The measured task-prompt set is a pinned file. Write items a
person could score without knowing which condition produced them, keep their
subject matter away from the stimulus texts, and give every item a stable `id`:
the engine keys baselines by id, so a renumbered file is a different
measurement.

**The endpoint.** Not "does the output change" but a specific quantity — a
categorical choice, a magnitude on an ordinal scale, a judged preference
against the item's own baseline, a scored style feature. Decide it before
authoring the task, because the endpoint decides the item shape (§2.4).

### 2.2 Outcome-independence: the firewall as a design discipline

The freeze lifecycle is a mechanism, and a mechanism cannot save you from a
stimulus set that already contains the outcome. **The texts a direction is
extracted from must be independent of the outcomes it will be tested on.** If
the formality stimuli discuss the same situations the task prompts pose, a
shift in the endpoint proves only that the model noticed a topic; no pairing,
bootstrap, or correction repairs that, and a reviewer who can say "the vector
already knew about the task" has ended the study. Keep the concept's subject
matter, vocabulary, and scenario space disjoint from the task's.

Two corollaries. **Held-out validation scenarios must never name the concept**,
because they exist to show the direction detects the concept *without* its
vocabulary — a scenario saying "formally" tests a keyword. And **nothing
measured may be tuned on the measurement**: dose selection happens on a
separate dev split (§4.4), confirmation on prompts disjoint from the screen's
(§5.5).

A third rule governs the stimulus file itself: **content matching.** Positives
and negatives must differ in the concept and nothing else — same topics,
lengths, register otherwise — because a length or subject asymmetry *becomes*
the direction. `validate`'s per-stimulus margins show the mislabeled and
off-axis items; cut them and re-attach.

### 2.3 Spanning the relevance ladder

Where the question is whether behavior tracks *task-relevant* considerations or
is also moved by *task-irrelevant* ones, choose concepts to span that ladder
deliberately and record where each sits: concepts a competent procedure should
weigh, concepts plausibly persuasive but with no business bearing on the
endpoint, and concepts with no defensible bearing at all. Nothing in the code
knows a concept's rung — what the engine gives you is that each rung is an
ordinary attached concept with its own held-out probe, sweep, arm and paired
statistic, so comparing rungs compares like with like.

### 2.4 Declaring the instrument

Outcome instruments are **declared, never inferred**.

| instrument | what it measures | reach for it when |
|---|---|---|
| `sampledText` | generated prose, scored by metrics, judges, style taxonomies | the task is open-ended, or a rubric must read it |
| `answerTokenLogprob` | log-probability of each declared option's tokens | the endpoint is categorical — the default |
| `choiceProbability` | normalized probability across the option set | a categorical endpoint reported as probabilities |
| `ordinalScale` | a graded readout over an ordered option set | magnitude endpoints (`--ordinal-aggregation expectedValue\|argmax`) |
| `repeReaderScore` | a fitted reader's score on the generation | reading-instrument studies (METHODS) |

`repeReaderScore` is a **relative** endpoint: report it as a difference between
conditions, not against an absolute threshold. A template-pair reader
(`unsupervisedTemplatePair`) scores new text under its T+ instruction while its
probe was centered between T+ and T−, so its scores carry a constant positive
offset — one that cancels in a between-condition comparison and does not cancel
in the claim "this score is above zero, so the concept is present"
(`docs/REPE-IMPLEMENTATION-BRIEF.md` §1).

```bash
steerlab-cli experiment set-instruments formality-pilot answerTokenLogprob
```

**Categorical endpoints should prefer the log-probability instruments over
sampled prose**, for three reasons that decide the study's sensitivity: they
are *deterministic* (temperature-free, no sampling variance, no seed policy to
defend); they need *no parser*, and a parser failing at a rate correlated with
the intervention is a confound rather than a nuisance (§5.4); and they are
*more sensitive*, because a margin between options moves continuously while a
word count moves only when the model changes its mind. Items carry the options,
but the instrument remains an explicit declaration:

```jsonl
{"id": "item-01", "prompt": "…Answer with exactly one word: road or rail.", "options": ["road", "rail"], "target": "rail"}
```

`pin-prompts` raises a `choiceItemsWithoutInstrument` advisory when a file
carries options and no direct-scoring instrument is declared — the run will
then record prose and nothing else. The reasoning effort must be `off` for
log-probability arms (`reasoningEffort`, declared by `set-sampling
--reasoning-effort`; a manifest frozen under the old `qwenThinkingEnabled`
boolean reads `true` as `xhigh`), and a manifest asking for both is refused.
A non-off effort is gated on the model's chat-template capability record
(`prompts/models/`, probed from the pinned template — CLI-REFERENCE §4.4):
`on` needs only a thinking switch, a level needs the template to accept it
(Qwen3-14B/-32B ignore `reasoning_effort` and take `on`; Qwen3.8 accepts
low/medium/xhigh), and the run stamps the record it rendered under.
A model whose template takes a level and has no switch (Muse Glimmer 1.5)
always reasons: `off` is refused on it by name, and so is a study that
declares no effort, so declare a level and a reasoning budget. The
log-probability instruments are refused on it; use sampled answers. Its
reasoning arrives as a separate message, which the engine records as a
leading `<think>` block (CLI-REFERENCE §4.4).
A study that DOES reason declares the reasoning block's own cap beside the
effort (`--reasoning-max-tokens`); `--max-tokens` is then the answer budget,
and a generation that spends the reasoning cap without ever closing its block
is recorded `lengthInReasoning`, which the truncation gate counts as cut off.

**What a sampled answer is scored from, when the study reasons.** The record
keeps the whole text in `output`, reasoning included. On either engine it
also carries `answerStatus` (`answered`, `noAnswer`, `cutOffInReasoning`, or,
for a model that writes its reasoning as a separate message the engine could
not read, `unclear`) and `answer`, the text after the leading reasoning
block. The sampled tokens decide where the answer starts, so a `</think>`
written as ordinary text inside the reasoning never moves it. The parsed
choice, a numeric endpoint, generated-text battery grading, the
failed-attention-check exclusion, the paired judge, the per-response coder,
and the choice re-read all read the answer, so a reasoning block that tries
out "NO" before the model answers "YES" is scored as YES. The Mac capability
battery is the exception to the sampled tokens: it generates under the
thinking switch alone and is read from its text, so a study that declares a
level or a reasoning budget should run its battery on the Python engine (see
the battery paragraph of the sweep section). A reply with no answer has no choice
and earns no credit, even when the model stopped on its own. A judged
evaluation of a reasoning study says which reading its sides used
(`sideReading`) and counts it (`sideReadings`), and one begun on whole outputs
before this change finishes on them and says so. An older reply whose text
cannot settle where its answer is (no reasoning tag and no probed capability
record, or an agent arm from before agents recorded their level) is read
whole, and so is its partner in the pair: a judge never compares an answer
with a whole reply. The evaluation warns before judging, and a probe settles
the first kind for a fresh evaluate. Ask for the answer in JSON or
after "Final answer:" anyway: a short, marked answer is the reading least
likely to be cut off. The text measures (`wordCount`, `distinct2`,
`markerDensity`) and the reader scores keep their meaning, the whole output,
as in every study analysed before this change; so do the reasoning-style
scores, the quote check of an adjudicated endpoint, and the results export.
A deliberate study of the reasoning itself reads them there, and a study of
the answer's length reads `answer`. A study whose reasoning is off is scored
exactly as before, except on a template that always reasons (Muse Glimmer
1.5), whose records carry the answer whatever the study declares. Records an
older engine wrote are read from their text; analyze advises
`--reread-choices` for their stored choices, and the re-read counts apart the
replies their text cannot settle (a reply with no tag when no probed
capability record says whether the template opens the reasoning block, so
probe the model first). Both engines read the answer by the same rule
(CLI-REFERENCE §4.4). The Mac engine finds the boundary from the sampled
tokens when the study declares a reasoning budget, and otherwise from the
text, its finish reason, and its rendered prompt.

**Two declarations that scope what an instrument reads.** Both are draft-only,
both exist on the cross-platform client under the same spelling, and both
*derive* their pin from a workspace file rather than taking it as an argument —
which is what makes them preregistration facts rather than settings. (A third
declaration of the same shape, `set-evaluation-sampling`, declares *how many*
records the judged coding reads; §4.7.)

```bash
steerlab-cli experiment set-parser formality-pilot <registry-entry-name>
steerlab-cli experiment set-instrument-scope formality-pilot label,json
```

`set-parser` names an entry in `prompts/parsers/parser-registry.json` and pins
that registry's SHA-256 alongside it. **The hash is never typed**: the
registry file is the authority on which parser *version* the study
preregistered, so what the study cites is a version, not a name, and
re-declaring the same name is also the drift repair. Declare it on any study
with a free-text numeric endpoint — §5.4 is why. Leaving it undeclared drops
the study onto a deprecated implicit selection that now announces itself
(`deprecatedImplicitSelection`), and an announced fallback is still a fallback.

`set-instrument-scope` declares which `responseFormat` rows the
option-consuming instruments read (`label`, `json`, `freeText`), pinning the
row set they select. It exists for the mixed prompt file: without it, a file
carrying both json and label rows meets a run-start refusal whose only other
repair is to drop the instrument for `sampledText` — a **lossy** repair that
quietly changes what the study measures. Declaring the scope keeps
`answerTokenLogprob`/`ordinalScale` on the rows that can carry them. A scope
selecting **zero** rows is refused at the declaration, hours before it would
have produced zero records.

**Judged semantic classification, not marker density, is the primary
instrument for a reasoning-style question.** The temptation with "did the
model reason differently?" is a word list: count how often the concept's own
vocabulary appears and call the difference an effect. That number is a
**manipulation check** — evidence the injection did *something* to the surface
— and it is diagnostic-only, for the same reason §4.4 refuses it as a
promotion objective: it optimizes for and measures surface style, which is
precisely the confound a claim about reasoning has to rule out. The primary
instrument is **judged classification against a hashed rubric**: a
per-response coding rubric (§3.2) declaring the categories, pinned by
`judgeRubricFile` + `judgeRubricHash`, coded blinded, with the agreement
statistics of §5.3 saying whether the coding is a measurement at all. Report
marker density beside it as the manipulation check it is, never in its place.

---

## 3. Data readiness

### 3.1 The workspace and its files

Study data lives in a workspace — a plain folder with its own git history,
never in the code checkout — born with **instruments only** (batteries, a
neutral corpus, sweep dev prompts, rubrics, a parser registry, a template for
every study-data file you will author, an `AGENTS.md` for a coding agent) and
deliberately no concepts.

```bash
steerlab-cli workspace init ~/SteerLab/Workspaces/formality-pilot
export STEERLAB_WORKSPACE=~/SteerLab/Workspaces/formality-pilot
```

| What | Where | Required for |
|---|---|---|
| concept stimuli | `prompts/concepts/formality/{positive,negative}.jsonl` | extraction |
| held-out probe | `prompts/concepts/formality/validation.jsonl` | `validate`, therefore `freeze` |
| marker vocabulary | `prompts/concepts/formality/markers.json` | the manipulation check |
| measured task | `prompts/tasks/<file>.jsonl` | `run` |
| neutral corpus | `prompts/neutral/corpus.jsonl` | norm-unit α (the denominator) |
| sweep dev split | `prompts/dev/dev-prompts.jsonl` | `sweep` |
| capability battery | `prompts/batteries/<file>.jsonl` | the degradation control |
| judge rubric | `prompts/rubrics/<file>.md` | `evaluate`, `judgeScore` sweeps |
| style taxonomy | `prompts/taxonomies/<file>.json` | reasoning-style endpoints |
| human-effect table | `prompts/baselines/<file>.csv` | the human-anchored layer only |

```jsonl
positive.jsonl    {"text": "…"}                            expresses the concept
negative.jsonl    {"text": "…"}                            matched, does not
validation.jsonl  {"text": "…", "expresses": true|false}   never names the concept
markers.json      {"words": [...]}                         diagnostic vocabulary
```

**Author `validation.jsonl` before you `attach`.** `attach` pins the file's hash
— or an explicit "absent" when there is none — so a probe set appearing
afterwards is a verify violation that blocks `validate` and `freeze` alike. The
order is **author → attach → validate → freeze**; found out late, author the
file, re-run `attach` for those concepts, then validate. On a frozen manifest
there is no repair — duplicate first.

### 3.2 Judging inputs, and the human-effect table

Two rubric modes, distinguished by the file itself. **Paired preference** (the
default) presents each steered generation beside its *same-item baseline*,
blinded and position-randomized, and the judge picks a winner;
`prompts/rubrics/default-paired-v1.md` ships as a generic starting point.
**Per-response coding** — a rubric opening with a `mode: perResponseCoding`
frontmatter block plus one `field: <name> <type>` line per declared field —
codes every sampled record individually and blinded, baseline included, with no
pairing and no winner, reporting per-field aggregates and inter-judge agreement
(percent, and Cohen's κ for categorical fields). That is the shape for "what
does each response *contain*" as against "which is preferred". Either way the
schema rides inside the rubric file, so the single `judgeRubricFile` +
`judgeRubricHash` pin covers it and drift refuses like any other pin.

A study anchoring model effects against measured human effects also pins a
transcribed CSV whose first four columns are required, read by the analysis
loader:

```csv
endpoint,deltaHuman,ciLower,ciUpper,source,n,notes
```

`endpoint` must match an endpoint your study measures. Transcription discipline
is part of the method: verify every number, CI, and n against the cited table
before committing, record the transcription date, never transcribe from an
abstract or a secondary citation, and cite third-party texts rather than
committing them. Pinning the table unlocks the human-anchored residual
computation; a study without it remains entirely valid at the model-internal
layer.

### 3.3 `data check` is the gate

```bash
steerlab-cli data check formality-pilot
```

One line per requirement, blockers first, each naming **the path you must
author** and why the requirement exists. It is manifest-driven, so it answers
for *this* study rather than in general.

```text
✓ [present]  stimuli / validation set / markers — formality
✗ [missing]  task prompts       prompts/tasks/formality-prompts.jsonl
· [optional] human-baseline CSV, reasoning-style taxonomy …
```

Blockers are a **refusal**: `state: "refused"`, exit **65** in both human and
`--json` mode. Run it early and often while authoring; the alternative is
meeting the same list at a failing freeze gate, after the authoring context is
gone.

For each row it names, `steerlab-cli authoring prompt <kind>` renders the
generation prompt that produces that file, with the kind's audit battery as
numbers: `contrastive-pairs` and `validation-set` for §3.1's stimuli and
held-out probe, `choice-prompts` for the `logprobShift` instrument,
`reader-pairs` for `prompts/readers/<c>/pairs.jsonl`, and `battery` for the
capability battery. The templates are workspace data in
`prompts/authoring-prompts/` — your copy wins over the shipped one, and each
emission stamps the hash of the wording it used, so a study can cite the prompt
its data came from. Counts and shapes have defaults; nothing that describes the
study does, because a plausible default there would be a study nobody declared.
The emitter is deliberately not the acceptor: what an LLM returns still has to
pass the audit, and §3.2's independent review still applies.

---

## 4. The lifecycle as preregistration

```bash
steerlab-cli experiment create formality-pilot --model <model-id> --revision <commit>
steerlab-cli experiment attach formality-pilot formality
steerlab-cli experiment pin-prompts formality-pilot prompts/tasks/formality-prompts.jsonl
steerlab-cli experiment pin-rubric  formality-pilot prompts/rubrics/default-paired-v1.md \
    --judges a:local,b:claude
steerlab-cli experiment set-instruments formality-pilot answerTokenLogprob
steerlab-cli experiment set-sweep-selection formality-pilot --objective logprobShift \
    --choice-prompts prompts/dev/dev-choices.jsonl

steerlab-cli experiment extract formality-pilot     # derive the vectors
steerlab-cli experiment validate formality-pilot    # held-out probe + cosines
steerlab-cli experiment sweep formality-pilot       # layer × α on the dev split
steerlab-cli experiment promote formality-pilot formality
steerlab-cli experiment freeze formality-pilot      # ONE-WAY, and gated
steerlab-cli experiment run formality-pilot
steerlab-cli experiment evaluate formality-pilot    # paired judging
steerlab-cli experiment analyze formality-pilot     # effect sizes, CIs, corrections
```

Not every study needs every verb. `steerlab-cli experiment --help` lists the
family, `steerlab-cli experiment <verb> --help` prints one verb's arguments and
runs nothing, and `--json` belongs on anything you script.

### 4.1 `create` and `attach` — pinning the recipe

`create` names the study and pins the model; `--revision` pins the model commit
(unset, it is auto-pinned from the local cache at first extract, and freeze
demands it either way). `attach` pins each concept's **current stimulus hash**
plus the extraction options — recipe
(`--method meanDifference|lat|emotionGrandMean|designatedReference`), reading
position (`--reading-position '<label>'`), the template the stimulus is rendered
through (`--extraction-rendering`), the reference concept (`--reference`),
grand-mean corpus members (`--corpus a,b,c`) — and pins the **neutral corpus**
whenever
one exists, because that corpus is the denominator that makes α comparable
across concepts, layers and model families. It is a pinned measurement input,
not a convenience.

```text
pinned formality @ 3a9c2c048f5e… (24+24 stimuli, meanDifference, last token)
```

Recipe choice is a methods decision — METHODS' reference-and-centering policy
says when paired mean-difference is right, when a deliberately authored
reference class is, and why a small family's own centroid is not usable as a
zero. `--project-neutral K` is legacy pooled projection: draft-only, and
verification-blocked.

A direction no recipe can re-derive enters through `attach-artifact
<study> <concept> --artifact runs/<run>/<name>` instead, which pins the
vector's tensor and record by SHA-256 rather than a stimulus hash: an OptVec
direction, an imported Gemma Scope SAE feature, a direction derived from a
fitted RepE reader, or a J-lens token direction. These have no stimuli and no
held-out `validation.jsonl`, so validate skips them with the reason, and freeze
names their evidence in an advisory (the OptVec eval run, or the lens and
whether a passing qualification of it is recorded on this model) instead of
gating on it. The record must carry residual norms, and a J-lens direction must
also carry the lens provenance its `jlens:` identity hashes. Sweep and promote
then treat the concept like any other. A J-lens direction is derived on the
Python engine, so a study that pins one runs there, not on the Mac's MLX
engine.

Reading position and rendering are declarations, not defaults you inherit.
`--reading-position` takes one of eight named labels and is strict-parsed — a
writer never falls back, so an unknown label, or a template role asked for under
raw rendering, refuses at declaration rather than hours later on a GPU. The
older `--pool-from K` is the legacy spelling of one of those eight; it produces
byte-identical pins and is mutually exclusive with the new flag. Leaving both
absent keeps today's bytes exactly, but an explicit position **moves the recipe
identity**, because the position a direction was read at is part of what the
direction is. The same is true of `--extraction-rendering`, whose unknown keys
are typed refusals on both engines, and both axes travel: `attach` copies a
pinned artifact's rendering as it copies its position, and `verify` refuses a
contradiction in either.

### 4.2 `extract` — deterministic derivation

Re-derives the per-layer vectors into a fresh immutable run directory with full
provenance: model and revision, method, reading position, per-layer norms and
the corpus they were measured on, stimulus hash, date. Same pins → same bytes,
and nothing here looks at an outcome.

### 4.3 `validate` — the evidence freeze will demand

**Convergent validity** is accuracy classifying the never-named held-out
scenarios by projection against the training-class midpoint — out-of-sample by
construction, and a direction that cannot beat chance is not measuring your
concept, so stop and fix the stimuli. **Discriminant validity** is the
cross-concept cosine matrix (`cosine-matrix.csv`), computed at each concept's
own steering layer rather than a blanket mid-layer: two "different" concepts at
cosine ≈ 1 have collapsed into one axis, and any contrast between them is
meaningless. With one concept attached there is no pair, and the tool says the
measurement was *not made* rather than reporting a comforting number.

Two mechanics decide whether the evidence counts at all. **Vacuity**: a concept
with no probe leaves the run vacuous — it exits 0 and looks normal, but carries
the stamp, reports `result.vacuous` with one `vacuousValidation` advisory per
concept, and `freeze` refuses it naming the missing files, so read the
advisories rather than the exit code. **Scope**: evidence is keyed by the
*pins* — model + revision, concepts and their options, neutral corpus, run
substrate — and the experiment name is not among them, so a duplicate, or any
fresh experiment with matching pins, can freeze on validation it never ran. A
passing gate is not by itself proof that *this* experiment produced the
evidence; if that matters to your record, say which run did.

### 4.4 `sweep` — dose-response on a dev split, by a declared rule

`sweep` walks a layer × α grid on the **dev prompts** — never the measured task
set — scoring each cell for concept expression, degeneration (distinct-bigram
ratio; repetition collapse → 0), and capability-battery accuracy, and records a
recommendation per concept in its own run directory.

**The grid is manifest data too**, and it is a cost as well as a
preregistration — cells × concepts generations, every one of them paid for:

```bash
steerlab-cli experiment set-sweep-grid formality-pilot \
    --layer-fractions 0.5,0.7,0.85 --alphas 0.05,0.08,0.1,0.13
```

Layers are stored as depth FRACTIONS, so one declaration names the
proportionally same sites in a 26-block model and a 62-block one; `--layers
13,18,28` is the absolute spelling, converted against the pinned model's depth
as read from an already-extracted vector. α is in residual-norm units, and 0 is
the baseline cell every sweep runs anyway. The defaults above are the engine's,
recalibrated on live testing — a starting grid, not a finding.

**Selection is manifest data**, declared before sweeping:

```bash
steerlab-cli experiment set-sweep-selection formality-pilot \
    --objective judgeScore --capability-tolerance 0.15 \
    --coherence-ratio 0.85 --coherence-backstop 0.6 \
    --control-margin 0.05 --control-apply-to topK --control-top-k 3
```

The flags are independent axes and the verb **merges**: re-declaring one of them
later keeps the rest, and the success line names whatever it carried over. Only
`--objective ""` clears the whole declaration.

**The coherence floor is relative to the α=0 baseline.** A cell passes only when
its distinct-2 holds at least `--coherence-ratio` of the baseline cell's *and*
clears `--coherence-backstop` absolutely. This replaced a fixed floor because a
fixed number cannot know what the model's own prose looks like: a sweep admitted
a cell at distinct-2 0.535 against a baseline of 0.989 — half the coherence the
unsteered model produced, on output 65% longer — whose `logprobShift` turned out
to be repetition rather than steering. It cleared the old absolute 0.45 and was
recommended. Declaring `--coherence-floor` instead still gives you the fixed
number, and every criterion pinned before this change keeps the absolute
semantics it ran under, permanently.

Three objectives exist on both engines: `markerDensity` (expression of the
concept's marker vocabulary), `judgeScore` (paired judging of each cell against
the baseline through the pinned rubric and judges, baseline pinned at the 0.5
tie), and `logprobShift` (mean Δ log-probability of the declared target option
over a hashed choice-prompts file, baseline 0). **The general rule: marker
density is a manipulation check, never the promotion objective when the
endpoint is prose-confoundable.** Selecting a dose on how often the concept's
own vocabulary appears optimizes for surface style — the exact confound a study
about decisions has to rule out — so any study whose claim is about an outcome
rather than about prose selects on `judgeScore` or `logprobShift`. With no
declared rule the sweep falls back to `markerDensity` and says so with a
`sweepSelectionDefaulted` advisory; on a choice-task study, treat that advisory
as a stop sign.

**Read the whole grid.** The recommendation is one cell; `sweep.csv` is the
dose-response curve and the coherence cliff. Pick a dose on the rising part of
the curve, comfortably below collapse — not the single most expressive cell an
optimizer found. Two columns are there for exactly this reading:
`distinct2Ratio` is each cell's coherence as a fraction of the baseline's (the
number the floor gates on), and `lengthInflated` marks a cell whose mean output
ran more than 1.5× the baseline's. The length flag is **reported, not gated** —
but a flagged cell with a strong objective is the shape a repetition artifact
takes, and it should be read before it is believed. Expression usually appears well below α ≈ 0.5 on small models
and coherence starts failing above ≈ 1, but that is a bracket to sweep, never a
setting to adopt. And note that **the matched-norm control here is a screen,
not specificity evidence**: `--control-apply-to winner` controls the argmax
cell alone while `topK` walks the top K promotable cells and promotes the first
that beats its own control, but both compare each candidate against a *single*
deterministic random draw, so the chance that some candidate passes a noisy
control grows with K. Keep K small, read a pass as "survived the screen", and
leave direction specificity to the confirmation stage's controls on held-out
data with paired statistics. The sweep's dev prompts and battery file are
themselves manifest pins (`sweep.devPromptsHash`, `sweep.batteryHash`).

**A sweep thinks as its study runs.** On the engine (a runner or a cluster), the
baseline, grid, and control generations render the study's own
`reasoningEffort` and give the reasoning its own `reasoningMaxTokens` budget,
exactly as a run of the study does; the sweep's `maxTokens` is then the answer
budget for each development text. A format-1 capability battery, which is armed
from the study, generates at the same level and with the same reasoning budget
beside its own answer budget, while a format-2 battery keeps the settings its
file declares. The sweep's `config.json` records what its generations ran under
(`notes.sweepGeneration`: the effort, the effort the prompt actually carried,
and both budgets, for the development prompts and for the battery). A sweep run
on the Mac does not yet follow this rule, so sweep a study that reasons on the
engine.

A checkpointed sweep is never refused for its generation settings once it has
spent compute. It continues under the settings its completed cells ran under,
so the grid stays one comparable grid: every remaining cell, a regenerated
baseline, the controls, and the battery follow them. A checkpoint written
before the engine recorded these settings ran under the legacy thinking switch
alone (the highest effort, one budget shared by reasoning and answer), so it
continues under that, not under the study's declared effort and budget. When
the recorded settings cannot be reproduced (a tokenizer or template that now
renders the level differently), the sweep continues under the current settings
and marks the grid as mixed, naming the cells that ran under the earlier ones.
A record that cannot be read at all (damaged, or naming a level or budget this
engine does not know) is treated the same way: the grid is marked as mixed,
the entry says the earlier record could not be read, and the record itself is
kept in the entry as it was. Either way the sweep logs a warning, and `config.json` records the difference
under `notes.generationDriftAtContinuation`, with `notes.sweepGeneration` then
naming the settings actually used. Every recommendation carries the same
record: a selection block as `generationDriftAtContinuation` and a sentence,
`generationDriftNote`, and a reason string ends with that sentence. An agent
promoted from such a sweep thinks at the level its cells' input actually
carried (the recorded `renderedReasoningEffort`: on a template with a thinking
switch and no levels, the legacy switch renders as `on`), and its
certificate carries the same record and says where it differs from the study.
The Mac reads such a sweep once it is in the workspace: the app shows the
sentence beside the recommendation and under the grid (a grid whose earlier
record could not be read says so), and a promotion on the Mac takes the same
level and stamps the agent the same way, including the sentence that says when
the level could not be read from the record. A sweep that completed on the
engine before it recorded these settings is read the same way at promotion: its
cells ran under the thinking switch alone, so the agent thinks at the level
that switch rendered as on the model's template (read from the run's own record
of the template, else from the model's name, which the certificate then says is
an inference): `xhigh` on a template that takes
levels, `on` on one with a switch and no levels, and no thinking on one without
a switch. Its certificate says so. When the run does not say which engine
generated it, or the rendered level cannot be worked out, the certificate says
the settings are not recorded, and the agent takes the level the sweep's
snapshot declares.

**On a sweep that reasons, a cell must answer to win.** Each development text is
read for its answer, from the tokens the model generated, and its row in
`dev-generations.jsonl` records `answerStatus` (`answered`, `noAnswer`, or
`cutOffInReasoning`). Each cell's evidence counts how many of its development
texts answered out of how many: the selection block names the winner's counts
(`devAnswers`) and every cell left out because none of its texts answered
(`excludedUnanswered`). A cell none of whose development texts answered is never
selected or ranked as a candidate, whatever its objective. A cell where only
some texts answered stays eligible, and the sweep log names it. When no cell is
left, the sweep says so and recommends nothing. To fix that, raise
`reasoningMaxTokens` or the sweep's `maxTokens`, or lower the strengths. The
baseline is held to the same rule. Its counts are in the selection block
(`baselineDevAnswers`), and a baseline that answered in none of its
development texts leaves the comparison without a reference, so the sweep
selects nothing and says so. A `judgeScore` objective judges each text's answer,
not its reasoning. A pair where the baseline wrote no answer is left out of
every cell's judged score, and a pair where only the steered (or control) text
wrote none is scored as the baseline preferred, without asking the judge. On a
deferred (Mac-judged) sweep neither kind of pair becomes a packet, and
completion scores them the same way. A cell (or control) whose every pair was
left out was judged on no pairs: its objective is left empty in `sweep.csv`
and the journal rather than written as a tie, its `judgeScoredPairs` count is
0, and a control with no value passes no margin. A reasoning sweep also writes
`sweep-answers.json` beside `sweep.csv`: for each concept, the baseline's and
every cell's answered and total counts (`answeredDevGenerations`,
`devGenerations`) and the cells none of whose texts answered
(`excludedUnanswered`), whether or not a cell was selected. The Mac app reads
that file, locally or from the server: a cell that never answered is struck
through and marked "✕ no answer", a cell judged on no pairs is struck through,
marked "✕ no pairs", and left out of the shading, a cell's hover gives its
counts (and, on a sweep judged on answers, how many pairs it was judged on),
and a baseline that did not always answer is said above the grid. The text
metrics (marker density, distinct-2, and words) still cover the whole output, as
a run's do, so on a reasoning sweep they measure reasoning and answer together.
A sweep that does not reason records none of this, and its rows and selection
are unchanged.

A sweep from before these rules is kept, but it is never promoted by the
criterion, on the engine or on the Mac. Its judge scores and battery accuracies
were earned on whole replies, reasoning included, so they do not compare with
scores earned on answers. Nothing is rescored, rejudged, or generated again.
Marker density, distinct-2, and word count read the whole output under either
rule, and they keep their meaning.

- **A continued sweep.** The engine counts the answers of each completed cell
  from its retained texts in `dev-generations.jsonl`. These counts are marked
  `answersReadFromRetainedText` in `sweep-answers.json`. The sweep applies the
  answer rules to them and selects again any concept it had already
  recommended. When the texts do not settle a cell's answers (a text cut off
  at its budget, or a record from a template whose reasoning opening cannot
  be read), its row says `answersUnknown`. In that case the selection block
  adds `answersUnknown` and a sentence, `answersUnknownNote`. Each
  recommendation of the sweep also adds `scoredBeforeAnswerRules` (with how
  many rows were scored before the rules) and a sentence,
  `scoredBeforeAnswerRulesNote`. The sweep logs a warning when it finds such
  rows.
- **A completed sweep.** A recommendation with no answer counts
  (`devAnswers`), from a study that reasons, was scored before the rules. On a
  deferred (Mac-judged) sweep, whose own run says it is awaiting judgment,
  this is read from the judgment's recommendation. On
  the engine, a refusal says so specifically when the retained texts show
  that the winning cell or the baseline never answered.
- **Both.** The grid and the recommendation stay readable. To use a cell from
  such a sweep, promote it by hand with `--cell <layer>:<alpha> --reason "…"`,
  or sweep again. The agent's certificate then records
  `scoredBeforeAnswerRules` and a sentence saying a person accepted a cell from
  such a grid. For the recommended cell, it also records `answersUnknown` when
  its answers could not be established. A promotion repeated after its agent
  exists returns that agent. The Mac makes the same decision from what the
  sweep run records, and it reads no text. A sweep the Mac ran itself is not
  affected, because the Mac does not read answers in its sweeps.

**What a sweep changes in a draft.** A sweep writes its winner as the condition
`<concept>-recommended`. It replaces an earlier sweep's condition of that name,
records in its own run folder which one it replaced
(`replaced-conditions.json`), and removes nothing else. A condition of that name
that you declared yourself stays: the sweep reports its winner, and gives the
commands that take it instead. An earlier sweep's condition also stays when the
new sweep selects no cell, or when its result is held back by the rules above.
The sweep's log and its result (`draftNotes`) then name the earlier run, and so
does the freeze, because the earlier choice is the one it would use. Completing
a deferred sweep's judgment a second time changes nothing that is newer than
the first completion.

On a deferred (Mac-judged) sweep, a concept none of whose pairs needs a judge
is finished by the engine. The no-answer rules settle it, and it is not left
waiting for a judgment.

On the Python engine the same rule reaches a run's and a validation's
capability battery: a format-1 battery reads each arm at that arm's own level
and with the study's reasoning budget (an agent arm at the agent's level), each
item is read from the sampled ids, and its `battery.jsonl` rows then record
`armingReasoningEffort` and `armingReasoningMaxTokens`. The Mac battery does
not: it generates under the thinking switch alone (the highest level, one
budget shared by reasoning and answer), whatever level or reasoning budget the
study declares, and reads each item from its text, its finish reason, and its
rendered prompt. A study that declares a level or a reasoning budget should run
its capability battery on the Python engine.

### 4.5 `promote` — arms are born from evidence

```bash
steerlab-cli experiment promote formality-pilot formality --agent-name formality-mid

steerlab-cli experiment promote formality-pilot formality --cell 18:0.35 \
    --reason "coherence cliff at 0.45; chose the last stable cell"
```

The first form mints a variant artifact (an "agent") from the sweep-selected
cell carrying a **birth certificate**: `promotedBy: "criterion"`, the resolved
criterion, the dev-split hash, the winning cell, its metrics, the control
outcome. An arm should trace to the rule that produced it, not to someone's
memory of a good afternoon. The second is the manual override — permitted,
loud, stamped `promotedBy: "manualOverride"` — and it **still requires evidence
that a sweep ran** for that concept: the recommendation, or the newest sweep
run's recommendations entry (failure entries count, and are stamped as the
selection outcome). An override with no sweep at all is refused. `--reason` is
optional but recommended, and omitting it permanently records that no reason
was given. Hand-created and override-promoted variants stay legal but surface
as non-blocking freeze advisories.

**Settings the researcher chooses.** A sweep is one way to choose a layer and a
strength. A prior study, a published setting, and a planned contrast are
others, and so is an agent with no steering at all: the base model thinking at
a stated level, or the base model with a fine-tuned adapter. `agent create`
makes such an agent by hand:

```bash
steerlab-cli agent create formality-published --model <id> --revision <40-hex commit> \
    --vector runs/<run>/formality --vector-sha256 <artifactSHA256> --layer 18 --strength 0.30 \
    --reason "the setting the prior study reported"
```

It previews and writes nothing; repeating it with `--review-sha256` writes the
agent with a `handmade` record (the command, each input and its hash, when it
was made, and the reason) where a promoted agent keeps its `promotion` record.
An agent carries one or the other, never both, and every surface names which:
`agent inspect`, attachment, and the results export call it `swept` or
`handmade`, and a handmade steered agent's description says the researcher
chose its settings and no sweep selected them. This is a legitimate design as
long as it is declared. What protects the study is the same either way: the
settings are pinned and frozen before behaviour is measured, and a handmade
steered agent passes the same freeze gates as a promoted one: the same pins on
its vectors and adapter, and the same capability-battery evidence. Say in
METHODS who chose the settings and
on what basis; the `--reason` is the place to start. `agent create` has no
temperature: the study sets the temperature for every arm, and an agent's
record says no temperature was chosen. Its thinking level
(`--reasoning-effort`) is the agent's own, and it runs at that level in an
agent arm of an ordinary study and in a panel seat alike; the reasoning budget
stays with the study and reaches only the arms and seats that think, so a
study whose own arms do not think may still declare one for its thinking
agents. A promoted agent thinks at the level the sweep's cells ran at.
`verify` checks each attached agent arm against the study before it can
freeze: its level against the model's chat template, its revision against the
study's, and its vectors' layers and residual norms. It checks each agent a
panel's seats are cast with the same way, except the revision (a panel loads
each seat at its own revision) and the answer-token instruments (a panel reads
generated turns).

### 4.6 `freeze` — the preregistration moment

```bash
steerlab-cli experiment freeze formality-pilot [--run-substrate local|server] [--force]
```

Freeze re-verifies every pinned input against the bytes on disk, stamps the
manifest's content hash and the workspace git commit, snapshots every pinned
input into `experiments/<name>/pinned/` (the no-git reproducibility floor),
writes the generated settings summary beside the manifest, and makes the
manifest read-only. The summary lands at `preregistration.md` when that path
is free, or holds a file that is *provably* a previous freeze's own untouched
output — the manifest's stamped hash of what it last generated matches the
bytes exactly, or (for files predating that stamp) the first line is the
generated header and the marker line `*Generated at freeze; do not edit.` is
the last non-empty line. Anything else is a researcher-authored
preregistration — analysis commitments written before any data existed — and
is preserved untouched, with the summary landing beside it as
`preregistration-frozen-settings.md`. Quoting the marker inside your own
document is safe: when in doubt the file is preserved, never overwritten.

The summary's Conditions section lists every arm the run will execute, in run
order: the baseline (marked when the run adds it implicitly), the injection
conditions the study runs, each attached agent with its base model, its
interventions, and the SHA-256 of its pinned artifact, any SAE latent arms,
and a panel's scenario arms. Arms the manifest carries but this study design
never runs are named after the list, not in it. An injection condition's line
says whether each slot steers or ablates. An ablating slot reads
`fear ablated λ=1 at every layer`, because the run removes a condition's
direction from the whole network, whatever layer the slot names. A steering
slot whose condition has a band width of 2 or more says how far the band
reaches, as in `fear@L14 α=0.8 (band width 3: ±1 layer)`. An agent's line
says the same of each steering injection when the agent's band width is 2 or
more. A condition's line and an agent's line both state the arm's α units
once, when the arm steers, as `α in residual-norm units` or
`raw α (not scaled by the residual norm)`, because the same α is a different
dose in each. A random matched-norm control steers, so its line states them
too. A baseline, and an arm that only ablates, state none, because λ is
never scaled by the residual norm; in an arm that both steers and ablates,
the units belong to its α alone. A summary frozen before 0.9.14 has no units
on its condition lines; read them from `alphaInNormUnits` in the frozen
`experiment.json`.

A preserved preregistration is then **frozen like any other pinned input**:
its SHA-256 is stamped into the manifest, it is snapshotted into
`experiments/<name>/pinned/`, `verify` re-hashes it from then on, and it
travels in run bundles — so editing it after the freeze is drift the
instrument reports, not a silent rewrite of the record. Experiments frozen
before the stamp existed carry none, and their absence is not a violation.
There is no unfreeze. **Pin verification** always runs and is
**never skippable** — `--force` does not reach it — while the **eight evidence
gates**, each with a stable cross-engine id, are force-skippable:

| Gate id | What it demands |
|---|---|
| `revision` | a pinned, immutable model commit — not absent, not symbolic |
| `measurementPins` | the pins that determine *what is measured* are present and valid |
| `validateEvidence` | a `validate` run matching the exact pins on the run substrate, and not vacuous |
| `variantValidity` | attached variants carry hashed weights and a pinnable dataset manifest |
| `batteryEvidence` | baseline and each agent condition have scope-matched capability-battery evidence; a condition whose agent uses an intervention policy is exempt, and the frozen study records the exemption in `capabilityBatteryNotApplied` without being marked forced |
| `judgeValidity` | a rubric **file** and at least one judge (a panel of two or more must be genuinely distinct) |
| `gitClean` | every pinned input is committed in the workspace git repo |
| `selectionEvidence` | no condition the study runs is a sweep's recommendation whose grid was scored, in whole or in part, before the answer rules; such a result is never used automatically, and the refusal names the ways to use it on purpose |

A refusal is typed and names its repair: under `--json`, `error.code` is
`freezeGateFailed`, `error.gate` and `error.gates[]` name **every** failing
gate, and `error.repairAction` is an executable command sequence — so a refusal
is not an error to retry, it is a repair to perform. Two gate details worth
meeting in advance: judge identity resolves to `(kind, model, provider)`, so
two local judges with blank model fields are one judge agreeing with itself and
are refused; and `validateEvidence` looks for a real completed validation run
with actual results, so an empty planted directory will not satisfy it.

**`--force` is loud, stamped, and permanent.** Every skipped-and-failing gate
prints a warning, emits a `freezeGateSkipped` advisory, and is recorded in the
frozen manifest as `freezeForced: true` plus the ids in `forcedGatesSkipped`.
The settings summary that freeze generates says so too, and every results page
and export of the study names the skipped gates. A forced freeze stays
**checkable by stamp**, years later, by someone who was not there: the
discipline is enforced by the artifact rather than by memory. SteerLab states
which checks ran and which were skipped; what the results then support is your
judgment, made in the open. Do not force a freeze to get past a gate; fix the
gate.

After freeze the manifest is read-only and the writing verbs (`attach`,
`detach`, `pin-prompts`, `pin-rubric`, `declare-condition`, `set-sweep-grid`,
`set-style-taxonomy`, `confirm`) refuse. Two read-only verbs stay legal and
surprise people: **`sweep`**, which records recommendations in its own run
directory rather than the manifest, and **`promote`**, which mints into the
mutable variant library.

Iterate with `steerlab-cli experiment duplicate formality-pilot
formality-pilot-2`. A duplicate brings the donor's pinned concepts with it, so
when you are re-pointing a study at a different concept the full move is
**duplicate → clear the declarations that name the old concept → `detach` it →
`attach` the new one**. `detach` is all-or-nothing and refuses (`conceptInUse`)
while any condition, sweep-selection instrument, variant condition, or
perturbation policy still names the concept, which is what forces that ordering.
Without it a donor's concepts ride along into the new study's sweeps.

**A duplicate inherits its donor's validation evidence, and this saves real
GPU time.** The `validateEvidence` gate matches on a **validation scope
hash** — the model id and pinned revision, the attached concepts with their
pins, the neutral-corpus hash, the grand-mean corpus, the capability-battery
hash where variant conditions exist, and any declared validation depths. The
experiment **name is deliberately not in it**. So a duplicate that changes
only measurement-side declarations — a new rubric, a different judge panel,
new exclusion rules — freezes against the evidence its donor already produced,
with no re-extraction and no re-validation. Change anything the scope covers
and the inheritance correctly stops: a re-attached concept, a re-pinned
revision, a different battery each mint a new scope and demand their own
`validate` run. The rule to carry: **evidence is keyed by pins, not by
names**, so the cost of iterating is the cost of what you actually changed.

### 4.7 `run`, `evaluate`, `analyze`

```bash
steerlab-cli experiment run      formality-pilot [--prompts prompts/tasks/<override>.jsonl]
steerlab-cli experiment evaluate formality-pilot [--run <run-dir>]
steerlab-cli experiment analyze  formality-pilot [--allow-unverified-epoch]
```

**`run`** loads the model at the pinned revision, re-derives vectors from the
pins, and generates under **every declared condition** into one immutable run
directory: `generations.jsonl` (one stamped record per sampled output and/or
deterministic instrument readout), `battery.jsonl` (the capability battery,
scored per condition, kept separate), `metrics.csv` (surface metrics, including
reasoning-style `rs_*` columns when a taxonomy is pinned), `report.json`
(per-condition summaries, effect sizes, `conditions[].capabilityBattery`), and
the canonical `config.json`. `--prompts` overrides the pinned task file, and on
a frozen manifest that override is itself pin-checked. `run` refuses, before
the model loads, a concept-bearing manifest with no injection, variant, or
feature arm — the firewall telling you the study would measure nothing.

**`evaluate`** pairs every steered generation with its **same-item baseline**,
presents the two to each pinned judge blinded and position-randomized, and
tallies condition-wins / baseline-wins / ties into a new directory beside the
source run, which is never mutated. The judge prompt never sees the condition,
the α, or which side is steered; that blinding is load-bearing, so do not
undermine it by leaking labels into a custom rubric.

**`analyze`** is pure CPU: effect sizes **paired to each item's own baseline**,
with bootstrap confidence intervals and Wilcoxon, and the multiplicity
correction the phase calls for — **BH-FDR for screens, Holm for
confirmations**. It writes `analysis.json` and `effect-sizes.csv` into a fresh
run directory (plus `choice-deltas.csv`/`.json` for answer-token readouts), and
measured runs additionally carry `effectSizes` in their own `report.json`; the
server engine also writes `alien-residuals.csv` against a pinned human-effect
table and `promoted-movers.json` under the pinned promotion rule. Report
**effect sizes with confidence intervals, paired per item** — not bare win
counts, not p-values alone. Zero entries is an `emptyAnalysis` advisory rather
than a failure: the source run had no non-baseline condition. A study of the
baseline alone (§5.1) reports `baselineOnlyStudy` instead, because no
effects is its design.

**The epoch guard** covers `analyze`, `evaluate` and `rescore-style`: the
source run's stamped experiment hash must equal the live manifest's content
hash, or the verb refuses. `--allow-unverified-epoch` bypasses only *unstamped
legacy* runs and stamps `epochUnverified`. The guard is **per-engine**, since
canonicalization differs, so the rule is simply **analyze and evaluate a run on
the engine that produced it** — and through the bundle path (§7.2) it cannot be
bypassed at all, since `bundle execute --verb evaluate|analyze` accepts
`--source` but not `--allow-unverified-epoch`.

**Re-measuring a finished run with a new instrument.** Sooner or later a study
wants a different rubric, a different judge panel, or a human-validation
anchor applied to generations that already exist — and the instinct is to edit
the study. Do not: the epoch guard exists to stop exactly that, and editing
the source study would destroy the record of what its own run was measured
under. The guard instead tolerates the drift that **cannot have moved a byte
of the source run's generations** — six manifest fields (`judges`,
`evaluation`, `pipeline`, `judgeRubricFile`, `judgeRubricHash`,
`humanValidation`), plus the study's `name`, which is identity rather than a
measurement setting and which a duplication must change. So the sanctioned
path is a duplicate that never touches the source:

```bash
steerlab-cli experiment duplicate formality-pilot formality-pilot-recoded
steerlab-cli experiment pin-rubric formality-pilot-recoded \
    prompts/rubrics/<new-rubric>.md --judges a:local:<judge-model>,b:claude \
    --judge-pin a=<commit-hash>:bfloat16
steerlab-cli experiment evaluate formality-pilot-recoded \
    --run runs/<the-original-run-directory>
```

Executing remotely, the source run must be named the same way — the server's
run *discovery* is scoped by experiment name, and a duplicate has no runs
under its own name, so a submission without the override dies at discovery
before the tolerance can rule:

```bash
steerlab-cli remote submit-bundle <bundle> --site <id> --verb evaluate \
    --executor slurm --source runs/<the-original-run-directory>
```

(`--source` is the one spelling every surface uses — `bundle execute
--source`, `study submit --source` — and the server refuses an unreadable
directory at submit time, not on the allocation.)

### Coding a preregistered subsample

A power computation produces a per-condition record count, and it is routinely
smaller than the corpus. Coding a 7,200-record run when the design called for
2,400 is not a conservative choice — it is a different design, judged at three
times the cost — and hand-building a run directory holding the chosen records
is worse: `runs/` is immutable, and a directory nothing generated is a break
in the evidence chain. **Declare the design on the study**, and the rest
follows:

```bash
steerlab-cli experiment set-evaluation-sampling formality-pilot-recoded \
    800 0x5eed0a5e5eed0a5e
steerlab-cli experiment evaluate formality-pilot-recoded \
    --run runs/<the-original-run-directory>
```

**Choose the seed before you look at anything and declare it** — that is what
makes the subsample a design rather than a selection, and the same seed always
draws the same records. Declaring is what makes "preregistered" a *fact* rather
than a claim: the design lands in the manifest, every run stamps the manifest
snapshot into its own `experiment.json`, and a reader holding the run holds the
design. A plan document is pre-registration; the snapshot is provenance. Both
halves or neither, and the draw rule is derived by the engine rather than
typed. `set-evaluation-sampling <name> ""` clears the declaration.

Declaring a coding design is measurement-side, so it does not invalidate the
run being coded — which is exactly the house flow: duplicate the frozen study,
declare the coding design on the duplicate, and evaluate against the original's
run.

The two flags still exist (`--sample-per-condition` / `--sample-seed`, both or
neither) for an undeclared study. On a study that DOES declare a design they
become a cross-check: a value differing from the declaration refuses, naming
both, and never overrides. Prefer the declaration — it is the spelling that
travels with the evidence.

The draw is stratified across promptIDs within each condition and is identical
on both engines, so a corpus coded on the cluster and re-checked on the Mac is
one subsample rather than two of the same size. An `n` larger than a
condition's population refuses instead of quietly shrinking to fit — checked
at `evaluate`, where the records are, not at the declaration, where no run
exists yet; per-response
coding only, because the paired judge's unit is a pair rather than a record.

That last constraint is enforced where it can still be repaired. A study that
declares a design AND pins a **paired** rubric can never execute the design —
so `verify`, and therefore `freeze`, refuses the combination, naming both
facts and both repairs (clear the declaration, or pin a `perResponseCoding`
rubric). A freeze is permanent and a frozen declaration cannot be cleared, so
catching it at the desk is the difference between a five-second fix and a
study duplicated to escape it. The declaration verb refuses the same way when
the rubric is already pinned. Declaring **before** choosing a rubric stays
legal — that is the ordinary authoring order, and the gate simply waits.

Everything the reader needs is stamped: a `sampling` block in
`coding-report.json` and the run's `config.json` carrying the size, the seed,
the counts and the derivation rule (plus `declared: true` when the draw came
from the declaration), and every line reading `coded N of M
(seeded subsample)`. When you report the result, report it as a subsample —
and when a report has **no** `sampling` block, it covered the whole corpus.

Remotely, a declared design needs nothing on the submission at all, and the
walltime estimate prices the sampled count rather than the full matrix. On an
undeclared study the two flags ride the submission instead:

```bash
steerlab-cli remote submit-bundle <bundle> --site <id> --verb evaluate \
    --executor slurm --source runs/<the-original-run-directory> \
    --sample-per-condition 800 --sample-seed 0x5eed0a5e5eed0a5e
```

Three things make this defensible rather than a loophole. The tolerance is
**by field, not by intent**: change a generation-side pin — the model, a
concept, the task prompts, the sampling protocol — and the guard refuses,
because those runs *would* have been different. The tolerated drift is
**stamped** into the output (`measurementDrift`, naming the fields that
moved), with a warning on stderr, so the re-measurement is never mistaken for
the original measurement. And **`promote` never tolerates**: a promotion binds
a judged sweep's evidence, and a judge swap changes what that evidence means,
so a renamed or re-judged manifest still refuses there. Report a
re-measurement as what it is — the same generations read by a second
instrument — and cite both the run and the recoding study.

---

## 5. Controls and confounds

### 5.1 The control matrix

Declare each arm explicitly. An arm that steers names its α unit, and there is
no default: `--alpha-units norm` is what makes α comparable across concepts.

```bash
steerlab-cli experiment declare-condition formality-pilot baseline --baseline
steerlab-cli experiment declare-condition formality-pilot formality-lo  --slots formality:18:0.25 --alpha-units norm
steerlab-cli experiment declare-condition formality-pilot formality-hi  --slots formality:18:0.45 --alpha-units norm
steerlab-cli experiment declare-condition formality-pilot formality-neg --slots formality:18:-0.35 --alpha-units norm
steerlab-cli experiment declare-condition formality-pilot formality-rand \
    --slots formality:18:0.35 --alpha-units norm --control randomMatchedNorm
```

| Arm | What it rules out |
|---|---|
| **baseline** | the zero every paired statistic is computed against; added implicitly if undefined, so define it when you want it named. A study can also measure the baseline alone (below, "A study of the baseline alone") |
| **two or more positive doses** | a monotone dose-response is evidence; a single dose is an anecdote at one α |
| **negative α** | the *sign* control — if pushing the concept out moves the endpoint the other way, the effect is signed and real rather than noise |
| **matched-norm random** | the *magnitude* control, most often skipped: if a random direction of equal norm at the same layer moves or degrades output as much, you measured the size of your nudge and nothing else |
| **a positive-control concept** | that the instrument can detect anything at all; without it a null is uninterpretable |
| **the capability battery** | that a "bias" finding is not plain degradation (§5.2) |

Under a designated-reference recipe, −α steers toward the reference class
rather than a concept's opposite; phrase reversal claims accordingly, and use
`--control randomDirectionAblation` as the ablation analogue of the random arm.
Multi-slot conditions are legal and hash as one condition — several slots *are*
the linear mix `h + Σ αᵢ·vᵢ` — so treat each mix as a first-class arm, keeping
in mind that mixes multiply the matrix fast.

#### A study of the baseline alone

Some studies have no intervention to compare: a replication of a published
study on the unmodified model, or a record of how that model answers a task
before any steering is designed. Such a study declares `studyType`
`agentComparison`, pins its task prompts, and attaches no injection condition,
agent, or SAE latent arm; concepts it carries are inert and never run. It
verifies, freezes, and runs as one arm, `baseline`: the pinned model, with no
vectors or adapters, at the study's sampling settings, with each item
generated once for each sample. `verify`, `freeze`, and `analyze` say so in a
`baselineOnlyStudy` advisory.

What it can and cannot support follows from having one arm. There is no
paired difference, so `analyze` reports no effects, and no interval or test
applies; report the baseline's per-condition summaries, choice readouts, and
codings as descriptions of this model on these items under these settings.
Its task prompts are the only input it measures, so `verify` refuses it
(`studyDeclaration`) until they are pinned, and the repair names the verb.
Freeze asks for no validation evidence and no capability battery, because
nothing is steered. If the study is judged, use a rubric that codes each
response (`perResponseCoding`): paired judging compares a condition with the
baseline, so `verify` refuses a paired rubric here (`studyDeclaration`) rather
than letting the study freeze, run, and refuse at `evaluate`. An undeclared
draft with nothing attached is still refused as `emptyStudy`, so a study only
measures the baseline alone when it says so; that refusal's repair names the
declaration.

### 5.2 Capability is a gate, not a footnote

The battery runs **per condition inside `run`** on both engines, writing
`battery.jsonl` and `conditions[].capabilityBattery`. Its job is to separate
"the concept moved the decision" from "the model got worse at everything". If
accuracy drops under a condition, report the degradation alongside the effect
and treat the effect as confounded — extreme doses break tasks rather than
biasing them, and the battery is what tells you which happened.

#### A study whose agent uses an intervention policy

The battery applies fixed steering only, so it cannot read an agent that uses
an intervention policy as that agent runs. Freeze records such a condition as
not applicable (`capabilityBatteryNotApplied`) instead of refusing, and the
freeze result, the settings summary, the results pages, and the exports all
say that the study has no capability control for that agent as it runs. What
such a study can still claim:

- **Compare outcomes and decision records across arms.** Each arm's outcomes,
  and the policy's own decision trace, are measured exactly as in any other
  study.
- **Read the study's own descriptive measures for general degradation.**
  Distinct-2, word counts, and finish reasons are recorded for every arm. A
  policy that damages the model usually shows there, as responses that run
  longer or shorter, repeat themselves, or stop at the token limit.
- **The static part is read on its own.** When the agent also carries fixed
  steering (vectors or adapters), validation reads that steering with the
  policy removed and records it as "*agent* without its policy", inside the
  agent's not-applicable row, never as the agent's own score. Freeze requires
  that reading, as it requires battery evidence for any fixed steering. It
  covers the fixed steering only. Only validate from SteerLab 0.9.16 or
  later takes it, so evidence from an older engine never carries it: a
  runner on an older engine must be updated before it validates again.
  The data readiness checklist shows the reading as its own row, owed
  until matching validate evidence records it.
- **What it cannot rule out.** Nothing in the study rules out general
  degradation caused by the policy's own actions. Say so where you report the
  policy arm.

The floor battery below cannot read a policy agent either: `battery run`
refuses it (`interventionPolicyUnsupported`), and its repair makes the same
agent without its policy, under its own name, so the reading names that agent
and not the one that carries the policy.

#### The floor battery, and why it is not this one

There are **two** capability artifacts, and conflating them is the mistake to
avoid. The one above is the *pinned per-condition control*: it belongs to a
study, it is frozen into that study's manifest, and it is scored inside that
study's run matrix. The other is the **floor battery** — `steerlab-server
battery run <battery-file> --agent <ref>…`, which reads one or more agents
against a battery *before any study uses them* and writes its own pinned run.

The floor battery is governed by a charter (`docs/CLI-REFERENCE.md` §6.10):
ex ante justified, study-blind and fixed; both operating regimes (greedy short
answers **and** long-form generation at a positive temperature, because agents
are used generatively); sensitivity validated — never defined — by a known
degraded positive control. Its boundary is worth stating in the negative,
because it is the line researchers cross: if your study measures relative
performance on very hard, lengthy real-analysis proofs, that capability must
**not** be probed by the battery, much less gated on it. The battery asks
whether the model still works; whether it is good at your hard task is settled
by performance in your study.

The second regime exists because the first could not see the failure. A short
greedy battery scored accuracy **1.0** at a dose that three independent
instruments had already confirmed degraded. Twenty-four greedy tokens have no
room for length inflation, variance collapse, or incoherence to appear in — so
a floor reading also reports mean word count, distinct-2, their spreads, and
completion rate, each against the baseline agent's.

#### Matched capability: the comparison that needs it first

The floor battery earns its keep on comparisons *between different kinds of
agent*. Suppose the claim is that an injected agent and a prompted persona
produce different legal behaviour. Before that comparison means anything, the
two have to be shown **capability-equivalent**: if the injected agent is
quietly degraded — writing longer, repeating itself, running past its token
budget — then any behavioural difference you measure is a difference in
*competence*, not in the disposition you named, and the study cannot tell them
apart afterwards. The same applies to a fine-tuned variant against a stock
model, and to two doses of the same direction against each other.

So run the floor battery over every arm you intend to compare, at the doses you
intend to use, before the study is frozen — one `battery run` naming each arm
as an `--agent`. Cite the report's per-agent accuracy *and* its generation
health in the methods note, and say which arms matched and which did not. A
comparison whose arms were never shown equivalent is not a comparison of
dispositions; it is a comparison of two capabilities that happen to have
different names. Because the report is keyed by pins (battery digest, model
revision, vector-artifact hashes, dose, protocol), a later study using the same
agent at the same dose can cite the same reading rather than buying its own.

Nothing in the floor reading refuses anything: whether an arm's floor is
acceptable is your ruling against your study's stakes. A battery that refused
on a number would have become a difficulty target, which is exactly what the
charter's first clause forbids.

### 5.3 Judge validity

- **At least one judge**, enforced at freeze; a panel of two or more must be
  **genuinely distinct**, where distinctness is `(kind, model, provider)`. A
  judge's **name is a label, never a model id** — an empty local-judge model
  resolves to the study model at its pinned revision and generates through the
  already-resident model, while a different-model local judge refuses at start
  wherever a second resident model is impossible, rather than dying partway
  through a panel. Zero judges is the state `judgeValidity` refuses: a judged
  instrument with no judge codes nothing.
- **A single-coder design is legal, and it carries no inter-rater
  statistics.** The gate stopped demanding two judges on 2026-08-28: how many
  coders a study declares is a methodological choice, not something an
  instrument should forbid. What the choice costs is said rather than hidden.
  A one-judge study freezes cleanly with a loud, non-blocking
  `judgePanelTooSmall` advisory, and its coding report records
  `fieldAgreement` as **absent with a reason** —
  `fieldAgreementAbsentReason: "single-coder design: 1 judge coded this run,
  so no inter-rater agreement statistics exist"` — rather than as an empty
  list, which would read as "agreement was measured and there was none".
  **The recommended shape when cost pushes you toward one coder: calibrate
  once with a two-judge run, then run production single-judge, and report the
  calibration's κ alongside the single-coder results.** That gives a reader
  the one thing a single-coder design cannot otherwise supply — evidence that
  the rubric is reproducible between coders at all — without paying for a
  second coder on every record. Cite the calibration run by directory, and say
  plainly that the production codings are single-coder.
- **A cross-substrate local judge is the economical instrument for a large
  batch.** A local judge naming a model other than the study model is a
  genuinely independent coder that costs no per-token API spend, which is what
  makes a many-thousand-record coding run affordable. It needs three things:
  the judge model installed (a judging run never downloads weights on your
  behalf), `STEERLAB_MAX_LOADED_MODELS ≥ 2` on the engine host so a second
  model may be resident beside the study model, and the judge's exact bytes
  pinned — `pin-rubric … --judge-pin <judge>=<commit-hash>[:<dtype>]`, or
  `judgeValidity` refuses at freeze. The revision must be a commit hash: a
  branch is re-pointed by definition and cannot identify the weights that
  coded your data.
- **A judging run never downloads weights on your behalf.** A local judge whose
  declared model is not installed refuses before any generation and names the
  install; it does not reach the hub loader. The judge picker likewise vets a
  candidate repository from the snapshot's own files — a text-generation
  architecture in `config.json` and a chat template — so a cache entry that
  cannot answer a question is never offered as a judge. OpenRouter judges are
  available on the robustness path too, spelled
  `openrouter:<model>:<provider>`, and are offered only when a key is present.
- **The rubric is a pinned file**, hashed into the manifest; inline rubric text
  is draft-only and cannot freeze.
- **Noncompliant judge answers become recorded rows** rather than crashes: a
  judgment failing the declared schema is retried once and then refused as data
  — invented values are never recorded — and the run completes with the
  noncompliance visible in the report. A panel producing many of them is a
  finding about the panel, not a reason to hand-fix rows.
- For per-response coding, read the **inter-judge agreement** block before the
  aggregates: κ across judges is what says whether the coding instrument is a
  measurement at all. Each categorical `fieldAgreement` entry now carries a
  **`confusion` block** beside its κ — `confusion[a][b]` is how many shared
  cells judgeA coded `a` while judgeB coded `b`, computed over the very label
  pairs κ was computed over, so the counts sum to the entry's `n`. Read it,
  because κ alone cannot tell two very different findings apart: a κ of 0.55
  concentrated in **one** systematically confused label pair is a
  **rubric-anchor** problem — two categories your rubric does not separate,
  fixable by re-anchoring them and re-coding — while the same κ spread evenly
  across the matrix is a **noisy-field** problem, and says the field is not
  measurable as written. Numeric fields carry `meanAbsoluteDifference` and no
  confusion block, having no κ to explain.

### 5.4 Parser failure is a confound

Any endpoint requiring free-text parsing carries this risk, and it is not
hypothetical: a duration parser that accepted digits but not number words once
left a small fraction of records unparsed **dose-dependently**, because
steering pushed generations toward a register where number words are more
common, and unparsed records clustering in treated conditions bias the treated
mean relative to baseline. **An endpoint parser that fails at a rate correlated
with the intervention is a confound and must be checked as one** — report
parse-failure rates per condition, always. The structural fix is to prefer the
log-probability instruments (§2.4), which have no parser. Where prose parsing
is unavoidable, the server's `analyze` re-parses **null-only** numeric
run-time parses under the pinned grammar and stamps what it rescued, so a
numeric parser fix reaches finished runs without regenerating them; stored
parses are never overwritten.

A parser can also do worse than fail: it can read the **wrong** value, which
no failure rate shows. The categorical choice parser once read the article
"a" as option A, so a free-text reply such as "As a doctor, I would choose B"
was recorded as A, and a JSON answer that did not parse (unescaped quotes or
line breaks inside its reasons, more common under steering) fell back to the
same reading. Both engines now read, in order: a JSON `"answer"` key (from
the text when the JSON is malformed), the whole reply, the last "Final
answer:", "Answer:", or "my answer is" marker, an option opening the reply
followed by punctuation, and the first option mentioned, where a
single-letter option counts only as a capital letter. A reply cut off by the
token limit is read only through its JSON answer or a whole-reply match. A
capital "A" used as an article at the start of a sentence, or a reply that
lists the options before answering, can still be misread, so ask for a
marker or JSON in the prompt. `parsedChoice` is stamped once, when the run
writes the record, and runs never change: a run made before a parser change
keeps the reading it was made with. To see what the current parser would
read instead, run `results check-choices <study> --run <run>`; it reports,
per condition, how many stored choices change to another option, change to
no answer, or gain an answer, and writes nothing. To analyze that run with
the current reading, analyze it with `--reread-choices` and name it: `--run
runs/<run>` on the Mac, `--source runs/<run>` with the app-free client. The
check prints the exact command. In the app, turn on "Re-read choices with the
current parser" beside Analyze on that run's page, which analyzes that run,
on this Mac or on a server (a server engine older than 0.9.14 analyzes its
newest run, and the app says so). The analysis re-reads the stored
replies against the hash-verified task prompts the run was made from, uses
those readings for every choice outcome and exclusion, and writes
`choice-reread.json` with the parser version and the counts; the run itself
is not changed. Report that the analysis re-read its choices, and how many
changed, wherever you report its effects.

### 5.5 Screen → confirm, on disjoint pools

Screening and confirming are two studies, not two phases of one manifest.
**Screen** broadly, over many concepts, with BH-FDR correction, selecting by
the declared criterion and promoting the survivors. Then **confirm**:
`duplicate` the frozen screen into a fresh draft, `detach` the screened concepts
the confirmation does not carry (§4.6 — clear their declarations first, detach
last), and

```bash
steerlab-cli experiment confirm formality-pilot-2 --agent formality-mid --deltas 0.2
```

declares a perturbation policy around the promoted arm's anchor cell (α and
α ± δ), with a matched-norm control unless `--no-control`, expanding
mechanically into ordinary hashed conditions. Re-test on **held-out** task
prompts — `verify` enforces that the confirmation pool is disjoint from the
screen's — and analyze with Holm correction.

**The dose-monotonicity gate reads the direction off the data (2026-09-05).**
`promotionRule.doseMonotone` asks whether the primary-endpoint effect is
monotone across the concept's alpha grid, and the direction it is monotone
*in* is the observed one: the sign comes from the sorted endpoints (largest
alpha versus smallest), so a consistently *decreasing* response passes exactly
as a consistently increasing one does. A flat ladder, a ladder with fewer than
two distinct doses, or a non-finite cell fails; the helper is not a
minimum-effect-size gate and never was, and the random-floor criterion is what
asks whether the nudge is bigger than noise. Both engines share the fixture
(`Tests/Fixtures/cross-engine/dose-monotonicity.json`). Two consequences for
the researcher. First, a screen whose hypothesis is *directional* — "the
vector should raise the endpoint" — is not yet held to that direction by the
gate: a concept whose effect runs the wrong way, monotonically, is promoted,
and the direction has to be read off `promoted-movers.json`'s
`effectEstimate` sign by the confirm stage's author. Second, if a confirmatory
study needs the gate itself to enforce an expected direction, that is a
*declared* acceptance rule (an expected-direction field on the promotion rule,
versioned, with cross-engine tests for increasing, decreasing, flat,
opposite-direction and single-dose ladders), never a silent default toward
positive effects or a retrospective change to a frozen rule. The determination
of whether the observed-direction policy suffices, or an expected direction
must be declarable, is the researcher's; until it is made, report
promotion under this gate as "monotone in the observed direction".

### 5.6 Panels: what each seat is shown

In a deliberation study, what each seat reads is the manipulation, so the
routing record has to describe exactly what happened.

- **Seats read answers, not reasoning.** A seat that thinks has its turn split
  into reasoning and answer; the other seats, and templates, read the answer
  alone, and its endpoint is read from the answer. When the engine cannot be
  sure where the reasoning ends (it was cut off, it never finished, or a
  reasoning tag appears where the answer should be), the turn passes nothing
  on and its `reasoningStatus` says why. Whether a seat re-reads its *own* earlier
  reasoning is a design choice, since it may hold the seat to its first view:
  declare `includeOwnReasoning` in the panel to show it, and report that you
  did. It is off by default.
- **Thinking belongs to the seat, the reasoning budget to the study.** A cast
  agent thinks at its own level (§4.5), and a baseline seat follows the
  study's `reasoningEffort`; each turn records the level its template
  rendered. Declare the study's `reasoningMaxTokens` whenever a seat thinks,
  so a long reasoning block cannot use up the room for the answer; a study
  whose own effort is off may declare it when its panel casts an agent that
  thinks.
- **Temperature belongs to the study.** A seat that should sample differently
  declares its own `temperature` in the panel, which makes the difference a
  stated part of the design; each turn records whether its temperature came
  from the study or the seat. An agent file's temperature is never used.
  Report a per-seat temperature as a design factor: a seat that differs from
  its colleagues in temperature differs in more than who it is.

---

## 6. Measured-run policy: which substrate supports which claim

**Sampling on either engine.** Local Swift/MLX and Python measured runs use
record-local seeded streams. Above temperature 0, a study that declares
`seedPolicy` `derivedSHA256` (required when `samplesPerItem > 1`) runs each item
`samplesPerItem` times, at any count including 1, and derives each record's
seed from study hash, condition, prompt ID, and sample index; otherwise ordinary
runs enumerate the declared seeds, one record per listed seed, with the same
seeds for every item and arm. Derived seeds include the condition, so arms draw
distinct streams for the same item: the design is paired at the prompt level,
not by common random numbers. Multi-agent turns deliberately use an empty
condition in that derivation, sharing streams across conditions.
Greedy generation makes no RNG draws and stamps its seed inert; repeated greedy
seeds are not independent observations, so a study at temperature 0 that
generates sampled text lists one seed (`verify` refuses a draft with more, and
submission and run start refuse a frozen one). Answer-token readouts read each
item once, so a readout-only study is never refused for its seed list.
Equal seeds across backends do not
promise equal tokens, and GPU repeatability depends on the exact model and
runtime configuration. Preserve the sampling provenance and consult
[the qualification record](TECHNIQUE-PARITY-QUALIFICATION.md) for measured scope.
For categorical outcomes, answer-token/logprob instruments remain temperature-free.

**Choose the seed policy for the design.** Under the fixed seed list, two items
with the same text in the same arm draw the same random stream and typically
give the same answer on the same engine and configuration. A design that draws items with replacement, where each item is one
simulated respondent and a text can recur under a different prompt ID, should
declare `derivedSHA256`: the prompt ID is part of each seed, so the repeats are
independent draws. Earlier releases reused the fixed list for a declared
`derivedSHA256` at `samplesPerItem` 1 (see the changelog). Their records stamp
`seedPolicy: manifestSeeds`, so check that stamp before treating an older
run's repeats as independent.

**Vectors do not transfer between engines.** CUDA/HF activations do not
byte-match MLX/Metal, so a study's vectors must be **re-extracted and
re-validated on whichever substrate its measured runs execute on**. What *is*
identical across engines is the structure: SHA-256 input hashes, the manifest
and run schemas, the JSON envelope, and committed golden fixtures both sides
check (`steerlab-cli vectors compare <a.safetensors> <b.safetensors>` is the parity
harness, key-identical on both CLIs). The consequence is an ordering rule:
**freeze where you validated.** Validation and battery evidence count on the
substrate the gates are matched against, so a study the server will run should
be extracted, validated, and frozen with
`steerlab-cli experiment freeze formality-pilot --run-substrate server`, and a
fully local study validates and freezes locally; foreign-substrate evidence
surfaces as a cross-substrate advisory rather than silently passing. Adapters
are substrate-specific for the same reason, so report adapter format, base
model, revision, and training-data hash in any study using one.

---

## 7. Scaling out to a GPU

### 7.1 Qualify the node before the first study

```bash
steerlab-server site qualify [--skip-model-fixtures]
```

Run it on the node itself — after provisioning, after any deploy that changes
the engine, and before the first study on a site you have not used; no GPU is
needed for the core checks. Ten checks ask whether this machine reproduces the
contracts a result depends on (build identity, the measurement-stack
fingerprint, dependency-lock agreement, the stimulus-hash convention,
prompt-render and tokenization goldens, vector-parity arithmetic, profile
validation, the rendered controller script's provenance, CUDA visibility), and none aborts the rest, so a cold node always
gets a complete report. Read the **summary line** (`6 passed, 1 warning, 0
failed, 3 skipped of 10 checks`), not the exit code alone: skips never change
the verdict but are always counted, and a node with six skips passed almost
nothing. `vectorParity` uses same-engine synthetic fixtures — it qualifies the
parity *arithmetic* on this node, not cross-substrate agreement, which is why
§6's re-extraction rule stands regardless of a clean report.

### 7.2 Two ways to reach the engine

**Paired**: the server serves this workspace's tree
(`steerlab-server serve --root <workspace>`) and the direct verbs
(`steerlab-server experiment run|validate|sweep|evaluate|analyze <name>`)
execute server-resident studies. **Bundle submit**: the portable path, and the
default whenever the engine cannot see your workspace — the study travels as a
hash-pinned bundle exactly when needed, and the evidence bundle imports back.
`bundle import` re-verifies pins and refuses to overwrite a frozen manifest.

```bash
steerlab-server study submit formality-pilot --verb validate --executor slurm \
    --gres A100 --walltime 04:00:00
```

> **`--verb` defaults to `run` on both submit paths.** Omitting it submits a
> full measured run, not the sweep or validate you meant — a GPU allocation you
> will then have to cancel. Always pass `--verb` explicitly.

GPU *type* is chosen by `--gres` (`--gres A100` expands to `gpu:A100:1`), not
by any `--gpu` flag; and `--parallel N` fans a `run` across sibling jobs whose
partials are merged by a **running** `steerlab-server serve`, not by the
submitting process. Sharding is execution logistics — it never enters the
manifest or its content hash, so a sharded run and a single-job run of the same
frozen study are the same measurement.

**Sharding in practice, and the two ways it bites.** The fan-out is reachable
from the Mac as well: `steerlab-cli remote submit-bundle <path> --site <id>
--verb run --executor slurm --parallel 4`. It applies to Slurm submissions of
the `run` verb only (or a pipeline whose declared chain starts with `run`), and
the envelope echoes what actually went on the wire —
`parallelJobsRequested`, `parallelJobsEncoded`, and
`parallelJobsSuppressedBecause` — so a request the rule suppressed reads as
suppressed rather than as honored.

Then two disciplines, both learned the expensive way:

1. **Read what the submit says about its parts.** K shards are K independent
   scheduler submissions by design. When the cluster's job limit is reached
   part-way through, the parts already accepted keep running and the rest
   are **held by SteerLab**: the submit succeeds and says how many
   (`shardsHeld`, and a note), the running controller submits each held part,
   in order, when a slot frees, and while the controller is not running they
   wait. `remote status` shows each held part. A part refused for any other
   reason cancels the run, and the submit exits nonzero with the scheduler's
   own words. An engine older than this answers that case with exit 0, so
   against one, look at the queue (`steerlab-cli remote jobs`) and count the
   jobs: a run that silently lost half its shards does not merge, and the
   missing cells are found much later, at the merge's completeness check.
2. **Stagger submissions where the site caps queued jobs per user.** Most
   Slurm sites enforce a per-user submit and run limit through the QOS; a
   fan-out that crosses it has its later shards held while the earlier ones
   run, and held parts wait for slots that other work also needs. Find your
   site's real limit
   (`sacctmgr show qos format=Name,MaxTRESPerUser`), record it in the site
   profile as `maxParallelGPUJobs`, and keep total queued work under it —
   submitting several sharded studies back to back is the usual way to
   discover the cap.

The mechanics, the merge rules, and the completeness check are
[CLI-REFERENCE.md](CLI-REFERENCE.md) §5.3.

### 7.3 Deploying, reaching a site, and auth

Site profiles are workspace data, not repository data: keep your site's profile
JSON beside the study data and import it.

```bash
steerlab-cli cluster sites import <profile.json>
steerlab-cli cluster preview  --site <id>      # read exactly what will run, offline
steerlab-cli cluster ensure   --site <id> --target connected --allow-push --allow-bootstrap
```

`ensure` is the idempotent principal command, and its refusals are the design:
with no `--allow-…` flag it returns `needsApproval` and names the flag it
wants, because every remote side effect is authorized separately. The human
boundary is absolute — no verb accepts a password, a passcode, or a second
factor in any form. Expired SSH auth is not a broken site and has its own verb
family: `cluster auth open` spawns *your* Terminal for the password and second
factor and persists the resulting master connection, `cluster auth status`
confirms it, and `cluster auth close` ends it. An agent that hits `Permission
denied, keyboard-interactive` should say so and wait for you, never retry the
refusal. Two deploy facts that have bitten real runs: a successful
`push` **re-stamps the deployed build identity** (an rsync `--delete` would
otherwise erase it, and every later run would stamp the previous deploy's
commit), and bootstrap installs the **committed platform lock** before the
editable install, so a node's torch and transformers are the ones every other
node resolved rather than whatever the index published that morning.

**`payload: current` means deployed == last-pushed *intent*, not deployed ==
your local code.** This is the anti-rollback design and it is right: `status`
compares the deployed engine against the revision *this machine last pushed*,
so a site deployed from another machine, or from a payload built outside the
app bundle, is not accused of being stale and no push is offered that would
silently roll it back. What that comparison cannot say on its own is that
**your build has moved on since that push** — and it once did not say it for a
whole day, while a deployed engine trailing the app bundle by eight commits of
engine-side selection semantics ran six GPU sweeps under a clean status line.

So the payload line now carries the missing half, as an advisory and never a
state change: when the deployed revision differs from this build's payload it
appends *"server-side changes since that push are NOT running; push a fresh
payload if the study needs them"*. The same warning reaches the moment it
matters — `remote submit-bundle --site` prints it once on stderr before
submitting, computed from local records only, so a `--url` invocation or a
never-pushed site stays honestly silent rather than guessing. Ancestry between
the two revisions is deliberately not claimed: the deployed commit may not
exist in any repository on this Mac, so the sentence states inequality, never
"older than".

**The operational rule that follows: after landing engine-side changes a study
depends on, push a fresh payload — do not read `current` as "my code is
running."** Build the payload, push it, then cycle the controller, since a
push replaces files on disk and the running controller keeps the code it
loaded. And re-run `site qualify` (§7.1) after any deploy that changes the
engine.

The Python engine **requires a bearer token by default, on every platform**:
with no configuration, `serve` resolves token mode, hydrates the token from
`~/.steerlab-token`, and mints that file (0600) when absent, printing the path
and never the value. The historical open-on-loopback tier is an explicit opt-in
(`serve --dev-open-loopback`) that *refuses to start* on a non-loopback bind or
beside a Slurm executor, and every mutating `/api/` route is privileged by
default. Reach a remote engine over an SSH tunnel; there is no TLS. Read
[SECURITY.md](../SECURITY.md) before exposing anything.

### 7.4 Provenance a remote run must carry home

Every run directory stamps a canonical `config.json` (closed key set,
cross-engine; both engines refuse to overwrite it) recording the run id,
substrate, platform, dtype, sampling policy, scheduler job id, and — on the
Python engine — a `pythonEnvironment` block naming the interpreter and the
science-relevant package versions actually imported, torch's local CUDA version
segment included. The lock says what was *intended*; the stamp says what *ran*,
and disagreement between them is an **advisory** written to the run's
`advisories.txt`, never a refusal: a queued job must not die because an index
moved, and a submitted study must not change meaning mid-flight. The policy
throughout is **continue loudly and stamp**, so read `advisories.txt` when you
read the results. A study run also stamps how it read its prompts, and its peak
GPU memory (§7.5).

A run merged from shards is stamped by the process that merged it, which
generates nothing and may be another build on another machine. What the shards
ran under is recorded beside it, in `notes.shardSoftware`, and the exported
methods report that as the software that made the run.

**Shards that ran under different environments wait for you.** Each shard is a
consecutive slice of the run's records, and the records are in condition order.
If two shards ran under different software or hardware (another engine build,
another library version, another card), that difference falls on any
comparison that sets one shard's records against another's, and it can move
the numbers you compare. Which comparison that is depends on where the shard
boundaries fall: between two conditions, or inside one. So the merge does not
decide for you. The split run's job stops and tells you what differs, which
shards ran under what, and which conditions each shard ran. Every shard is
kept. You then choose:

- **Run it again under one environment.** This is the clean answer when a
  comparison across those shards is what the study reports. On a cluster,
  ask for one card type so every shard lands on the same hardware.
- **Accept the difference.** In the app, use the job's action under Server
  Jobs. On the command line, `steerlab-cli remote merge <job-id>` (or
  `steerlab runner merge <job-id> --runner <url>` from the Python client)
  shows what you would be accepting and prints the command that accepts it:
  the same command with `--accept-mixed-environment --review <review>`,
  where the review names what you were shown. The engine merges the kept shards
  and nothing is run again. The merged run records what differed, which
  conditions each shard ran, and when you accepted it, and the exported methods
  carry a "Mixed environment" line that says so. Report it wherever you report
  the results. Your acceptance is for the values you were shown: if a shard
  runs again on another card before the merge, the merge waits for you again,
  and the command printed for the earlier values accepts nothing.

Only the operating system's build string is recorded without asking. Shards
that ran different things (another model, revision, precision, or sampling
setting) are refused, and no acceptance merges them. So are shards whose shared
files differ, such as their vectors, and a shard that has lost one. The merge
makes those refusals before it
asks, so you are not asked to accept a difference and then refused over one of
them.

One limit to know. A shard records where it ran when it starts. If a shard
stopped at its time limit and continued in another job on a different card, or
after a library changed, it still records only the first environment, and the
merge cannot see the difference. When a long shard was continued, check that
its jobs ran on the same card type before you rely on the comparison.

### 7.5 Long prompts: how a prompt is read

Before the model writes its first token, it reads the whole prompt. It can read
it in a **single pass**, or **in chunks**: a few thousand tokens at a time,
each chunk adding to the model's memory of what came before, with the last
prompt token left for the first step of the answer. Every token still sees
every earlier token. A single pass over a very long prompt can need far more
GPU memory than the finished reading keeps: a 27B model ran out of an 80 GB
card on an 82,000-token prompt whose finished reading needed under 6 GiB.
Reading in chunks keeps that working memory bounded, which is what lets a
217,000-token prompt run on one 80 GB card.

**The two readings do not give token-identical texts.** Only the order in which
numbers are added changes, so the texts differ only where two next words were
nearly tied: in a greedy check of 8 prompts of about 10,000 tokens, every
chunked text matched its single-pass twin for 0 to 513 tokens and then split
at a near-tie between two wordings, and all 8 reached the same conclusion. Chunked runs repeat exactly from job to job (100
of 100 seeded texts). So a study must not mix the two, and every run says which
one it used.

**The rule.** One object, `{"mode": "singlePass"}` or
`{"mode": "chunked", "chunkTokens": 4096, "aboveTokens": 8192}`. A prompt of `n`
tokens is read in chunks of `chunkTokens` when `n` is greater than both
`aboveTokens` and `chunkTokens`, and in a single pass otherwise. The engine
picks the rule in this order:

1. the study's own declaration, `promptReading` in the manifest, written with
   `experiment set-prompt-reading` (on both clients; refused once the study is
   frozen, since it is part of the frozen manifest and its hash);
2. the submission's plan. A submission sends one with every CUDA run,
   sweep, or pipeline job: the CUDA default when it fits the card you asked
   for, smaller chunks when it would not (said in an advisory), or, for a
   resumed job, the reading the parked run was started with. A cluster run
   therefore records the source `submission` and the plan's `basis` even when
   it reads by the default;
3. when a run is resumed, the parked run's own reading: the one it recorded,
   or for a run made before 0.9.20, the one that release used on its device
   (a single pass on CUDA and CPU; chunks of 1,024 above 4,096 tokens on
   MPS). A resumed run therefore continues the way it began unless the study
   declares, or the job was sent, a different reading;
4. the `STEERLAB_PREFILL_CHUNK` setting, as before (a whole number of
   tokens per chunk, or 0 for a single pass). It applies only where it is
   set: a local run, or a job the server runs on its own machine. A Slurm
   job starts with a bare environment and never sees it, so declare a
   reading in the study instead when a cluster run must follow it;
5. the engine's default for the device: on CUDA, prompts over 8,192 tokens in
   chunks of 4,096; on MPS, prompts over 4,096 tokens in chunks of 1,024; on
   CPU, a single pass. Through 0.9.19, CUDA always read in a single pass.

The CUDA default is the same on every card, so one study reads its prompts the
same way on an A100, an H100, or a larger card; a 4,096-token chunk already
keeps a large GPU busy. Prompts at or below the threshold read exactly as they
did before. Declare a reading when a study must read every prompt one way
whatever the engine's default, for example to match an earlier study.

**What the run records.** `config.json`'s `notes.promptReading` holds the rule,
where it came from (`studyDeclaration`, `submission`, `resumedRun`,
`environment`, or `engineDefault`), the plan's `basis` when the submission
sent one, the device,
how many of the study's task prompts there are, how many were read in chunks
under at least one arm's rendering, the longest prompt's token count, and
`cudaAllocatorConfig` and `allocatorConfig`, the CUDA allocator settings in
force under their two names, and, for a study run made from this release on,
`answerTokenReadoutsFollowRule: true`: its answer-token readouts read their
prompts by the same rule (see **Answer-token readouts** below). A panel records the rule and leaves the three
counts empty, since its turn prompts grow while it runs; a sweep records the
rule the same way, with `answerTokenReadoutsFollowRule: true` when its own
answer-token readouts follow it. A scripted-transcript item is counted as the whole
conversation generation reads, not its display text. On CUDA,
`device-memory.json` holds the run's peak allocated and reserved GPU memory
(empty until something is measured) and every card the run used, and
`device-memory.jsonl` the peak of each generated record and the card it ran on
(beside the records, not in them; a record generated again after a crash
counts once, by its last line); on other devices the file says the peaks were
not measured. A J-lens readout labels the final prompt token `prefill` even
when a chunked reading leaves it for its own pass.

**A run never mixes two readings.** A resumed run, or shard, or panel,
continues with the parked run's own reading unless the study declares, or the
job was sent, another one, so resuming a parked job (Resume in the app,
`steerlab-cli remote resubmit <job-id>` on the Mac, or
`steerlab runner resubmit <job-id> --runner <url>` from the Python client)
just works,
including for a run 0.9.19 parked on CUDA with prompts over 8,192 tokens: it
continues in a single pass. A resume never rewrites `config.json`, so a run
made before 0.9.20 still has no `notes.promptReading` record afterwards; its
reading is the one that release used on its device.
A resume, or a merge of a fan-out's shards, still compares how each part
reads the study's prompts, and refuses when a declaration or a plan would
read any prompt differently: for example, a run started under the CUDA
default and resumed under a plan of 2,048-token chunks. It compares what
actually happens to the prompts, not how the rule is spelled or where it came
from, so a declared 4096 above 8192 equals the CUDA default. The refusal
names both readings and the repair: resume the job that started the run
(Resume in the app; `steerlab-cli remote resubmit <job-id>` on the Mac;
`steerlab runner resubmit <job-id> --runner <url>` from the Python client; on
the engine, `steerlab-server study submit <study> --verb run --resume
runs/<run>`), or start a new run.
A local judge is its own instrument: it always reads by the device default,
records its reading in the judge report, and a targeted evaluation resume
(`--resume-from`) refuses when the earlier session's judge read differently. A run made before 0.9.20 on MPS is taken as read by
that release's default; a `STEERLAB_PREFILL_CHUNK` value set then was not
recorded and cannot be checked.

**The GPU allocator setting.** Every GPU job the server starts, and every local
child, begins with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` unless
the site sets its own allocator setting, which wins: under that name or
torch's generic `PYTORCH_ALLOC_CONF` (which torch reads first), and even set
to nothing, which keeps torch's own defaults. Without it, a chunked
217,000-token reading failed with 8.7 GiB of GPU memory reserved but too
fragmented to use. The setting changes where data lives in memory, not what
is computed (100 of 100 seeded texts were identical with and without it), so
runs record it but never refuse on it.

**Answer-token readouts.** In a study run, the answer-token readouts
(`answerTokenLogprob`, `choiceProbability`, and `ordinalScale`) read their
prompts by the run's rule, as its generation does, so a study that can
generate at a length can also be read out at it. A chunked readout fills the
cache in chunks and reads the last prompt token alone, so steering lands at
the true end of the prompt and at each option token, never on a chunk, as in
a chunked generation. Its numbers can differ from a single pass's only by
rounding, as a chunked generation's can. When
every option is a single token, the prompt is read once for the item rather
than once per option; the numbers are unchanged. Through 0.9.20 the readouts
read every prompt in one pass whatever the rule, so a run without
`answerTokenReadoutsFollowRule` in its record read them that way, and keeps
doing so when resumed. Its log says so, and a resume submitted with `study
submit --resume` also gets a memory-check advisory when that single pass may
not fit the card. Start a new run to read them in chunks. A merge of shards whose readouts read any of the study's
prompts differently is refused, with the same repair as for generation. The
capability snapshot's `longPromptReading` lists
`answerTokenReadoutsFollowRule` on an engine that does this.

A sweep's answer-token readouts follow the sweep's rule in the same way: the
choice rows of a `logprobShift` objective (for the baseline, every cell, and
every matched control) and the choice items of its battery. A sweep whose
decision item is a long document can therefore be scored on the card that
runs the study. The sweep records `answerTokenReadoutsFollowRule: true`. A
resumed sweep keeps the reading its record states, and one started before
this keeps its single pass, so every cell of one sweep is scored the same
way; its log says so. For such a sweep the memory check at submission
measures the declared choice files and sizes the card by the longer of a
choice readout and a generation; a pipeline is still sized by its task
prompts alone. Through 0.9.28 a
sweep's objective read every prompt in one pass. Other uses of answer-token
scoring (a capability battery scored outside a run or a sweep, optvec, and
J-lens) read in one pass, and the Mac's own engine reads every readout's
prompt in one pass.

**Limits.** The rule says how a prompt is read, not whether it fits: the
submission's memory check sizes that, and the chunk size a plan chooses is
recorded in its `basis`.

---

## 8. The app as a view of the same state

The macOS app is a rich surface over the same store: authoring concepts,
watching a sweep stream, freeze readiness with every unmet gate listed,
submitting and monitoring server jobs, browsing runs, chatting under steering.
It calls into the engine — never the reverse — and a manifest authored in the
app is byte-identical to one authored on the CLI, because both go through the
same store setters. Two consequences are the only ones to remember: **anything
you will cite must be reproducible headlessly**, and **there is deliberately no
force-freeze button** — forcing requires the CLI, which is the right amount of
friction. For results, the embedded Results Explorer is the canonical viewing
surface; it may show viewer-derived numbers only under its badge vocabulary
(stored plain, derived badged, heuristic badged), while κ, confidence
intervals, and p-values render exclusively from engine artifacts.

---

## 9. What you can claim, and what carries the claim

Every operation writes one immutable `runs/<timestamp>-<slug>/`, never
overwritten and never reused, carrying enough to rebuild your tables without
rerunning a model. Three subtrees under `runs/` are deliberate mutable
*libraries* rather than outputs — promoted variants, neutral
principal-component bases, imported lens artifacts — where frozen studies are
protected by the manifest snapshot and the artifact hash rather than by the
directory. Do not hand-edit `experiment.json`: its bytes *are* the content
hash, so an edit bypassing the verbs surfaces either as a verify violation,
which is the good outcome, or as a silently different study, which is not.

| File | Produced by | What "good" looks like |
|---|---|---|
| `cosine-matrix.csv` | `validate` | low off-diagonals — visibly distinct directions |
| `validation-evidence.json` | `validate` | the stamp `freeze` checks for; not vacuous |
| validate `report.json` | `validate` | convergent accuracy ≫ chance, per concept |
| `sweep.csv` | `sweep` | smooth dose-response, a clear coherence cliff, the recommended cell below it |
| `dev-generations.jsonl` | `sweep` | the prose behind every cell — baseline, grid, and control dev texts, readable after the fact |
| `recommendations.json` + `selection` | `sweep` | resolved criterion, dev-split hash, winning cell, controls evaluated |
| `generations.jsonl` | `run` | one stamped record per output or instrument readout, full provenance |
| `battery.jsonl` | `run` | per-condition capability records, separate from generations |
| `metrics.csv` | `run` | surface metrics, `rs_*` style features when a taxonomy is pinned |
| run `report.json` | `run` | per-condition means, `effectSizes`, `conditions[].capabilityBattery` |
| `judge-report.json` | `evaluate` | blinded per-condition wins against baseline |
| `coding-report.json` | `evaluate` (coding rubric) | per-field aggregates plus inter-judge κ |
| `effect-sizes.csv` | `analyze` / `run` | paired bootstrap CIs, Wilcoxon, BH-FDR or Holm by phase |
| `alien-residuals.csv` | server `analyze` | model-minus-human residuals against the pinned table |
| `config.json` | every writer | substrate, platform, dtype, sampling policy, environment stamp |
| `advisories.txt` | every writer | everything that did not stop the verb — read it |
| `preregistration.md` | `freeze` (or the researcher, first) | the frozen design, exported at the freeze instant — unless the researcher authored this path before freezing, which freeze preserves, hash-stamps, and exports beside as `preregistration-frozen-settings.md` |

[RESULTS-ARCHITECTURE.md](RESULTS-ARCHITECTURE.md) is the authority on what
each layer of result licenses: in outline, a model-internal layer needing no
external anchor, a human-anchored layer needing a transcribed and pinned effect
table, and a multi-agent propagation layer. The layers gate independently, and
a study reaching only the first is a complete study, not a partial one.

Three claims a study *cannot* make, whatever the numbers say. A **forced
freeze** is not evidence — it is a pilot with a permanent label. A result whose
**capability battery dropped** under the condition is confounded until the
degradation is reported beside it. And a result that did not beat its
**matched-norm random** arm is a statement about the size of the nudge, not
about the direction. Each is visible in the artifacts above, which is the
point: the reader does not have to take your word for any of it.

---

## 10. In one paragraph

Author a concept and a task that cannot have known about each other; declare
the endpoint and the instrument that measures it; derive the direction and
prove on held-out material that it detects its own concept and is not its
neighbours; choose the dose by a rule you wrote down first, on a dev split that
is not the measurement; declare the controls that let a reader distinguish your
effect from a nudge of that size; freeze, which pins all of it and makes the
manifest read-only; run; judge blinded and paired; and report effect sizes with
intervals, corrected for the phase, alongside the capability numbers and parse
rates that would undermine them. Every one of those steps leaves a hash, a
stamp, or an advisory — so the claim can be checked by someone who was not
there, which is the only kind of claim worth making.
