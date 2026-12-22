# Sweeps, promotion, and confirmation

<!-- client: all -->

A sweep generates at every layer × strength cell, so it costs compute: agree
the grid with the researcher before it runs.

**What a sweep changes in a draft.** It writes its winner as the condition
`<concept>-recommended`, in place of an earlier sweep's, and it removes nothing
else. A condition of that name that a person declared stays, and the sweep
names its own winner and how to take it instead. When a sweep selects no cell,
or its result is held back by the answer rules, an earlier sweep's condition
stays too, and is still the choice a freeze would use. Read `draftNotes` in the
sweep's result: it says when either happened. Tell the researcher which run the
standing condition came from before you freeze.

**What a sweep's scores belong to.** They belong to the vector the sweep kept
and the files it was scored on, and SteerLab checks both before it uses them.
Pin the model revision to a full commit before you sweep: a branch, a tag, or
a shortened commit is a name, and where that name has come to mean another
commit since the sweep, promotion and freeze refuse and say how to pin the
commit the sweep ran on. A promoted agent carries the vector its sweep scored,
not a later extraction, and a resumed sweep steers its remaining cells with
the vectors its run kept. Pin the precision too, and leave the development
prompts, the capability battery, and each concept's marker file or choice
prompts unchanged from the start of a sweep until the study is frozen. A
resumed sweep that finds its files, its model's commit, or its precision
changed still finishes and keeps every row, but names no winner
(`inputsChangedAtResume`); a change to one concept's own file affects only
that concept. If one of those files changes after the sweep, promotion and
freeze refuse, name the file, and offer three ways on: put the original back,
sweep again, or declare the strength as your own condition. Where a sweep has
two accepted judgments that disagree, nothing those judgments decided is used
automatically; choose the cell yourself, and the agent's record carries the
conflict. A concept the sweep decided itself, before it was handed over to
judging, does not rest on them and stays usable.

<!-- client: mac -->

**`sweep <name>`** — walks layer × α on a dev split and records a
recommendation per concept, selecting by the manifest's declared criterion
(`sweep.selection`: an objective, capability/coherence constraints, an optional
matched-norm-random control margin). Objectives are `markerDensity`,
`judgeScore`, `logprobShift`. Marker density measures surface vocabulary — it
is a manipulation check, not a selection objective for any study whose outcome
is a decision rather than prose. Declare the rule headlessly with
**`set-sweep-selection <name> --objective judgeScore|logprobShift|markerDensity …`**
(draft-only); with no declared rule the sweep defaults to `markerDensity` and
says so with a `sweepSelectionDefaulted` advisory — on a choice-task prompt
set, treat that advisory as a stop sign. The sweep's `--json` result carries
the run directory and each concept's winning cell, criterion, and metrics;
on a frozen manifest it records recommendations only
(`sweepRecommendationsOnly` advisory). Loads the model.

**`promote <name> <concept> [--agent-name N] [--cell L:α --reason "why"]`** —
mints a variant artifact (an "agent") from the sweep-selected cell with a
`promotion` birth certificate (`promotedBy: "criterion"`). `--cell` is the loud
manual override: it stamps `promotedBy: "manualOverride"`, warns, and still
**requires evidence that a sweep ran for the concept** — promotion with no
sweep at all is refused. Hand-created variants stay legal but surface as freeze
advisories. Pure CPU.

**`confirm <name> --agent <A> [--deltas 0.2,0.5] [--no-control]`** — declares a
perturbation policy around a promoted agent's anchor cell, which expands
mechanically into ordinary hashed conditions on the draft manifest. Pure CPU.

<!-- client: python -->

**A sweep** walks layer × α on a dev split and records a recommendation per
concept, selecting by the manifest's declared criterion (`sweep.selection`: an
objective, capability/coherence constraints, an optional matched-norm-random
control margin). Objectives are `markerDensity`, `judgeScore`, `logprobShift`.
Marker density measures surface vocabulary — it is a manipulation check, not a
selection objective for any study whose outcome is a decision rather than
prose. With no declared rule the sweep defaults to `markerDensity` and says so
with a `sweepSelectionDefaulted` advisory — on a choice-task prompt set, treat
that advisory as a stop sign. Submit it with `--verb sweep`: through
`steerlab run <name> --runner <url> --verb sweep` on a frozen study, where it
records recommendations only (`sweepRecommendationsOnly` advisory), or step by
step with `steerlab runner submit … --verb sweep` on a draft
(`workspace guide remote`, "The steps, one at a time"). It loads the model on
the runner.

This client has no verb of its own for the selection rule. The rule arrives in
a study pack or a duplicated study, or through `steerlab experiment
set-protocol <name> --set sweep=<json>`. That assignment replaces the WHOLE
sweep block, so set the rule first and the grid second: `set-sweep-grid` edits
the block in place and keeps the rule.

This client has no `promote` or `confirm` verb. To use a sweep's winning cell,
show the researcher the cell and its margin over the control, and after they
agree, declare a condition at that layer and strength with
`steerlab experiment declare-condition`. Say in your report that the cell came
from the sweep's recommendation and name the sweep's run directory. An agent
artifact promoted elsewhere attaches with `steerlab experiment attach-agent`
(`workspace guide assembly`).

<!-- client: mac -->

## Looking before a sweep: the playground

The `playground` verbs are the app's playground from the command line: load a
model, steer it, and read what it writes. **They are exploratory.** A
playground transcript is never a study's evidence, and no analysis command
reads one. Use it to see whether a vector does anything at a layer, and
roughly where the strength range lies, before agreeing a sweep grid.

```bash
steerlab-cli playground status --site <id> --json
steerlab-cli playground start --site <id> --allow-gpu-session --json
steerlab-cli playground load <model> --site <id> --json
steerlab-cli playground say --transcript <name> --text <text> --vector <artifact> --layer <n> --strength <s> --site <id> --json
steerlab-cli playground stop --site <id> --json
```

- **Which engine:** exactly one of `--site <id>`, `--local` (the Python engine
  the app started on this Mac; the verbs never start one), or `--url <server>`.
  A workstation has no GPU session, so `playground start` there reports that
  there is nothing to start.
- **Approval:** a GPU session spends allocation, so `playground start` needs
  `--allow-gpu-session`, and a load that would download a model needs
  `--allow-download`. Ask the researcher before passing either. Without the
  flag the answer is `needsApproval` (exit `11`), and its repair is the same
  command with the flag added: run that one, so the settings stay the ones
  that were approved. For `--local` it also names the workspace.
- **A turn needs a loaded model.** `playground say` never loads one: it
  answers `modelNotLoaded` (exit `65`) until `playground load` has. On an
  engine older than this command line it answers `engineLacksRequireLoaded`,
  and a person updates the engine.
- **Waiting:** `pending` (exit `12`) means the session is queued or starting.
  Run `playground status` again until it is ready. End the session with
  `playground stop` when you are done: an idle session still holds a GPU.
- **Strengths are free here.** A strength is in residual-norm units, there is
  no cap, and you may vary it without asking. The rule against raising a
  strength without approval is for studies.
- **Transcripts** live in the workspace's `playground/` folder. Each generated
  turn records the model, the engine, the steering, and the sampling settings.
  `playground seed` adds a turn without generating (an assistant turn is marked
  `seeded`), `playground say --continue` continues the last assistant turn,
  `playground edit` changes a turn and marks it `edited`, `playground branch`
  copies a transcript up to a turn, and `playground show` prints one. Never
  edit a transcript file by hand: the verbs then refuse it.
- **Into a study:** a setting that looked interesting is a hypothesis. Carry it
  over with a sweep and `promote`, or make the agent by hand with `agent
  create` (`workspace guide assembly`), and report only what the study measured.

<!-- client: all -->

## The sweep workflow

A sweep is where a study stops being a design and starts costing money: it
generates at every layer × α cell, for every concept, and then a declared rule
picks one cell. Four things go wrong here often enough to be written down.

<!-- client: mac -->

**(a) Swapping the concept into an inherited sweep.** `duplicate` is how a
frozen study is iterated, and it copies the whole sweep block — grid, selection
rule, instrument pins — along with the donor's **concepts**. Those concepts ride
along swept but uncited: nothing in the new study declares them, and a direction
selected for one of them cannot be cited by the study that swept it. Do the swap
in this order, and let `conceptInUse` order you:

```bash
steerlab-cli experiment duplicate <donor> <new>
steerlab-cli experiment attach <new> <concept>
# author prompts/tasks/<concept>-choices.jsonl (part (d) below), then:
steerlab-cli experiment set-sweep-selection <new> --objective logprobShift \
  --choice-prompts prompts/tasks/<concept>-choices.jsonl
steerlab-cli experiment detach <new> <donor-concept>…
```

Detach **last**. `set-sweep-selection` MERGES its axes, so re-declaring the
objective and its instrument here keeps the donor's capability tolerance,
coherence rule and matched-norm control, and the success line names whatever it
carried over (only `--objective ""` clears the block). The inherited selection
rule still names the donor's concepts
in its per-concept instrument map, and `detach` refuses (`conceptInUse`) while
it does — that refusal is the ordering, enforced. Never hand-edit
`experiment.json` to break the cycle; the refusal is telling you a declaration
would be left dangling, and the manifest is not where you resolve that.

<!-- client: python -->

**(a) Swapping the concept into an inherited sweep.** `duplicate` is how a
frozen study is iterated, and it copies the whole sweep block — grid, selection
rule, instrument pins — along with the donor's **concepts**. Those concepts ride
along swept but uncited: nothing in the new study declares them, and a direction
selected for one of them cannot be cited by the study that swept it. Attach the
new concept first and detach the donor's **last**:

```bash
steerlab experiment duplicate <donor> <new>
steerlab experiment attach <new> <concept>
steerlab experiment detach <new> <donor-concept>…
```

`detach` refuses (`conceptInUse`) while the inherited selection rule still
names the donor's concepts — that refusal is the ordering, enforced. Re-declare
the rule for the new concept first. Never hand-edit `experiment.json` to break
the cycle; the refusal is telling you a declaration would be left dangling, and
the manifest is not where you resolve that.

<!-- client: all -->

**(b) The grid dialog.** The grid is a cost and a preregistration, so a human
decides it — but the human has to be shown what they are deciding.

*Inherited grid* (a duplicate): **show it before you touch it** — the depth
fractions the manifest stores AND the absolute layers they resolve to at this
model's depth — and ask whether to keep it. `set-sweep-grid`'s `--json` result
carries both (`layerFractions`, `resolvedLayers`, `layerCount`, `cellCount`),
and so does `experiment list`'s manifest. A grid inherited from a study on a
26-block model names different blocks on a 62-block one; that is the fractions
working, and it is still a change the human should see.

*No grid* (de novo): **propose one and say where the proposal comes from.** The
engine default is `0.5,0.7,0.85 × 0.05,0.08,0.1,0.13` — depth fractions and
residual-norm α, recalibrated on live testing because stronger α routinely
buys incoherence and the useful cells sit late in the network. That is the
provenance; say so, say it is a starting grid and not a finding, and ask.

Then write the answer:

```bash
{{cli}} experiment set-sweep-grid <name> \
  --layer-fractions 0.5,0.7,0.85 --alphas 0.05,0.08,0.1,0.13
```

Layers may be named absolutely (`--layers 13,18,28`) when something has already
been extracted for the model — that is what states its depth. Both axes must
ascend with no repeats, α is in residual-norm units above 0, and `0` is the
baseline cell every sweep runs anyway.

<!-- client: mac -->

`set-sweep-selection` owns the RULE; `set-sweep-grid` owns the grid, and
typing one verb's flag at the other answers with a pointer.

<!-- client: all -->

<!-- client: mac -->

**(c) The de novo path, in order.** Nothing here is skippable and each step
refuses if the one before it did not happen:

```bash
steerlab-cli experiment create <name> --model <id> --revision <commit>
steerlab-cli experiment attach <name> <concept>          # after part (d)
steerlab-cli experiment extract <name>
steerlab-cli experiment validate <name>                  # the held-out probe
# the grid dialog (b), then set-sweep-grid, then:
steerlab-cli experiment set-sweep-selection <name> --objective logprobShift …
steerlab-cli experiment sweep <name>
steerlab-cli experiment promote <name> <concept>
```

`validate` before `sweep`, always: sweeping a direction that scores at chance
on its own probe buys a confident setting for a vector that measures nothing.
And treat `promote` as two steps — read the sweep's recommendation, show the
human the winning cell and its margin over the control, and promote only after
they say so. It mints an artifact with a birth certificate; that certificate is
a claim, and a human should have made it.

<!-- client: python -->

**(c) The de novo path, in order.** Nothing here is skippable:

```bash
steerlab experiment create <name> --model <id> --revision <commit>
steerlab experiment attach <name> <concept>          # after part (d)
# the grid dialog (b), then:
steerlab experiment set-sweep-grid <name> --layer-fractions … --alphas …
# submit --verb validate, then --verb sweep (`workspace guide lifecycle`, step 7)
```

Validate before the sweep, always: sweeping a direction that scores at chance
on its own probe buys a confident setting for a vector that measures nothing.
Then read the sweep's recommendation, show the researcher the winning cell and
its margin over the control, and use it only after they say so.

<!-- client: all -->

**(d) The missing-data rule.** Most of the work above is blocked by data that
does not exist yet. For every missing prerequisite, in this order:

<!-- client: mac -->

1. **Name it** — the exact path, from `steerlab-cli data check <name>`, which
   classifies every requirement and names the file you must author.

<!-- client: python -->

1. **Name it** — the exact path. `steerlab experiment verify <name> --json`
   names each missing or drifted pinned input, and `steerlab science guide
   <method> --json` lists the files a method needs.

<!-- client: all -->

2. **State what it ought to be** — the row shape, the counts, and what the file
   has to be independent of. Not "some validation rows": *held-out, labelled,
   and using neither pole's vocabulary, because the extraction corpus is full
   of that vocabulary and a probe that reuses it tests a word detector.*
3. **Emit its generation prompt** —
   `{{cli}} authoring prompt <kind>` renders the prompt for that kind of
   data with your study's seam substituted, its audit battery as NUMBERS, and
   two hashes stamped in the header: `promptSpecHash`, over the template and
   partials, which recovers the exact WORDING later, and
   `promptInstanceHash`, over the rendered body and the resolved arguments,
   which recovers WHICH EMISSION produced a given corpus. Two prompts for two
   concepts share the first and differ in the second. Kinds:
   `contrastive-pairs`, `choice-prompts`, `validation-set`, `reader-pairs`,
   `battery`. Hand it to an author unedited.
4. **Never install generated data on the generator's word.** The emitter is not
   the acceptor. A *second* reviewer — one who did not write the rows — re-runs
   the prompt's own audit battery against the delivery and reports the numbers.
   Only then does the file land in the workspace, and only then is it pinned.

That fourth step is the one that gets skipped, and it is the one that matters.
An author asked to audit their own output reports a pass; the numbers are cheap
to compute and expensive to fake, which is why they are numbers. A corpus that
was installed unaudited is not repairable later — it is pinned, frozen, and
cited.
