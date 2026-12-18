# Describe a direction in words

Read a direction as text with an imported natural language autoencoder, beside controls, without treating the text as a measurement.

A natural language autoencoder is a pair of models trained elsewhere on one base model and one layer. Its verbalizer is the base model plus adapters; given an activation at that layer, it writes a short description. SteerLab imports such an instrument and uses it to describe steering directions. It does not train one.

Decide with the researcher which directions to describe, and why, before reading any description. Useful questions are what a direction seems to be about, how it differs from its opposite, and whether a description suggests a target worth testing in a separate intervention study.

Check that the instrument fits. It must have been trained on this base model, at the layer where the vector is defined, and (when its source says) on this exact revision. The instrument's description is a small JSON file; `docs/NLA-INSTRUMENTS.md` gives its fields. Import it with `science artifact-plan <description.json>` and then `science artifact-import <description.json> --plan-sha256 <hash>`: the import names the instrument, reads no tensor file, and publishes `runs/nla-instruments/<name>/instrument.json`, which a request names as its instrument record. The description names the instrument's tensor files by repository, commit, path, size, and SHA-256. Those files are large and are kept on the engine that runs the job, not in the workspace; a plan is refused on an engine that does not hold them, and the refusal says where to place each one.

Each direction is described several times: once greedily, then sampled with recorded seeds. The same is done for its negation and for random directions. Read them together. A theme that also appears for the random directions may be less specific to your chosen vector. Compare the descriptions with the opposite direction and with unrelated vectors from the same layer. A theme that appears for the direction, is absent or reversed for its negation, and is absent for the random directions suggests a hypothesis to test on fresh prompts. It is not a finding: three random directions is a small comparison, each is one direction described several times, and a vector made to steer can lie far from the activations the verbalizer was trained on. A run with the negation or the random directions turned off says so in its report, and offers that much less comparison.

A description can state specifics, such as names, places, cases, and numbers, that the direction does not carry. Treat the gist as a lead and the details as unverified. Only the direction enters: a vector's length, and the strength an agent applies to it, do not change the description. This version reads a vector at the instrument's own layer only; it does not show what an agent that steers at another layer does to the layer the instrument reads.

Outputs are one run directory with a report and one row per description. The report records the instrument, each verified file, each direction's file hashes, the controls, the seeds rule, and fixed limitation text. The result is exploratory evidence. It enters no frozen manifest, and it does not qualify the instrument.

## Coworker author prompt

Help author the inputs for this method. First restate the researcher-approved question, the base model and revision, the instrument and the layer it reads, the directions to describe, and the proposed claim. List unresolved choices as questions; do not choose them silently. Confirm from the instrument's own source, not from memory, the layer numbering (0-based block output), the injection token, the prompt and its token ids, and each file's commit and SHA-256. Return the proposed description and request separately from an audit of what was confirmed from the source and what is assumed. Do not execute, invent pins or hashes, or overwrite evidence.

## Independent review prompt

Review the proposed inputs without assuming the author is correct. Check that the instrument was trained on this model, revision, and layer; that each file is named by an exact commit and hash; that the directions were chosen before reading descriptions; that the negation and random controls are kept; and that the requested claim does not treat a description as a measurement or as causal evidence. Separate mechanical checks from scientific judgment. Name each blocker and its repair; passing a parser is not scientific validation.

## Shared method authoring and managed execution

Use `science interview nla-describe --json` to read the exact form fields used by the app. Answer the purpose, proposed claim, controls, and selection questions, and supply field values as strings. `science draft nla-describe --answers <answers.json> --json` resolves the inputs and reports the plan's counts without execution; on a machine that only authors the request it also says that the instrument's files are held elsewhere. `science publish` writes the reviewed request. Package and stage the request as for any managed method, then review and submit the engine's plan. The engine checks that it holds every instrument file before it accepts a plan, and hashes each file once on the job before reading it.
