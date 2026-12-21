#!/usr/bin/env python3
"""Prove managed adapters leave the existing scientific owners' ASTs unchanged."""
import argparse
import ast
import hashlib
import io
from pathlib import Path
import subprocess
import tokenize

ROOT = Path(__file__).resolve().parents[2]
OWNER_MODULES = (
    'optvec_train', 'optvec_eval', 'optvec_geometry', 'optvec_interpret',
    'optvec_gradient', 'optvec_jspace', 'optvec_campaign', 'family_report',
    'sae_qualification', 'sae_candidates', 'analysis_workflow',
)
LENS_IMPORT = 'from . import artifact_paths\n'
OLD_CALL = 'paths.resolve(record.converted.path, root)'
NEW_CALL = 'artifact_paths.converted_file(record.lensID, record.converted.path, root)'


#: Reviewed additions to analysis_workflow, each removed (or reverted) exactly
#: once before the AST comparison; anything else in the module must match the
#: base. P6 adds one independent descriptive report. Waves 2 and 3 (reviewed,
#: approved 2026-10-05) add outcome-coverage.json: the outcomes that reached
#: the effect rows and those the run could not produce, computed read-only from
#: the records and the finished rows; and the exclusion-pin refusal's repair
#: text is now spelled for the client that shows it. On 2026-10-12 (reviewed,
#: approved) each pooled effect row records its unit, "item" or "transcript",
#: in the column stratified rows already filled, so no reader has to infer it.
#: No existing endpoint or statistic body changes. On 2026-10-17 (reviewed,
#: approved) an opt-in `reread_choices`, off by default, re-reads stored
#: choices with the current parser in memory and stamps choice-reread.json;
#: without it the analysis is unchanged. On 2026-10-22 (reviewed, approved)
#: the epoch guard's call carries `--reread-choices` into its refusal's repair,
#: so following the repair re-reads too; no statistic or input changes. On
#: 2026-10-25 (reviewed, approved) the source run is chosen and read through
#: source_snapshot: the default is the newest COMPLETED run (an unfinished one
#: only when none has completed, with a warning), the records are parsed from
#: the same bytes exactly as before, and source-snapshot.json records the
#: source's status, record count, and the SHA-256 of those bytes, so a reader
#: can tell a checkpoint's analysis from the finished run's. No statistic,
#: endpoint, or record changes.
#: On 2026-12-20 (reviewed, approved; second review of 2026-12-19, finding E1)
#: analyze reads a reasoning record's ANSWER where it used to read the whole
#: reply: the run's facts are read once (answer_reading.RunFacts.for_run);
#: the numeric rescue re-parses each unparsed record's answer, and leaves a
#: record with no answer unparsed; the attention-check exclusion is handed
#: the same facts; and, without --reread-choices, a reasoning run whose
#: stored choices carry no answer status gets one advisory line, logged and
#: appended to advisories.txt. A study that does not reason is read exactly
#: as before (answer_reading.of_record returns its whole output), and no
#: statistic body changes. Behaviour in Server/tests/test_answer_reading.py
#: and Server/tests/test_answer_reading_followups.py.
ANALYSIS_WORKFLOW_CHANGES = (
    ("""            row.modality = modalities.get(condition, "")
            # What one difference is, recorded rather than left for readers.
            row.unit = "transcript" if clustered else "item"
            rows.append(row)""",
     """            row.modality = modalities.get(condition, "")
            rows.append(row)"""),
    ("""    from . import instrumentation_evidence
    if any('probeMeasurements' in r or 'interventionDecisions' in r for r in records):
        with open(os.path.join(out, 'instrumentation-summary.json'), 'w', encoding='utf-8') as handle:
            json.dump(instrumentation_evidence.summarize(records), handle, indent=2, sort_keys=True, allow_nan=False)

""", ''),
    ("""from .analysis_endpoints import (MARKER_DENSITY_NOT_RECORDED,
    condition_modalities, endpoint_values, key_records_by_transcript,
    marker_density_concepts, marker_density_not_recorded, outcome_coverage,
    promotion_decisions, stratified_effect_rows, transcript_level_diffs)
""", """from .analysis_endpoints import (condition_modalities, endpoint_values,
    key_records_by_transcript, promotion_decisions, stratified_effect_rows,
    transcript_level_diffs)
"""),
    ("""    otherwise derive), the outcome list with each outcome's definition in
    words and anything this engine could not produce (outcome-coverage.json),
    and the promoted-movers funnel artifact for
""", """    otherwise derive), and the promoted-movers funnel artifact for
"""),
    ("""    concepts_without_marker_density = marker_density_not_recorded(
        records, [concept.name for concept in manifest.concepts])
""", ''),
    ("repair=exclusions_mod.pin_required_repair())",
     "repair=exclusions_mod.PIN_REQUIRED_REPAIR)"),
    ("""    coverage = outcome_coverage(
        [row.endpoint for row in rows + stratified_rows],
        marker_concepts=marker_density_concepts(records),
        not_available=[(f"{concept}MarkerDensity", "markerDensity",
                        MARKER_DENSITY_NOT_RECORDED)
                       for concept in concepts_without_marker_density])
    with open(os.path.join(out, "outcome-coverage.json"), "w",
              encoding="utf-8") as handle:
        json.dump(coverage, handle, indent=2, sort_keys=True)
    for entry in coverage["outcomes"]:
        if entry["status"] == "notAvailable":
            _log(f"{entry['name']}: {entry['reason']}")
""", ''),
    ("from . import (choice_deltas, choice_reread, judicial, lifecycle_gates, paths,\n               source_snapshot, turn_endpoint)\n",
     "from . import choice_deltas, judicial, lifecycle_gates, paths, turn_endpoint\n"),
    ("    run_dir = source_snapshot.choose_source(name, root, source_run, log=_log)\n",
     "    run_dir = source_run or latest_run(name, root)\n"),
    ("    records, snapshot_stamp = source_snapshot.read_generations(run_dir)\n",
     """    records = []
    with open(os.path.join(run_dir, "generations.jsonl"), encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
"""),
    ("    source_snapshot.write(out, snapshot_stamp)\n", ''),
    ("            adjudicated_endpoint: str | None = None,\n            reread_choices: bool = False) -> str:",
     "            adjudicated_endpoint: str | None = None) -> str:"),
    ("""    # Opt-in choice re-read (--reread-choices): every stored parsedChoice is
    # read again from its stored reply, in memory, before any exclusion or
    # endpoint reads it; stamped in choice-reread.json (see choice_reread).
    choice_reread_stamp = None
    if reread_choices:
        records, choice_reread_stamp = choice_reread.for_analysis(
            run_dir, records, root, study=name, log=_log)
""",
     ''),
    ("    if choice_reread_stamp is not None:\n        choice_reread.write_stamp(out, choice_reread_stamp)\n",
     ''),
    ("        allow_unverified_epoch=allow_unverified_epoch,\n"
     "        repair_flags=(\"--reread-choices\",) if reread_choices else ())",
     "        allow_unverified_epoch=allow_unverified_epoch)"),
    ("""    # How this run's reasoning records are read where they do not carry
    # their own answer (``answer_reading``): the run's facts, read once and
    # handed to every reader below that scores the answer.
    from . import answer_reading
    answer_facts = answer_reading.RunFacts.for_run(manifest.raw, root)
    # A reasoning run's stored choices that an older engine read from the
    # whole reply, reasoning included: analyze reads them as stored unless
    # the re-read is asked for, and says so. Advisory only: nothing is
    # overwritten or refused.
    reread_advisory = (None if reread_choices else
                       answer_reading.stored_choices_advisory(records, answer_facts))
    if reread_advisory is not None:
        _log(f"ADVISORY: {reread_advisory}")
""", ''),
    ("""            reading = answer_reading.of_record(record, answer_facts)
            if reading.structured and not reading.has_answer:
                continue
            fresh = rescue_parse(reading.text())
""", """            fresh = rescue_parse(record.get("output") or "")
"""),
    ("""            records, exclusion_rules, checks, facts=answer_facts)
""", """            records, exclusion_rules, checks)
"""),
    ("""    if reread_advisory is not None:
        # Stamped where every run's advisories are (``advisories.txt``),
        # appended like the others.
        with open(os.path.join(out, "advisories.txt"), "a",
                  encoding="utf-8") as handle:
            handle.write(reread_advisory + "\\n")
""", ''),
)

#: Reviewed additions to optvec_interpret, each removed exactly once before
#: the AST comparison; anything else in the module must match the base.
#: Public issue #24 (reviewed, approved 2026-12-10): the generations stage can
#: sample. Two config fields, temperature (default 0) and samplesPerPrompt
#: (default 1). Above temperature 0 each prompt gets that many generations
#: per dose, each seeded by sampling.derive_seed inside
#: sampling.seeded_generation, the rule and the scope a measured study's
#: sampled record uses, and each record carries its seed and sample index.
#: At temperature 0, the default, the stage generates and records what it
#: did before. No other stage, and no existing statistic, changes.
OPTVEC_INTERPRET_CHANGES = (
    ('4. **Steered generations** — generations on a pinned probe battery at α=0\n   and each declared multiple, through the deployed injection path. Greedy\n   unless the config sets a ``temperature`` above 0, when each prompt gets\n   ``samplesPerPrompt`` seeded draws per dose (public issue #24).\n',
     '4. **Steered generations** — greedy generations on a pinned probe battery at\n   α=0 and each declared multiple, through the deployed injection path.\n'),
    ('import math\n',
     ''),
    ('from . import gemma_scope, paths, prompt_render, sampling, scoring, truncation_gate\nfrom .generate import CellInjection, generate, resolve_sampling\n',
     'from . import gemma_scope, paths, prompt_render, scoring, truncation_gate\nfrom .generate import CellInjection, generate\n'),
    ('    "temperature": "temperature", "samplesPerPrompt": "samples_per_prompt",\n',
     ''),
    ("    #: The generations stage's sampling (public issue #24). 0 decodes\n    #: greedily, one generation per prompt and dose, as the stage always\n    #: has. Above 0 each prompt gets ``samples_per_prompt`` seeded draws per\n    #: dose, the unsteered dose included. The self-explanation stage is\n    #: read greedily either way.\n    temperature: float = 0.0\n    samples_per_prompt: int = 1\n",
     ''),
    ('        temperature = self.temperature\n        try:\n            if (isinstance(temperature, bool)\n                    or not isinstance(temperature, (int, float))):\n                raise ValueError\n            # A whole number too large to be a float is refused like any\n            # other, and a negative zero is zero.\n            temperature = float(temperature) + 0.0\n            if not math.isfinite(temperature) or temperature < 0:\n                raise ValueError\n        except (ValueError, OverflowError):\n            try:\n                got = repr(self.temperature)\n            except ValueError:     # a whole number too long to print\n                got = "a whole number too large to read"\n            raise OptVecInterpretConfigError(\n                "temperature must be a number, 0 or more (0 decodes greedily, "\n                f"the default) — got {got if len(got) <= 40 else got[:40] + \'…\'}"\n            ) from None\n        self.temperature = temperature\n        samples = self.samples_per_prompt\n        if (isinstance(samples, bool) or not isinstance(samples, int)\n                or samples < 1):\n            raise OptVecInterpretConfigError(\n                "samplesPerPrompt must be a whole number, 1 or more — got "\n                f"{samples!r}")\n        if samples > 1 and self.temperature <= 0:\n            # The rule of public issue #9, here: greedy decoding draws no\n            # random number, so N samples would be N copies of one response\n            # and a reader would count them as N observations.\n            raise OptVecInterpretConfigError(\n                f"samplesPerPrompt is {samples} at temperature 0, where "\n                "decoding is greedy and every sample gives the same response. "\n                "Set a temperature above 0 to sample, or leave "\n                "samplesPerPrompt at 1")\n        if self.temperature > 0:\n            # A seed is derived from the dose\'s condition name, so two doses\n            # that share a name would draw the same samples: one set written\n            # twice and read as two. Greedy doses were never checked and are\n            # not now.\n            named: dict = {}\n            for multiple in multiples:\n                name = f"alpha-{_condition_suffix(multiple)}"\n                if name in named:\n                    raise OptVecInterpretConfigError(\n                        f"alphaMultiples {named[name]:g} and {multiple:g} are "\n                        f"both the condition {name!r}, so when sampling they "\n                        "would draw the same samples. Name each dose once")\n                named[name] = multiple\n',
     ''),
    ('def seed_identity(inputs: dict) -> str:\n    """The identity a sampled interpretation derives its seeds from: the\n    SHA-256 of its inputs\' canonical JSON. It stands where a measured study\'s\n    experiment hash stands in :func:`sampling.derive_seed`."""\n    blob = json.dumps(inputs, sort_keys=True, separators=(",", ":"),\n                      ensure_ascii=False)\n    return hashlib.sha256(blob.encode("utf-8")).hexdigest()\n\n\ndef seed_identity_inputs(model, target: OptVecTarget,\n                         config: OptVecInterpretConfig) -> dict:\n    """What a draw is a draw OF: the model, the vector, how a prompt is\n    rendered, the temperature, and the config\'s own ``seed`` (change it to\n    draw another set). Deliberately not the sample count, the doses, or the\n    token cap. Asking for more samples or another dose leaves every record\n    already drawn as it was, and under another cap each record keeps its\n    seed. The vector is in it, so the\n    unsteered samples of two interpretations are separate draws, not one\n    set of samples written twice."""\n    return {\n        "runType": RUN_TYPE,\n        "modelID": target.artifact.sidecar.modelID,\n        "modelRevision": getattr(model, "revision", None),\n        "artifactTensorSHA256": target.artifact.tensor_sha256,\n        "layer": target.layer,\n        "alphaAbsolute": float(target.alpha_absolute),\n        "promptMode": config.prompt_mode,\n        "systemPromptHash": sha256_text(config.system_prompt),\n        "qwenThinkingEnabled": bool(config.qwen_thinking_enabled),\n        "temperature": float(config.temperature),\n        "seed": int(config.seed),\n    }\n\n\n',
     ''),
    ('    """Generations on every probe prompt at α=0 and each multiple, through\n    the DEPLOYED injection path (``generate`` + ``CellInjection``) — the same\n    call the study runner makes, so a transcript here is commensurable with a\n    transcript in a run.\n',
     '    """Greedy generations on every probe prompt at α=0 and each multiple,\n    through the DEPLOYED injection path (``generate`` + ``CellInjection``) —\n    the same call the study runner makes, so a transcript here is commensurable\n    with a transcript in a run.\n'),
    ("\n    Greedy at temperature 0, the default: one generation per prompt and\n    dose. Above 0 (public issue #24) each prompt gets ``samplesPerPrompt``\n    draws per dose, the unsteered dose included, each seeded as a measured\n    study seeds a sampled record: :func:`sampling.derive_seed` over this\n    interpretation's :func:`seed_identity`, the dose's condition name, the\n    prompt ID, and the sample index, inside the same generation-local scope\n    (:func:`sampling.seeded_generation`). The condition is in the\n    derivation, so the doses draw separate streams, as a study's conditions\n    do: compare doses as rates over a prompt's samples, never sample against\n    sample.\n",
     ''),
    ('    sampled = config.temperature > 0\n    identity = None\n    if sampled:\n        identity_inputs = seed_identity_inputs(model, target, config)\n        identity = seed_identity(identity_inputs)\n',
     ''),
    ("        # Greedy unless the config asks to sample. A sampled record states\n        # the top-p and top-k in effect, the checkpoint's own, as a study's\n        # does (``resolve_sampling``): what generation used, never implicit.\n        # At temperature 0 this is the greedy block the stage always wrote:\n        # temperature 0.0, doSample false, topP and topK null.\n        **resolve_sampling(model, config.temperature),\n",
     '        # Greedy by construction: an interpretation battery that sampled would\n        # make every transcript a draw rather than a reading of the vector.\n        "temperature": 0.0, "doSample": False, "topP": None, "topK": None,\n'),
    ('            prompt_id = f"probe-{index + 1}"\n            # One greedy generation, or the declared number of seeded draws.\n            # Seeded PER RECORD, and generation-local, exactly as a study\'s\n            # sampled record is: nothing else that draws random numbers can\n            # move a record\'s stream, and the process state is put back.\n            draws = ([(sample, sampling.derive_seed(identity, condition,\n                                                    prompt_id, sample))\n                      for sample in range(config.samples_per_prompt)]\n                     if sampled else [(None, None)])\n            for sample_index, seed in draws:\n                token_ids: list = []\n                with sampling.seeded_generation(config.temperature, seed):\n                    text = generate(\n                        model, prompt,\n                        model_id=target.artifact.sidecar.modelID,\n                        max_tokens=config.max_tokens,\n                        temperature=config.temperature,\n                        injections=injections,\n                        prompt_mode=config.prompt_mode,\n                        system_prompt=config.system_prompt,\n                        qwen_thinking_enabled=config.qwen_thinking_enabled,\n                        token_ids_out=token_ids)\n                outputs.append(text)\n                records.append({\n                    **common,\n                    "condition": condition,\n                    "interventionState": ("baseline" if multiple == 0.0\n                                          else "steered"),\n                    "alphaMultiple": float(multiple),\n                    "alphaAbsolute": float(multiple) * target.alpha_absolute,\n                    "promptIndex": index,\n                    "promptID": prompt_id,\n                    "prompt": prompt,\n                    "output": text,\n                    "wordCount": scoring.word_count(text),\n                    "distinct2": scoring.distinct_bigram_ratio(text),\n                    # A probe transcript that hit the cap is a cut-off reading\n                    # of the vector, not a short one — and at high α that is\n                    # exactly the regime where truncation gets common. Stamped\n                    # like every other generation record\'s.\n                    truncation_gate.RECORD_KEY: truncation_gate.finish_reason(\n                        token_ids, max_tokens=config.max_tokens,\n                        stop_ids=truncation_gate.stop_token_ids(model)),\n                    # Only a sampled record has a seed and an index: a greedy\n                    # record is written key for key as it always was.\n                    **({"sampleIndex": sample_index, "seed": seed,\n                        "seedPolicy": sampling.DERIVED_SHA256}\n                       if sampled else {}),\n                })\n',
     '            token_ids: list = []\n            text = generate(\n                model, prompt, model_id=target.artifact.sidecar.modelID,\n                max_tokens=config.max_tokens, temperature=0.0,\n                injections=injections, prompt_mode=config.prompt_mode,\n                system_prompt=config.system_prompt,\n                qwen_thinking_enabled=config.qwen_thinking_enabled,\n                token_ids_out=token_ids)\n            outputs.append(text)\n            records.append({\n                **common,\n                "condition": condition,\n                "interventionState": ("baseline" if multiple == 0.0\n                                      else "steered"),\n                "alphaMultiple": float(multiple),\n                "alphaAbsolute": float(multiple) * target.alpha_absolute,\n                "promptIndex": index,\n                "promptID": f"probe-{index + 1}",\n                "prompt": prompt,\n                "output": text,\n                "wordCount": scoring.word_count(text),\n                "distinct2": scoring.distinct_bigram_ratio(text),\n                # A probe transcript that hit the cap is a cut-off reading of\n                # the vector, not a short one — and at high α that is exactly\n                # the regime where truncation gets common. Stamped like every\n                # other generation record\'s.\n                truncation_gate.RECORD_KEY: truncation_gate.finish_reason(\n                    token_ids, max_tokens=config.max_tokens,\n                    stop_ids=truncation_gate.stop_token_ids(model)),\n            })\n'),
    ('            **({"recordCount": len(outputs)} if sampled else {}),\n',
     ''),
    ('            log(f"probe battery at {multiple}×: {len(outputs)} generation(s)")\n\n    if sampled:\n        # Two draws differ whether or not the vector did anything, so the\n        # count of prompts whose transcript changed is left null and said so.\n        return records, {\n            "promptCount": len(prompts),\n            "recordCount": len(records),\n            "instrument": "sampled generation through the deployed "\n                          "CellInjection path (experiment.generate), "\n                          f"temperature {config.temperature:g}, "\n                          f"{config.samples_per_prompt} per prompt and dose",\n            "temperature": float(config.temperature),\n            "samplesPerPrompt": config.samples_per_prompt,\n            "seedPolicy": sampling.DERIVED_SHA256,\n            "seedIdentity": identity,\n            "seedIdentityInputs": identity_inputs,\n            "seedDerivation": "sampling.derive_seed(seedIdentity, condition, "\n                              "promptID, sampleIndex)",\n            "changedFromBaselineNote": (\n                "not counted when sampling: two draws differ whether or not "\n                "the vector moved anything. Compare doses as rates over each "\n                "prompt\'s samples."),\n            "doses": per_dose}\n',
     '            log(f"probe battery at {multiple}×: {len(prompts)} generation(s)")\n'),
    ('                           "need a pinned probe battery"\n                           + (". The config\'s temperature and "\n                              "samplesPerPrompt were not used: nothing was "\n                              "sampled" if config.temperature > 0 else "")}\n',
     '                           "need a pinned probe battery"}\n'),
    ('                         dtype=dtype_name,\n                         # Sampling is stated only by a run that had prompts\n                         # to sample, so a greedy run\'s stamp is the one it\n                         # always wrote, and so is the stamp of a run with no\n                         # probe battery, whatever its config asked for.\n                         **({"temperature": config.temperature,\n                             "samples_per_item": config.samples_per_prompt,\n                             "seed_policy": sampling.DERIVED_SHA256}\n                            if config.temperature > 0 and prompts\n                            else {"temperature": 0.0}),\n                         notes=notes)\n',
     '                         dtype=dtype_name, temperature=0.0, notes=notes)\n'),
    ('    "seed_identity", "seed_identity_inputs",\n',
     ''),
)

#: Approved by the maintainer 2026-12-21 (J-lens token directions as attachable pinned
#: artifacts): family_report names their family "J-lens" instead of reporting
#: the method as unrecognized. One mapping entry; no statistic, column, or
#: discovery rule changes.
FAMILY_REPORT_CHANGES = (
    ('    "gemmaScopeSAE": "SAE",\n    "jlensTokenDirection": "J-lens",\n',
     '    "gemmaScopeSAE": "SAE",\n'),
)

#: Reviewed wording changes in other owners (approved by the maintainer,
#: 2026-10-23): researcher-facing text states facts instead of citability
#: verdicts ("citable", "not citable evidence"). Each is removed exactly once
#: before the AST comparison, and the whole module must ALSO differ from the
#: base only in string literals (check_wording_only), so no statement, value,
#: name, or control flow can change under this exception.
OWNER_WORDING_CHANGES = {
    'optvec_eval': (
        ("""                        "config. eval.json screens the vector on the test "
                        "split; a confirm-style behavioral study with this "
                        "vector attached as a pinned artifact measures the "
                        "behavior in a frozen study.",""",
         """                        "config. eval.json is screen-grade evidence — citable "
                        "numbers come from a confirm-style behavioral study "
                        "with this vector attached as a pinned artifact.","""),
    ),
    'optvec_jspace': (
        ("""                       "exploratory analysis: the lens's numerics are not "
                       "verified on this runtime")""",
         """                       "exploratory analysis, not citable evidence")"""),
    ),
    'sae_qualification': (
        ('roster records the outcome with no qualification evidence behind it; ',
         'roster records the outcome with no citable evidence behind it; '),
    ),
    'sae_candidates': (
        ('labels are regenerated, so the snapshot is the only stable ',
         'labels are regenerated, so the snapshot is the only citable '),
    ),
}


def tree(source):
    return ast.dump(ast.parse(source), include_attributes=False)


#: The record reading analysis_workflow delegates to since 2026-10-25
#: (reviewed, approved): source_snapshot parses the source's records and
#: stamps the bytes it parsed. It has no base revision to compare against, so
#: the functions that decide which run is read and which of its records are
#: parsed are pinned by their source text, with the docstring,
#: comments, and whitespace normalized away (text rather than ast.dump, whose
#: output differs between Python versions): a change to which records an
#: analysis reads trips this audit, and a reviewed change updates the digest.
#: On 2026-12-07 (reviewed; the new digest for latest_completed_run approved)
#: latest_completed_run finds and orders a study's runs through one rule that
#: the fallback and the results export use too: a run folder numbered within
#: its millisecond (-run-2, -run-10) is admitted, the number is compared as a
#: number, and a folder whose own files name another study is not read. The
#: rule's four functions hold the folder matching and the ordering that
#: latest_completed_run's own body held before, so they are pinned beside it,
#: and so are the names that say which folders are runs
#: (SOURCE_SNAPSHOT_CONSTANTS): the literal "-exp-<name>-run" stood inside
#: the pinned body, and a function's digest does not see a module constant.
#: Additions, so that this audit covers what it covered before. Also on
#: 2026-12-07 (reviewed; the new digest for run_order approved) the stamp is
#: compared as its time, whichever engine spelled it (stamp_time, pinned
#: with the rest), so runs made by both engines stand in the order they
#: were made in. The rule
#: picks which run folder is read and does no arithmetic on a record; status,
#: the record parsing, and choose_source are unchanged.
SOURCE_SNAPSHOT_PINNED = {
    # Which records of the source are parsed, and the stamp of those bytes.
    '_parse': '40492f431001ffb64e31f4f2533d5afd7125b527f6466b4d7bc9cd8db8317e50',
    'read_generations': '858ac1be46ff16baebd176418d8faf52c196a810fe85e0bf1f3cc45276f4c289',
    # Which run is read: its status, the newest completed run, the choice.
    'status': 'cfb10a9d3488db900c0e7597c07c70673331be4ddff25128fafaccf7f59b6a04',
    'latest_completed_run': '0c02623546324685615def1f7204ded165d1a6a235bd45b39511b83540b5ac5f',
    'choose_source': 'ca54d5672f5b0bcedf9ebc515ca1ce883029bde42745cb715a7e90dc1cd4030b',
    # Which folders are a study's runs, and which of them is newest.
    'stamp_time': 'd649e655cac2d7ccb225c28d119489d7a62591a95fbf5b8f7c8a04612209ea90',
    'run_order': '089e7d4b6453bc25d3a1b1051ceb0cbafbd791ca5160ca81405d9e3d07680b18',
    'newest_first': '7eed10aab7f7b3405249263a31906e42135db98825190fb7eb3e0946f19f0788',
    'run_study': 'a6e029a4caed77dbee615ead33d3587399118c96df1cadf2ebbae37ce3ea67cb',
    'study_runs': 'b43b74be50876f175031ba650c8478f15e5de67e411000c8ea01f9c5a216f2c9',
}


def function_digest(source, name):
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    segment = ast.get_source_segment(source, node)
    first = node.body[0]
    if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)):
        segment = segment.replace(ast.get_source_segment(source, first), '', 1)
    lines = segment.splitlines(keepends=True)
    comments = [token for token in tokenize.generate_tokens(io.StringIO(segment).readline)
                if token.type == tokenize.COMMENT]
    for token in reversed(comments):
        (row, start), (_, end) = token.start, token.end
        lines[row - 1] = lines[row - 1][:start] + lines[row - 1][end:]
    text = ' '.join(''.join(lines).split())
    return hashlib.sha256(text.encode()).hexdigest()


#: The module constants the run rule reads, each with the source text of its
#: value: which last part of a folder's name makes it a run, and which kinds
#: an analysis and an export admit when no run is named.
SOURCE_SNAPSHOT_CONSTANTS = {
    'ORDINARY_RUN': '"run"',
    'MAC_PANEL_RUN': '"multi-agent-run"',
    'RUN_KINDS_ANALYZED': '(ORDINARY_RUN,)',
    'RUN_KINDS_EXPORTED': '(ORDINARY_RUN, MAC_PANEL_RUN)',
}


def constant_sources(source, name):
    """The source text of every module-level value assigned to ``name``."""
    found = []
    for node in ast.parse(source).body:
        targets = (node.targets if isinstance(node, ast.Assign)
                   else [node.target] if isinstance(node, (ast.AnnAssign, ast.AugAssign))
                   else [])
        if any(isinstance(target, ast.Name) and target.id == name for target in targets):
            found.append(ast.get_source_segment(source, node.value) if node.value else None)
    return found


def check_source_snapshot(source):
    for name, expected in SOURCE_SNAPSHOT_PINNED.items():
        assert function_digest(source, name) == expected, (
            f'source_snapshot.{name} changed: it decides which records an analysis reads')
    for name, expected in SOURCE_SNAPSHOT_CONSTANTS.items():
        assert constant_sources(source, name) == [expected], (
            f'source_snapshot.{name} changed: it decides which folders are a study\'s runs')


def literals_blanked(source):
    """The module's AST with every string literal emptied: equal for two
    sources exactly when they differ only in string text."""
    parsed = ast.parse(source)
    for node in ast.walk(parsed):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            node.value = ''
    return ast.dump(parsed, include_attributes=False)


def check_wording_only(name, before, after):
    """A declared wording change: the declared pairs revert to the base, and
    nothing but string literals differs anywhere in the module."""
    changes = OWNER_WORDING_CHANGES[name]
    for new, _ in changes:
        assert after.count(new) == 1, f'Declared {name} wording change missing or altered: ' + new.strip().splitlines()[0]
    assert literals_blanked(after) == literals_blanked(before), name + ' changed more than string literals'
    assert tree(without_declared_changes(after, changes)) == tree(before), name + ' changed scientific AST'


def without_declared_changes(after, changes, name='analysis_workflow'):
    """Remove each declared change exactly once; refuse when one is missing or altered."""
    for new, old in changes:
        assert after.count(new) == 1, f'Declared {name} change missing or altered: ' + new.strip().splitlines()[0]
        after = after.replace(new, old)
    return after


def check_analysis_workflow(before, after):
    assert tree(before) == tree(without_declared_changes(after, ANALYSIS_WORKFLOW_CHANGES)), \
        'analysis_workflow changed scientific AST'


def check_lens(before, after):
    """Require the intended substitutions and permit only those changes."""
    count = before.count(OLD_CALL)
    assert count > 0, 'Baseline has no declared resolver call'
    assert after.count(LENS_IMPORT) == 1, 'Expected one artifact_paths import'
    assert after.count(NEW_CALL) == count, 'Expected every declared resolver substitution'
    assert OLD_CALL not in after, 'An original resolver call remains'
    normalized = after.replace(LENS_IMPORT, '').replace(NEW_CALL, OLD_CALL)
    assert tree(normalized) == tree(before), 'Changes beyond the declared resolver substitution/import'


def must_refuse(before, changed, label):
    try:
        check_lens(before, changed)
    except AssertionError:
        return
    raise AssertionError('Negative control was accepted: ' + label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='6a94a8f')
    args = parser.parse_args()

    def read(name, family):
        path = f'Server/steerlab_server/{family}/{name}.py'
        before = subprocess.check_output(['git', 'show', args.base + ':' + path], cwd=ROOT, text=True)
        return before, (ROOT / path).read_text()

    for name in OWNER_MODULES:
        before, after = read(name, 'experiment')
        if name == 'analysis_workflow':
            check_analysis_workflow(before, after)
            # Mutation controls through the SAME gate: an altered declared
            # change, and a changed existing statistic body, are both refused.
            for label, mutant in (
                    ('altered coverage rows', after.replace('rows + stratified_rows]', 'rows]', 1)),
                    ('altered unit stamp', after.replace('"transcript" if clustered else "item"', '"item"', 1)),
                    ('re-read on by default', after.replace('reread_choices: bool = False', 'reread_choices: bool = True', 1)),
                    ('re-read without its gate', after.replace('    if reread_choices:\n        records, choice_reread_stamp', '    if True:\n        records, choice_reread_stamp', 1)),
                    ('removed repair change', after.replace('pin_required_repair()', 'PIN_REQUIRED_REPAIR', 1)),
                    ('snapshot stamp not written', after.replace('    source_snapshot.write(out, snapshot_stamp)\n', '', 1)),
                    ('source chosen without its admission', after.replace('source_snapshot.choose_source(name, root, source_run, log=_log)', 'source_run or latest_run(name, root)', 1)),
                    ('changed existing body', after.replace('    stratified_rows: list = []', '    stratified_rows: list = [None]', 1))):
                assert mutant != after, 'Mutation control did not apply: ' + label
                try:
                    check_analysis_workflow(before, mutant)
                except AssertionError:
                    continue
                raise AssertionError('Negative control was accepted: ' + label)
            after = without_declared_changes(after, ANALYSIS_WORKFLOW_CHANGES)
        elif name == 'optvec_interpret':
            assert tree(before) == tree(without_declared_changes(after, OPTVEC_INTERPRET_CHANGES, 'optvec_interpret')), \
                'optvec_interpret changed scientific AST'
            # Mutation controls through the SAME gate: sampling on by default,
            # an unseeded draw, a greedy record given a seed, and a changed
            # existing body are each refused.
            for label, mutant in (
                    ('sampling on by default', after.replace('    temperature: float = 0.0\n', '    temperature: float = 0.7\n', 1)),
                    ('a draw outside the seeded scope', after.replace('with sampling.seeded_generation(config.temperature, seed):', 'with sampling.seeded_generation(0.0, seed):', 1)),
                    ('a seed that leaves out the dose', after.replace('sampling.derive_seed(identity, condition,', "sampling.derive_seed(identity, '',", 1)),
                    ('a greedy record given a seed', after.replace('"seedPolicy": sampling.DERIVED_SHA256}\n                       if sampled else {}),', '"seedPolicy": sampling.DERIVED_SHA256}),', 1)),
                    ('several samples allowed at temperature 0', after.replace('if samples > 1 and self.temperature <= 0:', 'if False:', 1)),
                    ('changed existing body', after.replace('DEFAULT_LOGIT_LENS_TOP_K = 50', 'DEFAULT_LOGIT_LENS_TOP_K = 51', 1))):
                assert mutant != after, 'Mutation control did not apply: ' + label
                try:
                    assert tree(before) == tree(without_declared_changes(mutant, OPTVEC_INTERPRET_CHANGES, 'optvec_interpret'))
                except AssertionError:
                    continue
                raise AssertionError('Negative control was accepted: ' + label)
            after = without_declared_changes(after, OPTVEC_INTERPRET_CHANGES, 'optvec_interpret')
        elif name == 'family_report':
            # Mutation controls through the SAME gate: a different label, and
            # a changed existing mapping, are both refused.
            for label, mutant in (
                    ('altered J-lens label', after.replace('"jlensTokenDirection": "J-lens"', '"jlensTokenDirection": "SAE"', 1)),
                    ('changed existing mapping', after.replace('"optvec": "OptVec"', '"optvec": "J-lens"', 1))):
                assert mutant != after, 'Mutation control did not apply: ' + label
                try:
                    assert tree(before) == tree(without_declared_changes(mutant, FAMILY_REPORT_CHANGES, 'family_report'))
                except AssertionError:
                    continue
                raise AssertionError('Negative control was accepted: ' + label)
            after = without_declared_changes(after, FAMILY_REPORT_CHANGES, 'family_report')
        elif name in OWNER_WORDING_CHANGES:
            check_wording_only(name, before, after)
            # Mutation controls through the SAME gate: a declared change that
            # is missing, and a change beyond string text, are both refused.
            new, old = OWNER_WORDING_CHANGES[name][0]
            for label, mutant in (
                    ('missing wording change', after.replace(new, old, 1)),
                    ('non-literal change', after + '\nAUDIT_NEGATIVE_CONTROL = True\n')):
                assert mutant != after, 'Mutation control did not apply: ' + label
                try:
                    check_wording_only(name, before, mutant)
                except AssertionError:
                    continue
                raise AssertionError('Negative control was accepted: ' + label + ' in ' + name)
            after = without_declared_changes(after, OWNER_WORDING_CHANGES[name])
        assert tree(before) == tree(after), name + ' changed scientific AST'
        assert tree(after + '\nAUDIT_NEGATIVE_CONTROL = True\n') != tree(before)
    print(f'{len(OWNER_MODULES)} scientific owner ASTs unchanged; negative controls passed.')

    snapshot = (ROOT / 'Server/steerlab_server/experiment/source_snapshot.py').read_text()
    check_source_snapshot(snapshot)
    for label, mutant in (
            ('blank lines parsed', snapshot.replace('        line = line.strip()\n        if line:\n            records.append',
                                                    '        line = line.strip()\n        if True:\n            records.append', 1)),
            ('status read after the bytes', snapshot.replace('    state = status(run_dir)\n', '', 1)
             .replace('"status": state,', '"status": status(run_dir),', 1)),
            ('an unfinished run preferred by default', snapshot.replace(
                'source_run or latest_completed_run(name, root) or latest_run(name, root)',
                'source_run or latest_run(name, root)', 1)),
            ("a run's number in its millisecond compared as text", snapshot.replace(
                'int(match.group(2) or 1)', "match.group(2) or ''", 1)),
            ("a run's stamp compared as text, not as its time", snapshot.replace(
                'return stamp_time(match.group(1)), int(', 'return match.group(1), int(', 1)),
            ("the Mac's spelling of a stamp not read as a time", snapshot.replace(
                'T([0-9]{9})Z)(?=-|', 'T([0-9]{9})Q)(?=-|', 1)),
            ("another study's run read", snapshot.replace(
                ' and run_study(directory) in (None, name)', '', 1)),
            ('a panel run analyzed by default', snapshot.replace(
                'RUN_KINDS_ANALYZED = (ORDINARY_RUN,)',
                'RUN_KINDS_ANALYZED = (ORDINARY_RUN, MAC_PANEL_RUN)', 1)),
            ('another folder name read as a run', snapshot.replace(
                'ORDINARY_RUN = "run"', 'ORDINARY_RUN = "sweep"', 1)),
            ('a kind reassigned after it is declared',
             snapshot + '\nRUN_KINDS_ANALYZED = RUN_KINDS_EXPORTED\n')):
        assert mutant != snapshot, 'Mutation control did not apply: ' + label
        try:
            check_source_snapshot(mutant)
        except AssertionError:
            continue
        raise AssertionError('Negative control was accepted: ' + label)
    print('source_snapshot record reading matches its pinned source; mutation controls passed.')

    for name in ('lens_store', 'qualification', 'g0'):
        before, after = read(name, 'jlens')
        check_lens(before, after)
        # Run mutations through the SAME gate, including its normalization.
        must_refuse(before, before, 'removed migration: ' + name)
        must_refuse(before, after.replace(NEW_CALL, NEW_CALL.replace(', root)', ', None)'), 1), 'wrong root: ' + name)
        check_lens(before, ast.unparse(ast.parse(after)) + '\n')
        changed = ast.parse(after)
        function = next(n for n in ast.walk(changed) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
        function.body.insert(0, ast.parse('raise RuntimeError("audit mutation")').body[0])
        must_refuse(before, ast.unparse(changed) + '\n', 'changed consumer body: ' + name)
    print('Three lens consumers contain the required relocation calls and only declared changes; mutation controls passed.')


if __name__ == '__main__':
    main()
