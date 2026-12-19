"""Managed J-lens probe over a prompt set: one model load, one lens build, one run.

The interactive probe (``steerlab-server jlens probe``, ``POST /api/jlens/probe``)
reads ONE prompt and loads the model in the serving process, which a cluster
controller never does. This operation reads a whole prompt set as one GPU job
through the managed science path: the plan prices every prompt before
submission, the queued child re-checks its inputs on the node, and the single
run directory comes home under custody with ``science-export`` and
``science-fetch``.

Per prompt the numbers are the probe's own. Every prompt goes through
``jlens.probe.plan_prompt`` and ``read_prompt`` under one ``ProbeSession``, so
the model loads once and the converted lens is re-hashed and its armed
Jacobians are placed on the device once, however many prompts there are.

Discovery, authoring and review import no GPU package: the review loads a
tokenizer from the local cache only when one is installed and cached, and
says so when it cannot.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from datetime import datetime, timezone

from . import diagnostic_archives as archives

OPERATION = 'jlens-probe-batch'
RUN_TYPE = 'jlens-probe-batch'
MANIFEST = 'probe-batch.json'
PROMPTS_DIRECTORY = 'prompts'
SCHEMA_VERSION = 1

#: The probe's own per-prompt ceiling, restated so review imports no torch.
#: A test pins it to ``jlens.probe.MAX_PROJECTIONS``.
MAX_PROJECTIONS = 200_000

#: Files the run writes: config, manifest and COMPLETED beside the prompts,
#: and four files per prompt (probe.json, two CSVs, config.json). Export
#: carries at most ``diagnostic_archives.MAX_FILES`` files.
RUN_FILES = 3
FILES_PER_PROMPT = 4
MAX_PROMPTS = (archives.MAX_FILES - RUN_FILES) // FILES_PER_PROMPT

#: Prompt ids name their result directories, so they are single portable
#: components. Two ids that differ only in case would collide on a
#: case-insensitive disk once the run comes home, so they are refused too.
PROMPT_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,99}')
MAX_PROMPT_FILE_BYTES = 64 * 1024**2

#: Prompts listed one by one in a review; the totals cover all of them.
REVIEW_PROMPTS_LISTED = 100

PROMPT_MODES = ('chatAssistant', 'rawCompletion')
DTYPES = {'bfloat16': 2, 'float16': 2, 'float32': 4, 'auto': None}

#: The stated walltime allowance, a formula: each full-vocabulary projection
#: reads the output head once and each transport reads one float32 Jacobian,
#: both at ``ASSUMED_BANDWIDTH``; the forward pass runs at ``ASSUMED_FLOPS``;
#: the converted lens is read twice (its hash, then its layers) at
#: ``ASSUMED_DISK_RATE``. The walltime rule's threefold margin then covers an
#: effective bandwidth down to about a third of the assumed one. The plan
#: takes the hidden size and vocabulary from the model's own cached config,
#: never from these notes; without them it states no walltime estimate.
#:
#: Calibration point, one recorded run on an A100-SXM4-80GB: a 27B hybrid
#: model in bfloat16, hidden 5120, all 63 source layers (float32 Jacobians of
#: about 6.6 GB), topK 20 with the companion, chat rendering, no agent, 12
#: prompts of 324 to 508 tokens (5,098 in all, 642,348 projections), read by
#: calling the single-prompt probe once per prompt. Its tokenizer's highest id
#: is 248,076, so the output head has at least 248,077 rows, about 2.54 GB in
#: bfloat16; the exact padded vocabulary is not recorded here, and 248,077 is
#: the lower bound used. The model load took 306 s and the prompts 2,347.5 s:
#: about 20 s of each call was the lens re-hash and Jacobian transfer a batch
#: pays once, and about 2.5 ms each projection (roughly 1,000 GB/s of head
#: reads per projection, about 700 GB/s over all the probing). With the true
#: head this formula gave 3,403 s at 500 GB/s and 3,773 s at 450 GB/s, whose
#: default walltimes (3:30:00 and 3:45:00) are 4.7 and 5.1 times the measured
#: 2,653.5 s job. At 650 GB/s it gives about 2,634 s, 1.12 times the measured
#: probing, and a default walltime of 2:45:00, 3.7 times the measured job.
#: The forward pass and per-cell top-k work are not modeled separately; on
#: that run they sit inside the per-projection allowance.
ASSUMED_BANDWIDTH = 650e9
ASSUMED_FLOPS = 50e12
ASSUMED_DISK_RATE = 200e6

#: The memory allowance beyond the itemized tensors: allocator fragmentation
#: and the device context.
MEMORY_HEADROOM = 0.10
MEMORY_CONTEXT_BYTES = 1024**3

#: Output size per stored value, conservative for ``json.dump(indent=2)``
#: and the two CSVs (see :func:`output_estimate`).
OUTPUT_SAFETY = 1.25


class ProbeBatchError(archives.Refusal):
    code = 'jlensProbeBatchRefused'
    repair_action = ('Correct the prompt set or probe settings named in the reason, '
                     'review a fresh plan, then submit its exact planSHA256.')


def _refuse(reason, repair=None):
    error = ProbeBatchError(reason)
    if repair:
        error.repair_action = repair
    return error


def _count(value, key, *, minimum):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise _refuse(f'{key} must be an integer of at least {minimum}.')
    return value


@dataclass(frozen=True)
class ProbeBatchConfig:
    modelID: str
    revision: str
    lensID: str
    prompts: dict
    layers: list[int] | None = None
    allLayers: bool = False
    topK: int = 10
    pin: list[str] | None = None
    pinIDs: list[int] | None = None
    directions: list[str] | None = None
    positionStride: int = 1
    maxTokens: int | None = None
    variantPath: str | None = None
    promptMode: str | None = None
    systemPrompt: str | None = None
    dtype: str = 'bfloat16'
    device: str | None = None

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise _refuse('The batch probe config must be a JSON object.')
        unknown = sorted(set(value) - set(cls.__dataclass_fields__))
        if unknown:
            raise _refuse('Unknown batch probe config key(s): ' + ', '.join(unknown) + '.',
                          'Use only the documented jlens-probe-batch fields.')
        missing = [key for key in ('modelID', 'revision', 'lensID', 'prompts') if key not in value]
        if missing:
            raise _refuse('Name the model, its exact revision, the lens, and the prompt set (missing: '
                          + ', '.join(missing) + ').')
        value = dict(value)
        for key in ('modelID', 'revision', 'lensID'):
            if not isinstance(value[key], str) or not value[key].strip():
                raise _refuse(f'{key} must be a nonempty string.')
            value[key] = value[key].strip()
        if len(archives.parts(value['lensID'])) != 1:
            raise _refuse('lensID names a registered lens, not a file path.')
        prompts = value['prompts']
        if (not isinstance(prompts, dict) or set(prompts) != {'path', 'sha256'}
                or not isinstance(prompts['sha256'], str) or not re.fullmatch('[0-9a-f]{64}', prompts['sha256'])):
            raise _refuse('prompts needs a workspace-relative path and the SHA-256 of its bytes.')
        archives.parts(prompts['path'])
        value['prompts'] = dict(prompts)
        if value.get('layers') is not None:
            layers = value['layers']
            if not isinstance(layers, list) or not layers or not all(
                    not isinstance(x, bool) and isinstance(x, int) and x >= 0 for x in layers):
                raise _refuse('layers must be a nonempty list of fitted source-layer numbers; '
                              'omit it for the lens default.')
            value['layers'] = sorted(set(layers))
        if not isinstance(value.get('allLayers', False), bool):
            raise _refuse('allLayers must be true or false.')
        if value.get('allLayers') and value.get('layers') is not None:
            raise _refuse('Choose layers or allLayers, not both.')
        _count(value.get('topK', 10), 'topK', minimum=0)
        _count(value.get('positionStride', 1), 'positionStride', minimum=1)
        if value.get('maxTokens') is not None:
            _count(value['maxTokens'], 'maxTokens', minimum=1)
        for key, kind in (('pin', str), ('pinIDs', int), ('directions', str)):
            # Absent and empty are the same request: the effective config
            # always carries the list.
            items = value[key] = [] if value.get(key) is None else value[key]
            if not isinstance(items, list) or not all(
                    isinstance(x, kind) and not isinstance(x, bool) for x in items):
                raise _refuse(f'{key} must be a list of '
                              + ('token ids.' if kind is int else 'nonempty strings.'))
            if kind is str and not all(x.strip() for x in items):
                raise _refuse(f'{key} entries must be nonempty.')
            if kind is int and any(x < 0 for x in items):
                raise _refuse('pinIDs must be nonnegative token ids.')
        for reference in value.get('directions') or []:
            archives.parts(reference)
        if len(set(value.get('directions') or [])) != len(value.get('directions') or []):
            raise _refuse('List each direction once.')
        if value.get('variantPath') is not None:
            if not isinstance(value['variantPath'], str):
                raise _refuse('variantPath names an agent JSON file in the workspace.')
            archives.parts(value['variantPath'])
        if value.get('promptMode') is not None and value['promptMode'] not in PROMPT_MODES:
            raise _refuse('promptMode must be chatAssistant or rawCompletion; omit it for the '
                          "agent's own mode (or chat when there is no agent).")
        if value.get('systemPrompt') is not None and not isinstance(value['systemPrompt'], str):
            raise _refuse('systemPrompt must be text.')
        if value.get('dtype', 'bfloat16') not in DTYPES:
            raise _refuse('dtype must be one of ' + ', '.join(DTYPES) + '.')
        if value.get('device') is not None and (not isinstance(value['device'], str) or not value['device'].strip()):
            raise _refuse('device must be a nonempty string such as cuda, mps, or cpu; omit it for the engine default.')
        config = cls(**value)
        if not config.reads_vocabulary and not config.directions:
            raise _refuse('Nothing to read: with topK 0, name pin, pinIDs, or directions.')
        return config

    @property
    def reads_vocabulary(self):
        return bool(self.pin) or bool(self.pinIDs) or self.topK > 0

    def to_dict(self):
        result = asdict(self)
        for key in ('pin', 'pinIDs', 'directions'):
            result[key] = list(result[key] or [])
        return result


# --- the prompt set ------------------------------------------------------------

def read_prompts(config, root):
    """The pinned prompt rows: ``{id, text, labels}``, refused with every problem named."""
    path = archives.ordinary(root, config.prompts['path'])
    if not path.is_file():
        raise _refuse('The prompt set is missing: ' + config.prompts['path'])
    with path.open('rb') as stream:
        data = stream.read(MAX_PROMPT_FILE_BYTES + 1)
    if len(data) > MAX_PROMPT_FILE_BYTES:
        raise _refuse('The prompt set exceeds 64 MiB; split it across requests.')
    if hashlib.sha256(data).hexdigest() != config.prompts['sha256']:
        raise _refuse('The prompt set changed after review: ' + config.prompts['path'],
                      'Review the current file and draft the request again.')
    rows, problems, seen = [], [], {}
    try:
        lines = data.decode('utf-8').splitlines()
    except UnicodeError:
        raise _refuse('The prompt set must be UTF-8 JSONL: one object per line.') from None
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            problems.append(f'line {number} is not JSON')
            continue
        if not isinstance(row, dict) or not {'id', 'text'} <= set(row) or set(row) - {'id', 'text', 'labels'}:
            problems.append(f'line {number} needs id and text, with optional labels and no other fields')
            continue
        identifier, text, labels = row['id'], row['text'], row.get('labels', {})
        if not isinstance(identifier, str) or not PROMPT_ID.fullmatch(identifier):
            problems.append(f'line {number}: id must be letters, digits, ".", "_" or "-", starting with a letter or digit')
            continue
        if not isinstance(text, str) or not text.strip():
            problems.append(f'line {number} ({identifier}): text must be nonempty')
            continue
        if not isinstance(labels, dict) or not all(
                isinstance(k, str) and (v is None or isinstance(v, (str, int, float, bool)))
                for k, v in labels.items()):
            problems.append(f'line {number} ({identifier}): labels must map names to plain values')
            continue
        folded = identifier.casefold()
        if folded in seen:
            problems.append(f'line {number}: id {identifier!r} repeats {seen[folded]!r} (ids are compared ignoring case)')
            continue
        seen[folded] = identifier
        rows.append({'id': identifier, 'text': text, 'labels': dict(labels)})
    if problems:
        shown = '; '.join(problems[:20]) + (f'; and {len(problems) - 20} more' if len(problems) > 20 else '')
        raise _refuse('The prompt set has problems: ' + shown + '.',
                      'Write one JSON object per line with a unique id, the prompt text, and optional labels '
                      '(for example {"id": "case-1", "text": "...", "labels": {"condition": "baseline"}}).')
    if not rows:
        raise _refuse('The prompt set contains no prompts.')
    if len(rows) > MAX_PROMPTS:
        raise _refuse(f'{len(rows)} prompts exceed the {MAX_PROMPTS} one run can carry home.',
                      'Split the prompt set across requests.')
    return rows


# --- the agent and its files ---------------------------------------------------

def _relative(reference, root, what):
    """A workspace-relative path for a reference the agent records.

    A relative reference is already one. An absolute one (an agent promoted
    on another machine) is rebased exactly as execution rebases it, and is
    refused when it still names something outside this workspace.
    """
    from . import paths
    if not isinstance(reference, str) or not reference:
        raise _refuse(f'The agent names an empty {what} reference.')
    if not os.path.isabs(reference):
        archives.parts(reference)
        return reference
    resolved = Path(paths.resolve_artifact(reference, str(root)))
    try:
        return resolved.resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        raise _refuse(f'The agent {what} {reference!r} is outside the workspace.',
                      'Import the agent and the files it references into this workspace, '
                      'then draft the request again.') from None


def read_agent(config, root):
    """The agent JSON as a document, refused when the probe could not run it."""
    if not config.variantPath:
        return None
    path = archives.ordinary(root, config.variantPath)
    if not path.is_file():
        raise _refuse('The agent file is missing: ' + config.variantPath)
    try:
        document = json.loads(path.read_bytes())
    except ValueError:
        raise _refuse('The agent file is not JSON: ' + config.variantPath) from None
    if not isinstance(document, dict) or not isinstance(document.get('baseModelID'), str):
        raise _refuse('The agent file is not an agent (no baseModelID): ' + config.variantPath)
    if document['baseModelID'] != config.modelID:
        raise _refuse(f"The agent was built for {document['baseModelID']}, not {config.modelID}: its "
                      "injections live in that model's residual basis.",
                      'Choose an agent built for this model, or probe the model it was built for.')
    if document.get('interventionPolicies'):
        raise _refuse('This agent carries intervention policies, which the probe does not run.',
                      'Probe an agent without intervention policies, or study the policy in a sampled-response study.')
    return document


def agent_files(config, root):
    """Every file the agent's readout depends on, workspace-relative.

    The agent JSON travels by its own input role; this adds what it names:
    each injection's vector (tensor and sidecar), each adapter directory and
    its provenance sidecar, and the neutral basis. ``managed_inputs`` pins
    their bytes, so a changed file changes the plan and refuses a queued job.
    """
    if isinstance(config, dict):
        config = ProbeBatchConfig.from_dict(config)
    document = read_agent(config, root)
    if document is None:
        return []
    root = Path(root).resolve()
    files = []
    for cell in document.get('injections') or []:
        reference = cell.get('vectorArtifactID') if isinstance(cell, dict) else None
        if reference:
            relative = _relative(reference, root, 'vector')
            files += [relative + '.json', relative + '.safetensors']
    for adapter in document.get('adapters') or []:
        reference = adapter.get('adapterDirectory') if isinstance(adapter, dict) else None
        if reference:
            relative = _relative(reference, root, 'adapter')
            files.append(relative)
            sidecar = relative.rstrip('/') + '.json'
            if archives.ordinary(root, sidecar, missing=True).is_file():
                files.append(sidecar)
    basis = document.get('neutralPCBasisPath')
    if basis:
        files.append(_relative(basis, root, 'neutral basis'))
    return files


def _direction_models(config, root):
    """Refuse a direction extracted on another model, as the probe does."""
    wrong = []
    for reference in config.directions or []:
        sidecar = archives.ordinary(root, reference + '.json', missing=True)
        try:
            model = json.loads(sidecar.read_bytes()).get('modelID')
        except (OSError, ValueError, AttributeError):
            continue  # The inventory names a missing file; the owner reads it at execution.
        if model and model != config.modelID:
            wrong.append(f'{reference} ({model})')
    if wrong:
        raise _refuse('Direction(s) ' + ', '.join(wrong) + f' were extracted on a different model than '
                      f'{config.modelID}; residual bases are model-specific.',
                      'Choose directions extracted on this model.')


# --- review: counts, memory, output size, walltime -----------------------------

def armed_layers(config, record):
    from ..jlens.qualification import _default_layers
    if config.allLayers:
        return list(record.sourceLayers)
    return list(config.layers) if config.layers else _default_layers(record)


def _rendering(config, agent):
    mode = config.promptMode or (agent or {}).get('promptMode') or 'chatAssistant'
    system = config.systemPrompt if config.systemPrompt is not None else (agent or {}).get('systemPrompt')
    return mode, system, bool((agent or {}).get('qwenThinkingEnabled', False))


def cached_tokenizer(config):
    """The pinned revision's tokenizer from the local cache, or why it is unavailable. Nothing is downloaded."""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None, 'The tokenizer library is not installed here; the engine plan counts tokens.'
    try:
        return AutoTokenizer.from_pretrained(config.modelID, revision=config.revision, local_files_only=True), None
    except Exception as exc:  # noqa: BLE001 - reported, never fatal to review
        return None, f'The tokenizer for this revision is not in the local cache ({type(exc).__name__}).'


def pin_review(config, tokenizer, geometry):
    """Resolve pinned words and bound pinned ids where review can, exactly as the node will.

    Words go through the probe's own rule (a single token in its leading-space
    form, or a refusal that names the pieces) when the tokenizer is cached;
    ids are compared with the output head's rows when the model config is.
    Whatever cannot be checked here is checked on the node before the readout
    is built, and the review says so.
    """
    result, notes = {}, []
    if config.pin:
        if tokenizer is None:
            result['words'] = 'checkedOnTheNode'
            notes.append('Pinned words are resolved on the node, where the tokenizer is loaded.')
        else:
            from ..jlens import probe
            try:
                pinned = probe.resolve_pins(tokenizer, list(config.pin), ())
            except probe.ProbeError as exc:
                raise _refuse(str(exc), 'Pin the exact token id with pinIDs, or choose a word that is one token '
                                        '(the engine command jlens token-options lists the candidates).') from exc
            result['words'] = {piece: token for token, piece in pinned.items()}
            notes.append('Pinned words resolve to ' + ', '.join(f'{piece!r} = {token}' for token, piece
                                                              in sorted(pinned.items())) + '.')
    if config.pinIDs:
        rows = (geometry or {}).get('vocabSize')
        if not rows:
            result['ids'] = 'checkedOnTheNode'
            notes.append("Pinned ids are checked against the output head on the node.")
        else:
            beyond = sorted(token for token in config.pinIDs if token >= rows)
            if beyond:
                raise _refuse(f'Pinned token id(s) {beyond} are outside the output head of {rows} rows.',
                              'Pin token ids the model has, or pin words through the tokenizer.')
            result['ids'] = 'withinOutputHead'
    return result, notes


def token_counts(config, rows, agent, tokenizer):
    """Exact rendered token counts from the pinned revision's cached tokenizer, or None.

    The same renderer and precedence the probe uses, so a count here is the
    count the node will read.
    """
    if tokenizer is None:
        return None
    from . import prompt_render
    mode, system, thinking = _rendering(config, agent)
    counts = []
    for row in rows:
        try:
            rendered = prompt_render.render(tokenizer, row['text'], model_id=config.modelID,
                                            prompt_mode=mode, system_prompt=system,
                                            qwen_thinking_enabled=thinking)
        except Exception as exc:  # noqa: BLE001 - a prompt that cannot render is refused by name
            raise _refuse(f"Prompt {row['id']} cannot be rendered as requested: {exc}") from exc
        counts.append(len(rendered.input_ids))
    return counts


def cached_geometry(model_id, revision):
    """Model geometry and checkpoint bytes from the local cache, or None. Nothing is downloaded."""
    from .jlens_fit_review import cached_config
    cached = cached_config(model_id, revision)
    if not cached:
        return None
    document, digest = cached
    text = document.get('text_config') if isinstance(document.get('text_config'), dict) else document

    def read(key):
        value = text.get(key, document.get(key))
        return value if type(value) is int and value > 0 else None

    hidden, heads = read('hidden_size'), read('num_attention_heads')
    geometry = {'modelConfigSHA256': digest, 'hiddenSize': hidden, 'layers': read('num_hidden_layers'),
                'attentionHeads': heads, 'keyValueHeads': read('num_key_value_heads') or heads,
                'headDim': read('head_dim') or (hidden // heads if hidden and heads else None),
                'intermediateSize': read('intermediate_size'), 'vocabSize': read('vocab_size'),
                # Newer configurations name the precision ``dtype``, and a
                # model with several parts keeps it with the language model.
                'storedDtype': (text.get('torch_dtype') or text.get('dtype') or document.get('torch_dtype')
                                or document.get('dtype')),
                'checkpointBytes': _checkpoint_bytes(model_id, revision)}
    # The parts can name two precisions of different sizes, and the
    # configuration does not say how much of the checkpoint is in each. The
    # weights are part of what can refuse a plan, so they are counted at the
    # least they can be: all of it at the wider precision, whichever part
    # names it and under either spelling (external review 2026-12-19, D7).
    from ..steering import run_precision
    names = run_precision.stored_names_of(document)
    sizes = {name: run_precision.BYTES.get(name) for name in names}
    if None not in sizes.values() and len(set(sizes.values())) > 1:
        geometry['storedDtype'] = max(names, key=lambda name: sizes[name])
        geometry['storedDtypes'] = names
    return geometry


def _checkpoint_bytes(model_id, revision):
    try:
        from huggingface_hub import try_to_load_from_cache
        index = try_to_load_from_cache(model_id, 'model.safetensors.index.json', revision=revision)
        if isinstance(index, str):
            with open(index, 'rb') as stream:
                total = json.loads(stream.read(16 * 1024**2)).get('metadata', {}).get('total_size')
            # Some indexes write the byte count as a decimal with no
            # fraction (54000000000.0). That is the same whole number.
            if type(total) is float and total.is_integer():
                total = int(total)
            return total if type(total) is int and total > 0 else None
        single = try_to_load_from_cache(model_id, 'model.safetensors', revision=revision)
        return os.path.getsize(single) if isinstance(single, str) else None
    except (ImportError, OSError, ValueError, AttributeError):
        return None


def _run_bytes(config, geometry, device=None):
    """Bytes per parameter in the run and in the checkpoint, and why the first is unknown.

    The second is None when the cached configuration names no stored
    precision, or one this estimate does not know: the weights' size in
    memory is then not known, and is never guessed (``run_precision.stored_bytes``).

    The run precision is the request's, or what ``auto`` means on the
    request's device (``steering.run_precision``, the loader's own policy).
    ``auto`` with no device has no answer where a plan is made: the first
    value is None and the third says why. Reading it as the checkpoint's own
    precision refused a GPU that holds a float32 checkpoint at bfloat16
    (external review 2026-12-18, R5).
    """
    from ..steering import run_precision
    stored = run_precision.stored_bytes((geometry or {}).get('storedDtype'))
    name, unknown = run_precision.planned(config.dtype, device or config.device, config.modelID)
    return (run_precision.BYTES.get(name) if name else None), stored, unknown


def memory_estimate(config, geometry, d_model, layers, longest, basis='exact', *, device=None):
    """:func:`_memory_estimate`, saying so where the weights are counted at
    the least they can be (a checkpoint whose parts name two stored
    precisions: ``cached_geometry``)."""
    from ..steering import run_precision
    return run_precision.counted_at_least(
        _memory_estimate(config, geometry, d_model, layers, longest, basis, device=device), geometry)


def _memory_estimate(config, geometry, d_model, layers, longest, basis='exact', *, device=None):
    """Peak device memory, itemized: weights, Jacobians, activations, readout, headroom.

    Two figures with different standing. ``certainBytes`` is what will be
    resident whatever the prompts are: the weights at the run dtype and the
    armed Jacobians in float32. ``totalBytes`` adds forward activations for
    the longest prompt (``longest``; ``basis`` says whether that count is exact
    or the maxTokens bound), worst-case eager attention, the readout, and
    headroom, which are assumptions. Only the certain part can refuse a plan;
    the total informs it. A missing component leaves the corresponding figure
    out, and the summary says what is known.

    A request with dtype ``auto`` and no device has no certain part: the
    engine chooses the device where the job runs. Its estimate carries
    ``onCUDA``, the same estimate for a CUDA GPU, which is what a job placed
    on a scheduler's GPU runs on (``api.science_placement`` reads it there).
    ``device`` is that assumption, and is no part of a request.
    """
    jacobians = len(layers) * d_model * d_model * 4
    result = {'jacobianBytes': jacobians, 'armedLayers': len(layers), 'hiddenSize': d_model,
              'tokenBasis': basis}
    geometry = geometry or {}
    run_bytes, stored_bytes, unknown = _run_bytes(config, geometry, device)
    if not geometry.get('checkpointBytes'):
        return {**result, 'status': 'partial', 'missing': ['checkpointBytes'],
                'summary': f'Partial estimate: the armed Jacobians alone need {jacobians / 1024**3:.2f} GiB in '
                           'float32. The checkpoint size is not in the local cache here, so memory is not '
                           'compared with a GPU.'}
    if run_bytes is None:
        from ..steering import run_precision
        partial = {**result, 'status': 'partial', 'missing': ['runDtype'],
                   'summary': f'Partial estimate: the armed Jacobians alone need {jacobians / 1024**3:.2f} GiB in '
                              f"float32, and the checkpoint is {geometry['checkpointBytes'] / 1024**3:.1f} GiB "
                              'on disk. ' + run_precision.unresolved_sentence(unknown)}
        if unknown != run_precision.NO_DEVICE:
            return {**partial, 'summary': partial['summary'] + ' The weights are not compared with a GPU.'}
        on_cuda = memory_estimate(config, geometry, d_model, layers, longest, basis, device='cuda')
        if type(on_cuda.get('hostCaptureBytes')) is int:
            # Host memory, in float32 whatever the run precision: known here.
            partial['hostCaptureBytes'] = on_cuda['hostCaptureBytes']
        return {**partial, 'onCUDA': {**on_cuda, 'runDtype': 'bfloat16', 'runDtypeBasis': 'a CUDA GPU'},
                'summary': partial['summary'] + ' On a CUDA GPU: ' + on_cuda['summary']}
    if stored_bytes is None:
        # The Jacobians are certain; the weights are a checkpoint of unknown
        # precision. Only what is known is compared with a GPU, and the plan
        # says what is left out.
        named = geometry.get('storedDtype')
        why = (f"its cached configuration names a stored precision this estimate does not know ('{named}')" if named
               else 'its cached configuration names no stored precision')
        uncounted = (f"The weights are not counted: the checkpoint is {geometry['checkpointBytes'] / 1024**3:.1f} GiB "
                     f'on disk and {why}, so their size in memory is not known.')
        partial = {**result, 'status': 'certainOnly', 'missing': ['storedDtype'], 'runDtypeBytes': run_bytes,
                   'certainBytes': jacobians, 'certainName': 'the armed Jacobians', 'uncounted': uncounted,
                   'exceedsRepair': 'arm fewer layers, then review a fresh plan.',
                   'summary': f'At least {jacobians / 1024**3:.2f} GiB of device memory for the armed Jacobians in '
                              f'float32. {uncounted} Activations are not estimated here.'}
        if longest and geometry.get('hiddenSize'):
            # Host memory, in float32 whatever the weights are: known here.
            capture = len(layers) * longest * geometry['hiddenSize'] * 4
            partial.update(hostCaptureBytes=capture, longestPromptTokens=longest,
                           summary=partial['summary'] + f' The capture holds {capture / 1024**3:.2f} GiB on the host.')
        return partial
    weights = int(geometry['checkpointBytes'] * run_bytes / stored_bytes)
    result.update(weightBytes=weights, runDtypeBytes=run_bytes, certainBytes=weights + jacobians)
    needed = ('vocabSize', 'hiddenSize', 'layers', 'keyValueHeads', 'headDim', 'attentionHeads', 'intermediateSize')
    missing = [key for key in needed if not geometry.get(key)] + ([] if longest else ['tokenCount'])
    if missing:
        return {**result, 'status': 'certainOnly', 'missing': missing,
                'summary': f'At least {(weights + jacobians) / 1024**3:.1f} GiB of device memory: '
                           f'{weights / 1024**3:.1f} GiB of weights and {jacobians / 1024**3:.2f} GiB of float32 '
                           f'Jacobians. Activations are not estimated here ({", ".join(missing)} unavailable).'}
    # Activations and the readout are the model's: its own config sizes them.
    t, v, d = longest, geometry['vocabSize'], geometry['hiddenSize']
    activations = {
        # The forward pass's own logits, at the run dtype and upcast to float32.
        'logitsBytes': t * v * (run_bytes + 4),
        'keyValueCacheBytes': 2 * geometry['layers'] * geometry['keyValueHeads'] * geometry['headDim'] * t * run_bytes,
        # Eager attention scores and their softmax in float32: the worst case.
        'attentionBytes': geometry['attentionHeads'] * t * t * 4 * 2,
        'layerTransientBytes': t * (3 * geometry['intermediateSize'] + 4 * d) * run_bytes,
    }
    # Per position: two full-vocabulary logit vectors in float32, the gain,
    # and the watched rows.
    readout = 4 * v * 4 + d * 4 + len(config.pinIDs or []) * d * 4 + len(config.pin or []) * d * 4
    subtotal = weights + jacobians + sum(activations.values()) + readout
    total = int(subtotal * (1 + MEMORY_HEADROOM) + MEMORY_CONTEXT_BYTES)
    return {**result, 'status': 'estimated',
            'longestPromptTokens': t, 'activationBytes': activations, 'readoutBytes': readout,
            'headroom': f'{int(MEMORY_HEADROOM * 100)}% plus {MEMORY_CONTEXT_BYTES // 1024**3} GiB',
            'totalBytes': total,
            # Capture rows stay on the host: every armed layer × position in float32.
            'hostCaptureBytes': len(layers) * t * d * 4,
            'formula': 'weights at the run dtype + armed Jacobians (layers × d² × 4) + forward activations for '
                       'the longest prompt (logits, key/value cache, eager attention scores, layer transients) '
                       '+ per-position readout vectors, then 10% and 1 GiB of headroom',
            'summary': f'About {total / 1024**3:.1f} GiB of device memory: {weights / 1024**3:.1f} GiB of weights and '
                       f'{jacobians / 1024**3:.2f} GiB of float32 Jacobians, which are certain, plus a worst-case '
                       f'{sum(activations.values()) / 1024**3:.2f} GiB of activations for the longest prompt '
                       f'({t} tokens) and headroom. The capture holds '
                       f'{len(layers) * t * d * 4 / 1024**3:.2f} GiB on the host.',
            'limitation': 'An itemized estimate from the cached configuration, not a measurement. The model loads '
                          'onto one GPU; another architecture, attention kernel, or library version moves it.'}


def output_estimate(config, prompts, layers):
    """Bytes the run writes per prompt, conservative for indented JSON and the CSVs.

    Per prompt: the text and its rendering (escaped, so up to three bytes
    per UTF-8 byte, plus the template), about 48 bytes per token for its id
    and piece, about 104 bytes per top-k entry per cell (four lists), and a
    trajectory row per scored cell with its pinned ranks and cosines.
    """
    k, pins = config.topK, len(config.pin or []) + len(config.pinIDs or [])
    directions = len(config.directions or [])
    system = len((config.systemPrompt or '').encode('utf-8'))
    per = []
    for prompt in prompts:
        tokens, positions = prompt['tokenCount'], prompt['scoredPositions']
        cells = positions * len(layers) if k > 0 else 0
        rows = positions * len(layers)
        json_bytes = (8 * 1024 + 3 * (2 * prompt['textBytes'] + system + 2048) + 48 * tokens
                      + cells * (104 * k + 220) + rows * (160 + 60 * pins + 120 * directions))
        csv_bytes = cells * k * 96 + rows * (40 + 16 * pins + 24 * directions)
        per.append(int((json_bytes + csv_bytes + 4096) * OUTPUT_SAFETY))
    return per


def walltime_estimate(config, prompts, layers, d_model, geometry, lens_bytes):
    """The stated formula, or None when the output head's size is unknown.

    The head is sized from the model's own config (its vocabulary and hidden
    size), never from an assumed constant; ``d_model`` is the lens's width,
    which sizes the Jacobians it holds.
    """
    geometry = geometry or {}
    vocab, hidden = geometry.get('vocabSize'), geometry.get('hiddenSize')
    if not vocab or not hidden or any(p['tokenCount'] is None for p in prompts):
        return None
    run_bytes, stored_bytes, unknown = _run_bytes(config, geometry)
    # A time, never a refusal. Where the precision is the device's to choose
    # and no device is named, it is counted as on a CUDA GPU, as the memory
    # review counts a job placed on one; where even that cannot be said, as
    # the checkpoint's own.
    if run_bytes is None:
        from ..steering import run_precision
        # ... and where the checkpoint's own is not known either, as float32:
        # the wider figure, since this only ever lengthens an allowance.
        run_bytes = (run_precision.BYTES['bfloat16'] if unknown == run_precision.NO_DEVICE
                     else stored_bytes or run_precision.BYTES['float32'])
    head = vocab * hidden * run_bytes
    jacobian = d_model * d_model * 4
    projections = sum(p['projections'] for p in prompts)
    transports = projections // 2 + sum(p['scoredPositions'] for p in prompts) * len(layers) * 2 * len(config.directions or [])
    # A checkpoint of unknown precision is counted at two bytes a parameter,
    # the narrowest this estimate knows: more parameters, so the longer
    # forward pass. An allowance, not a bound (a one-byte format holds more).
    # One whose parts name two precisions is counted at the narrower, for
    # the same reason: the memory review takes the least the weights can
    # be, and an allowance takes the most.
    from ..steering import run_precision as _precision
    narrowest = min((_precision.BYTES[name] for name in geometry.get('storedDtypes') or []
                     if name in _precision.BYTES), default=stored_bytes)
    parameters = (geometry.get('checkpointBytes') or 0) / (narrowest or min(_precision.BYTES.values()))
    forward = sum(p['tokenCount'] for p in prompts) * 2 * parameters / ASSUMED_FLOPS
    seconds = (projections * head + transports * jacobian) / ASSUMED_BANDWIDTH + forward + 2 * lens_bytes / ASSUMED_DISK_RATE
    return {'seconds': int(math.ceil(seconds)), 'units': projections, 'unit': 'one full-vocabulary projection',
            'prompts': len(prompts), 'transports': transports, 'outputHeadBytes': head,
            'formula': 'projections × output-head bytes (vocabulary × hidden size × bytes per value, from the '
                       "model's config) and transports × Jacobian bytes at 650 GB/s, the forward pass at "
                       '50 TFLOP/s, and the converted lens read twice at 200 MB/s',
            'calibration': 'One recorded run on an A100-SXM4-80GB (a 27B model with hidden 5120 and an output head '
                           'of at least 248,077 rows, 63 layers, 12 prompts, 642,348 projections) took 2,347.5 s of '
                           'probing, about 2.5 ms per projection; this formula gives about 2,634 s for it. The '
                           'walltime rule adds a threefold margin and the model load, which covers an effective '
                           'memory bandwidth down to about 220 GB/s.',
            'limitation': 'An allowance, not a measurement of this workload: slower storage, contention, or a '
                          'different attention kernel change the rate. The scheduler kills a job at its walltime; '
                          'request a longer one explicitly when in doubt, or a shorter one for a fast GPU.'}


def preflight(config, root):
    """What the job will do, priced before submission; refuses what cannot run as asked."""
    from ..jlens import artifact_paths, lens_store
    from ..jlens.schemas import JLensError
    root = Path(root).resolve()
    rows = read_prompts(config, root)
    try:
        record = lens_store.resolve(config.lensID, str(root))
    except JLensError as exc:
        raise _refuse(str(exc), 'Import the lens into this workspace (or name one that is), then review again.') from exc
    layers = armed_layers(config, record)
    unknown = [layer for layer in layers if layer not in record.sourceLayers]
    if unknown:
        raise _refuse(f"Layers {unknown} are not fitted source layers of '{config.lensID}' "
                      f'(have {record.sourceLayers[0]}..{record.sourceLayers[-1]}).',
                      'Choose fitted source layers, or allLayers for every one.')
    agent = read_agent(config, root)
    _direction_models(config, root)
    advisories = []
    if record.fit.modelID != config.modelID:
        advisories.append(f"The lens was fitted on {record.fit.modelID}, not {config.modelID}. "
                          'The readout runs; whether the transport carries over is a question for the reading.')
    tokenizer, unavailable = cached_tokenizer(config)
    counts = token_counts(config, rows, agent, tokenizer)
    stride = config.positionStride
    prompts, over = [], []
    for index, row in enumerate(rows):
        exact = counts is not None
        tokens = counts[index] if exact else config.maxTokens
        if tokens is not None and config.maxTokens:
            tokens = min(tokens, config.maxTokens)
        positions = None if tokens is None else len(range(0, tokens, stride))
        projections = None if positions is None else (positions * len(layers) * 2 if config.reads_vocabulary else 0)
        entry = {'id': row['id'], 'labels': row['labels'], 'tokenCount': tokens, 'tokenCountBasis':
                 'exact' if exact else ('maxTokens bound' if tokens is not None else 'unavailable'),
                 'scoredPositions': positions, 'projections': projections,
                 'textBytes': len(row['text'].encode('utf-8'))}
        prompts.append(entry)
        if exact and projections > MAX_PROJECTIONS:
            over.append(f"{row['id']} ({positions} positions × {len(layers)} layers × 2 = {projections})")
    if over:
        raise _refuse(f'{len(over)} prompt(s) exceed the probe ceiling of {MAX_PROJECTIONS} full-vocabulary '
                      'projections: ' + '; '.join(over[:20]) + ('; and more' if len(over) > 20 else '') + '.',
                      'Raise positionStride, arm fewer layers, or set maxTokens. Lowering topK does not reduce '
                      'the count (k selects from each projection), and a directions-only probe (topK 0, no pins) '
                      'costs none.')
    known = all(p['projections'] is not None for p in prompts)
    basis = 'exact' if counts is not None else 'maxTokens bound'
    geometry = cached_geometry(config.modelID, config.revision)
    if geometry and geometry.get('hiddenSize') and geometry['hiddenSize'] != record.dModel:
        raise _refuse(f'The lens has width {record.dModel} but {config.modelID} has hidden size '
                      f"{geometry['hiddenSize']}: the readout cannot be computed.",
                      'Choose a lens fitted on a model of this width.')
    pins, pin_notes = pin_review(config, tokenizer, geometry)
    longest = max((p['tokenCount'] for p in prompts if p['tokenCount'] is not None), default=None)
    memory = memory_estimate(config, geometry, record.dModel, layers, longest, basis)
    converted = artifact_paths.converted_file(record.lensID, record.converted.path, str(root)) \
        if record.converted else None
    lens_bytes = os.path.getsize(converted) if converted and os.path.isfile(converted) else 0
    output = {'files': RUN_FILES + FILES_PER_PROMPT * len(prompts), 'basis': 'estimated upper bound',
              'limitation': 'Indented JSON and CSV text, sized conservatively per stored value; tokenizers '
                            'with long or escaped pieces write more.'}
    if known:
        sizes = output_estimate(config, prompts, layers)
        for entry, size in zip(prompts, sizes):
            entry['outputBytes'] = size
        output['bytes'] = sum(sizes)
        output['tokenBasis'] = basis
        if basis == 'exact' and output['bytes'] > archives.MAX_BYTES:
            raise _refuse(f"The run would write about {output['bytes'] / 1024**3:.1f} GiB, more than the "
                          f'{archives.MAX_BYTES // 1024**3} GiB one export can carry home.',
                          'Lower topK, raise positionStride, arm fewer layers, or split the prompt set across requests.')
    workload = walltime_estimate(config, prompts, layers, record.dModel, geometry, lens_bytes) if known else None
    total = sum(p['projections'] for p in prompts) if known else None
    summary = [f"{len(prompts)} prompt(s) through {len(layers)} armed layer(s), reading "
               f"{'every position' if stride == 1 else f'one position in {stride}'}: "
               + (f'{total:,} full-vocabulary projections in all.' if known else 'projection counts need the token counts.'),
               'The model loads once, and the lens is verified and placed on the GPU once for the whole set.']
    if unavailable:
        summary.append(unavailable + ' Execution re-checks every prompt against the ceiling before any forward pass.')
    summary.append(memory['summary'])
    summary += pin_notes
    if 'bytes' in output:
        summary.append(f"About {output['bytes'] / 1024**3:.2f} GiB of output in {output['files']} files, in one run directory.")
    summary += advisories
    # The plan travels in the job record, so it lists a bounded number of
    # prompts; the largest one is always named, and every count is in the totals.
    listed = [{key: entry[key] for key in entry if key not in ('labels', 'textBytes')}
              for entry in prompts[:REVIEW_PROMPTS_LISTED]]
    largest = max(prompts, key=lambda p: p['projections'] or 0) if known else None
    return {'prompts': listed, 'promptCount': len(prompts), 'promptsListed': len(listed),
            **({'largestPrompt': {k: largest[k] for k in ('id', 'tokenCount', 'projections')}} if largest else {}),
            'armedLayers': layers,
            'projectionCeiling': MAX_PROJECTIONS, 'totalProjections': total,
            'tokenCounts': 'exact' if counts is not None else 'unavailable',
            **({'tokenCountsUnavailable': unavailable} if unavailable else {}),
            'lens': {'lensID': record.lensID, 'fittedModelID': record.fit.modelID, 'dModel': record.dModel,
                     'targetLayer': record.targetLayer, 'convertedBytes': lens_bytes},
            'geometry': geometry or {'status': 'unavailable'}, 'memoryEstimate': memory, 'output': output,
            **({'pins': pins} if pins else {}),
            **({'walltimeEstimate': workload} if workload else {}),
            'advisories': advisories, 'qualification': 'notPerformed', 'summary': summary}


# --- execution -----------------------------------------------------------------

#: In-flight prompt outputs are written here and renamed into ``prompts/<id>``
#: only once complete, so a prompt directory under ``prompts/`` is always whole.
PARTIAL_DIRECTORY = '.partial'

INTERRUPTION_REPAIR = ('An interrupted batch is not exported: only a completed job\'s run comes home. Resubmit '
                       'the whole prompt set with a longer walltime, or split it into smaller batches that each '
                       'fit the walltime estimate the review states for sizing them.')


class ProbeBatchInterrupted(RuntimeError):
    """A scheduler signal stopped the batch; its manifest records where.

    ``scheduler_interrupted`` tells the managed child to leave the job's
    status to the scheduler (cancelled, or the walltime's outcome) rather
    than write ``failed`` over it.
    """

    scheduler_interrupted = True


def _scheduler_signals():
    """The engine's checkpoint flags (``resume.CheckpointFlag``), one per signal.

    The rendered Slurm script forwards TERM (a cancel, or the walltime
    itself) and USR1 (the walltime warning, ``signal_seconds`` before it) to
    the child. This batch has no checkpoint to resume from, so the two mean
    different things here. TERM stops it: the batch polls before each prompt
    and between layers, so it stops well inside the script's grace period.
    USR1 is noted in the manifest and reading goes on, using the remaining
    time; parking on it would end the job early as a failure, where letting
    the walltime arrive leaves the scheduler's own outcome on the record.
    Bound only on the main thread, where Python can bind signals, and the
    previous handlers are restored afterwards.
    """
    import signal
    import threading
    from .resume import CheckpointFlag
    stop, warning = CheckpointFlag(), CheckpointFlag()
    if threading.current_thread() is not threading.main_thread():
        return stop, warning, None
    previous = {number: signal.getsignal(number) for number in (signal.SIGUSR1, signal.SIGTERM)}
    signal.signal(signal.SIGTERM, stop.request)
    signal.signal(signal.SIGUSR1, warning.request)
    return stop, warning, previous


def _restore_signals(previous):
    import signal
    for number, handler in (previous or {}).items():
        signal.signal(number, handler if handler is not None else signal.SIG_DFL)


def probe_batch(config, *, root, log=print, on_run_created=None, model=None, checkpoint=None,
                warning=None):
    """Read every prompt under one condition; write one run directory.

    ``probe-batch.json`` exists from the start (status ``running``) and is
    replaced atomically before and after every prompt, so it says which
    prompts are whole, which one is being read, and what each cost. Each
    prompt is written under ``prompts/.partial/<id>`` and renamed to
    ``prompts/<id>`` only when complete.

    A stop signal (``checkpoint``: TERM, a cancel or the walltime) stops at
    the next layer and leaves status ``interrupted``; the walltime warning
    (``warning``: USR1) is recorded and reading continues. Tests pass their
    own flags. An exception leaves ``failed``. A kill that allows no handler
    leaves the last rewrite, ``running``: the in-flight prompt is marked
    ``running``, and normally nothing of it is under ``prompts/<id>``. The one
    exception is a kill in the instant between that prompt's rename into
    ``prompts/<id>`` and the rewrite that follows it: the directory is then
    whole while the manifest still says ``running`` for it. Only a completed
    run gets ``COMPLETED``.

    Returns a small record for the job: the run, its manifest, and the
    counts. The per-prompt reports stay on disk, never in the job record.
    """
    from ..jlens import lens_store, probe
    from . import paths

    started = time.monotonic()
    root = str(Path(root).resolve())
    rows = read_prompts(config, root)
    record = lens_store.resolve(config.lensID, root)
    layers = armed_layers(config, record)
    load_started = time.monotonic()
    if model is None:
        from ..steering import model_loader
        log(f'[jlens-probe-batch] loading {config.modelID} …')
        model = model_loader.load(config.modelID, config.revision, dtype=config.dtype, device=config.device)
    load_seconds = time.monotonic() - load_started
    session = probe.open_session(
        config.modelID, lens_id=config.lensID, layers=layers, top_k=config.topK,
        pin_words=list(config.pin or []), pin_ids=list(config.pinIDs or []),
        directions=list(config.directions or []), variant_path=config.variantPath,
        prompt_mode=config.promptMode, system_prompt=config.systemPrompt,
        revision=config.revision, root=root, model=model, log=log)
    _require_pins_in_head(session)
    # Every prompt is rendered and priced before any forward pass, so a set
    # with prompts over the ceiling fails here with all of them named, and
    # leaves no run behind.
    planned, over = [], []
    for row in rows:
        try:
            planned.append(probe.plan_prompt(session, row['text'], position_stride=config.positionStride,
                                             max_tokens=config.maxTokens))
        except probe.ProbeError as exc:
            over.append(f"{row['id']}: {exc}")
    if over:
        raise _refuse('Prompt(s) the probe cannot read as asked: ' + ' | '.join(over[:20]) + '.',
                      'Raise positionStride, arm fewer layers, or set maxTokens, then review and submit again.')
    run = Path(paths.make_unique_run_directory(f"{RUN_TYPE}-{config.modelID.replace('/', '--')}", root))
    if on_run_created:
        on_run_created(str(run))
    ledger = _Ledger(run, config, session, record, layers, rows, planned,
                     {'modelLoadSeconds': round(load_seconds, 3)}, started)
    previous = None
    if checkpoint is None and warning is None:
        checkpoint, warning, previous = _scheduler_signals()
    checkpoint = checkpoint or _never()
    warning = warning or _never()
    partial = run / PROMPTS_DIRECTORY / PARTIAL_DIRECTORY
    current = None
    try:
        build_started = time.monotonic()
        session.ensure_readout()
        ledger.timings['readoutBuildSeconds'] = round(time.monotonic() - build_started, 3)
        partial.mkdir(parents=True)
        for index, (row, plan) in enumerate(zip(rows, planned)):
            if checkpoint.requested:
                raise probe.ProbeInterrupted('a scheduler signal arrived before this prompt')
            ledger.note_warning(warning.requested, log)
            current = index
            ledger.start(index)
            log(f"[jlens-probe-batch] prompt {index + 1}/{len(rows)}: {row['id']}")
            prompt_started = time.monotonic()
            staging = partial / row['id']
            staging.mkdir()
            final = run / PROMPTS_DIRECTORY / row['id']
            report = probe.read_prompt(
                session, row['text'], plan, position_stride=config.positionStride,
                max_tokens=config.maxTokens, run_directory=str(staging),
                recorded_run_directory=final.relative_to(root).as_posix(),
                should_stop=lambda: checkpoint.requested)
            os.rename(staging, final)
            ledger.finish(index, report, final, time.monotonic() - prompt_started)
            current = None
            del report
        ledger.note_warning(warning.requested, log)
        partial.rmdir()
    except probe.ProbeInterrupted as exc:
        _discard(partial)
        ledger.note_warning(warning.requested, log)
        ledger.stop(current, 'interrupted', f'{exc}')
        raise ProbeBatchInterrupted(
            f"Interrupted by a scheduler signal after {ledger.completed} of {len(rows)} prompt(s); "
            f"probe-batch.json in {run.name} records which finished. {INTERRUPTION_REPAIR}") from exc
    except Exception as exc:
        _discard(partial)
        ledger.stop(current, 'failed', f'{type(exc).__name__}: {exc}')
        raise
    finally:
        _restore_signals(previous)
    manifest = ledger.write('completed')
    (run / 'COMPLETED').write_text(OPERATION + '\n')
    log(f"[jlens-probe-batch] {len(rows)} prompt(s), {manifest['claim']} "
        f"[{manifest['evidenceTier']}] → {run}")
    return {'runDirectory': str(run), 'reportPath': str(run / MANIFEST), 'prompts': len(rows),
            'projections': manifest['totals']['projections'], 'claim': manifest['claim'],
            'evidenceTier': manifest['evidenceTier']}


def _never():
    from .resume import CheckpointFlag
    return CheckpointFlag()


def _require_pins_in_head(session):
    """A pinned id beyond the output head has no rank; refuse before the readout is built."""
    from ..jlens import norm_convention
    head = norm_convention.output_head(session.model.model)
    rows = getattr(getattr(head, 'weight', None), 'shape', [None])[0]
    beyond = sorted(token for token in session.pinned if rows is not None and token >= rows)
    if beyond:
        raise _refuse(f'Pinned token id(s) {beyond} are outside the output head of {rows} rows.',
                      'Pin token ids the model has, or pin words through the tokenizer.')


def _discard(partial):
    """Remove what an unfinished prompt wrote; it never became a prompt directory."""
    import shutil
    if partial.exists():
        shutil.rmtree(partial)


class _Ledger:
    """The run's config.json, written once, and probe-batch.json, replaced atomically on every change."""

    def __init__(self, run, config, session, record, layers, rows, planned, timings, started):
        from ..jlens import probe
        from .optvec_jspace import evidence_tier_for, qualification_state
        from .run_config import write_run_config

        self.run, self.config, self.session, self.started = run, config, session, started
        self.timings = timings
        self.tier = evidence_tier_for(record)
        stamp, claim = qualification_state(record, session.model)
        self.stamp, self.claim = probe.downgrade_for_unpinned_agent(stamp, claim, session.variant_identity)
        self.dtype = getattr(session.model, 'dtype', None)
        write_run_config(str(run), RUN_TYPE, model_id=config.modelID, revision=session.revision, dtype=self.dtype,
                         notes={'lensID': config.lensID, 'evidenceTier': self.tier, 'qualification': self.stamp,
                                'claim': self.claim, 'armedLayers': layers, 'prompts': len(rows),
                                'variant': getattr(session.variant, 'name', None),
                                'isBaseModel': session.variant is None})
        self.entries = [{'id': row['id'], 'labels': row['labels'], 'status': 'pending',
                         'directory': PROMPTS_DIRECTORY + '/' + row['id'],
                         'tokenCount': len(plan['ids']), 'scoredPositions': len(plan['scored']),
                         'projections': plan['projections']}
                        for row, plan in zip(rows, planned)]
        identity = session.variant_identity
        self.fixed = {
            'schemaVersion': SCHEMA_VERSION, 'operation': OPERATION, 'runType': RUN_TYPE,
            'runID': run.name, 'config': config.to_dict(),
            'evidenceTier': self.tier, 'qualification': self.stamp, 'claim': self.claim,
            'model': {'modelID': config.modelID, 'revision': session.revision, 'dtype': self.dtype},
            'lens': {'lensID': config.lensID, 'sourceSHA256': record.source.tensorSHA256,
                     'convertedSHA256': record.converted.sha256 if record.converted else None,
                     'targetLayer': record.targetLayer, 'armedLayers': layers},
            'condition': {'variantPath': config.variantPath,
                          'variantName': getattr(session.variant, 'name', None),
                          'isBaseModel': session.variant is None,
                          'promptMode': session.prompt_mode or 'chatAssistant',
                          'systemPromptPresent': bool(session.system_prompt)},
            'inputs': {'prompts': {**config.prompts, 'rows': len(rows)},
                       'variantSHA256': identity.get('variantSHA256'),
                       'adapters': [{key: adapter.get(key) for key in ('adapterDirectory', 'adapterHashLive', 'configHashLive')}
                                    for adapter in identity.get('adapters') or []],
                       'injectionVectors': identity.get('injectionVectors', []),
                       'neutralPCBasisSHA256': identity.get('neutralPCBasisSHA256'),
                       'directions': [{'reference': d['reference'], 'tensorSHA256': d['tensorSHA256'],
                                       'sidecarSHA256': d['sidecarSHA256']} for d in session.loaded_directions]},
            'conventions': {
                'perPrompt': 'Each prompts/<id>/ holds the jlens probe outputs for that prompt: probe.json (the probe '
                             'schema), probe-topk.csv, probe-trajectory.csv, and config.json. Their numbers and CSV '
                             'bytes are what one probe of that prompt computes under this condition; probe.json '
                             'records runDirectory relative to the workspace, and runID is the prompt id.',
                'progress': 'This file is replaced atomically before and after every prompt. A prompt directory '
                            'appears under prompts/ only when complete; an unfinished one is written under '
                            'prompts/.partial/. A run that stopped without a final status still says running; if '
                            'it stopped between a prompt\'s rename and the next rewrite, that prompt\'s directory '
                            'is whole although this file says running for it.',
                'sharedCosts': 'The model loaded once; the converted lens was re-hashed and its armed Jacobians '
                               'placed on the device once for the whole set.'},
            'limitations': 'Counts, ranks, and cosines per prompt; no null and no interval. A readout is not '
                           'evidence that a concept caused behavior; that needs a separately designed '
                           'intervention study.',
        }
        self.write('running')

    def note_warning(self, warned, log):
        """Record the walltime warning once, when the batch first sees it."""
        if warned and 'walltimeWarningSeenAt' not in self.fixed:
            self.fixed['walltimeWarningSeenAt'] = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
            log("[jlens-probe-batch] the scheduler's walltime warning arrived; reading continues until the "
                'walltime stops it')
            self.write('running')

    @property
    def completed(self):
        return sum(1 for e in self.entries if e['status'] == 'completed')

    def start(self, index):
        self.entries[index]['status'] = 'running'
        self.write('running')

    def finish(self, index, report, directory, seconds):
        self.entries[index].update(
            status='completed', cells=len(report['cells']), trajectoryRows=len(report['trajectory']),
            seconds=round(seconds, 3), bytes=sum(p.stat().st_size for p in directory.iterdir() if p.is_file()))
        self.write('running')

    def stop(self, index, status, error):
        if index is not None:
            self.entries[index]['status'] = status
        for entry in self.entries:
            if entry['status'] == 'pending':
                entry['status'] = 'notRead'
        self.write(status, error=error)

    def write(self, status, error=None):
        done = [e for e in self.entries if e['status'] == 'completed']
        self.timings['promptSeconds'] = round(sum(e['seconds'] for e in done), 3)
        self.timings['totalSeconds'] = round(time.monotonic() - self.started, 3)
        builds = self.session.readout_builds
        manifest = {**self.fixed, 'status': status, 'prompts': self.entries,
                    'totals': {'prompts': len(done), 'planned': len(self.entries),
                               'projections': sum(e['projections'] for e in done),
                               'scoredPositions': sum(e['scoredPositions'] for e in done),
                               'bytes': sum(e['bytes'] for e in done)},
                    'fixedCosts': {'modelLoads': 1, 'readoutBuilds': builds, 'lensVerifications': builds,
                                   'jacobianPlacements': len(self.fixed['lens']['armedLayers']) * builds},
                    'timings': dict(self.timings),
                    **({'error': error} if error else {})}
        temporary = self.run / ('.' + MANIFEST + '.tmp')
        temporary.write_bytes(json.dumps(manifest, indent=2, sort_keys=True).encode() + b'\n')
        os.replace(temporary, self.run / MANIFEST)
        return manifest
