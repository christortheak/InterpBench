"""A natural language autoencoder trained elsewhere: its description, where
its tensor files are kept, and its adapters applied to a loaded base model.

An instrument's VERBALIZER is the base model plus one or more low-rank
adapters. It writes text about an activation that is added at one marked
token of its own fixed prompt (``steering.token_addition``). This module owns
everything about the instrument that is not the request: ``experiment.
nla_describe`` owns that.

**Nothing from a checkpoint is run or trusted.** The description is data with
closed key sets. An adapter is built from whitelisted numbers and a
safetensors file: no checkpoint directory is ever handed to a library loader,
and a checkpoint's own code, tokenizer, and chat template are never read.

**The arithmetic is stated here, not delegated.** For each targeted linear
layer ``W`` and each adapter ``i`` in the order the description lists them::

    y = W x + Σ_i  s_i · B_i (A_i x),      s_i = α_i / √r_i  (rank-stabilized)
                                           s_i = α_i / r_i   (otherwise)

That is the sum an adapter library computes for several active unmerged
adapters, and ``tests/test_nla_instrument.py`` checks it against that library.
The adapters are applied by forward hooks that are removed when the instrument
is released, so the base model's modules and weights are never replaced.

The portable client imports this module to parse a description. ``torch`` and
``safetensors`` are imported only inside the functions that read tensors.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat

from . import diagnostic_archives as archives

KIND = 'nla'
SCHEMA_VERSION = 1

WEIGHTS_ADAPTERS = 'adapters'
WEIGHTS_FULL_MODEL = 'fullModel'
CONVENTION_ADDITIVE_NORM_MATCHED = 'additive-norm-matched-v1'
CONVENTION_EMBEDDING_REPLACE = 'embedding-replace-fixed-scale-v1'
CONVENTIONS = (CONVENTION_ADDITIVE_NORM_MATCHED, CONVENTION_EMBEDDING_REPLACE)
#: The one site a description can name: a block's output.
SITE_RESID_POST = 'resid_post'

ROLE_VERBALIZER_ADAPTER = 'verbalizerAdapter'
ROLE_RECONSTRUCTOR = 'reconstructor'
ROLES = (ROLE_VERBALIZER_ADAPTER, ROLE_RECONSTRUCTOR)

#: Where an engine keeps an instrument's tensor files: a subfolder of its lens
#: library, one folder per file, named by the file's SHA-256. The lens
#: library's own clean-up lists only its ``.incoming`` folder and finds a lens
#: by a 64-character folder name at its root, so this subfolder is not touched.
#: In this version the files are placed here by hand (see
#: ``docs/NLA-INSTRUMENTS.md``); the placement verbs are later work and may
#: change the stored name.
LIBRARY_FOLDER = 'nla'
STORED_NAME = 'tensors.safetensors'

MAX_RECORD_BYTES = 4 * 1024**2
MAX_PROMPT_TOKENS = 4096
MAX_ADAPTERS = 8
MAX_FILES = 64
MAX_TARGET_MODULES = 64
#: Far above any published adapter's alpha (tens to a few hundred).
MAX_ALPHA = 1_000_000

_SHA = re.compile(r'[0-9a-f]{64}')
_REVISION = re.compile(r'[0-9a-f]{40}')
_MODULE_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
_REFUSED_SUFFIXES = ('.py', '.bin', '.pt', '.pth', '.pkl', '.pickle', '.ckpt')

#: A saved adapter tensor's name: ``base_model.model.<path to the blocks>
#: layers.<block>.<module path>.lora_A.weight`` (or ``lora_B``). The block and
#: the module path inside it are what bind a tensor to this engine's model;
#: the path TO the blocks differs between loaders (a text-only loader and a
#: multimodal wrapper name the same decoder stack differently), so it must be
#: one of the paths this engine's own block finder knows
#: (``steering.hooks.find_decoder_layers``) and one file must use one. A
#: block number is plain ASCII digits with no leading zero, so two names
#: cannot mean one block.
_TENSOR_NAME = re.compile(
    r'base_model\.model\.(?P<prefix>(?:[A-Za-z0-9_]+\.)*?)layers\.(?P<block>0|[1-9][0-9]*)\.'
    r'(?P<module>[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*)\.lora_(?P<half>[AB])\.weight')


#: Paths to a language model's decoder blocks, as an adapter library writes
#: them before ``layers.<block>``.
DECODER_PATHS = ('model.', 'model.language_model.', 'language_model.model.')


class InstrumentRefusal(archives.Refusal):
    """An instrument that cannot be used as described: what is wrong, in plain
    words, and a repair the reader can carry out."""

    code = 'nlaInstrumentRefused'
    repair_action = ('Correct the instrument description or the files named in the reason, then review a fresh '
                     'plan.')

    def __init__(self, message, repair=None, *, code=None):
        super().__init__(message)
        if repair:
            self.repair_action = repair
        if code:
            self.code = code


def _refuse(message, repair=None, *, code=None):
    return InstrumentRefusal(message, repair, code=code)


# --- the description -----------------------------------------------------------

@dataclass(frozen=True)
class Adapter:
    """One low-rank adapter, as whitelisted numbers and the file that holds it."""

    fileSHA256: str
    rank: int
    alpha: float
    rankStabilized: bool
    targetModules: tuple
    layers: tuple | None

    @property
    def scale(self):
        return self.alpha / math.sqrt(self.rank) if self.rankStabilized else self.alpha / self.rank

    def to_dict(self):
        return {'fileSHA256': self.fileSHA256, 'type': 'lora', 'rank': self.rank, 'alpha': self.alpha,
                'rankStabilized': self.rankStabilized, 'targetModules': list(self.targetModules),
                'layers': None if self.layers is None else list(self.layers)}


@dataclass(frozen=True)
class DeclaredFile:
    role: str
    repository: str
    revision: str
    path: str
    bytes: int
    sha256: str

    def to_dict(self):
        return {'role': self.role, 'repository': self.repository, 'revision': self.revision, 'path': self.path,
                'bytes': self.bytes, 'sha256': self.sha256}


@dataclass(frozen=True)
class Instrument:
    modelID: str
    modelRevision: str | None
    hiddenSize: int
    layerCount: int
    convention: str
    readBlock: int
    injectionBlock: int
    adapters: tuple
    injectionTokenID: int
    promptRendered: str
    promptTokenIDs: tuple
    stopTokenIDs: tuple
    explanationOpen: str | None
    explanationClose: str | None
    files: tuple
    document: dict

    @property
    def injectionPosition(self):
        """The 0-based prompt position of the injection token. ``parse``
        established that there is exactly one."""
        return self.promptTokenIDs.index(self.injectionTokenID)

    @property
    def hasReconstructor(self):
        return 'reconstructor' in self.document['nla']

    def file(self, sha):
        return next(entry for entry in self.files if entry.sha256 == sha)

    def verbalizer_files(self):
        return [self.file(adapter.fileSHA256) for adapter in self.adapters]

    def to_dict(self):
        """The effective description: what was read, in one canonical shape."""
        return self.document

    def explanation(self, raw):
        """The described text inside the declared delimiters, or ``None``
        when the output does not carry them (an unparsed output)."""
        if self.explanationOpen is None:
            return raw.strip() or None
        start = raw.find(self.explanationOpen)
        if start < 0:
            return None
        start += len(self.explanationOpen)
        end = raw.find(self.explanationClose, start)
        if end < 0:
            return None
        return raw[start:end].strip() or None


def _object(value, what, allowed, required=()):
    if not isinstance(value, dict):
        raise _refuse(f'{what} must be a JSON object.')
    unknown = sorted(set(value) - set(allowed))
    if unknown:
        raise _refuse(f'{what} has unknown key(s): ' + ', '.join(unknown) + '.',
                      'Use only the documented keys (docs/NLA-INSTRUMENTS.md). An unknown key is refused, never '
                      'ignored, because it could change what the instrument computes.')
    missing = [key for key in required if key not in value]
    if missing:
        raise _refuse(f'{what} is missing: ' + ', '.join(missing) + '.')
    return value


def _integer(value, what, *, minimum=0, maximum=None):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum or (
            maximum is not None and value > maximum):
        limit = f' of at least {minimum}' + (f' and at most {maximum}' if maximum is not None else '')
        raise _refuse(f'{what} must be an integer{limit}.')
    return value


def _text(value, what):
    if not isinstance(value, str) or not value.strip():
        raise _refuse(f'{what} must be nonempty text.')
    return value


def _site(value, what, layer_count):
    value = _object(value, what, {'block', 'site'}, ('block', 'site'))
    if value['site'] != SITE_RESID_POST:
        raise _refuse(f"{what}.site must be '{SITE_RESID_POST}' (the named block's output); this engine reads "
                      'and edits no other site.')
    block = _integer(value['block'], f'{what}.block')
    if block >= layer_count:
        raise _refuse(f'{what}.block is {block}, but the model has {layer_count} blocks (0 to {layer_count - 1}).',
                      'Blocks are numbered from 0, and the site is that block\'s OUTPUT. A source that numbers '
                      'layers from 1, or that names a block\'s input, needs converting.')
    return block


def _adapter(value, index):
    what = f'nla.verbalizer.adapters[{index}]'
    value = _object(value, what, {'fileSHA256', 'type', 'rank', 'alpha', 'rankStabilized', 'targetModules', 'layers'},
                    ('fileSHA256', 'type', 'rank', 'alpha', 'rankStabilized', 'targetModules'))
    if value['type'] != 'lora':
        raise _refuse(f"{what}.type must be 'lora'; no other adapter type is implemented.")
    if not isinstance(value['fileSHA256'], str) or not _SHA.fullmatch(value['fileSHA256']):
        raise _refuse(f"{what}.fileSHA256 must be the SHA-256 of one entry in nla.files.")
    rank = _integer(value['rank'], f'{what}.rank', minimum=1, maximum=4096)
    alpha = value['alpha']
    # The bound comes first: a whole number too large for a float cannot be
    # asked whether it is finite.
    if (isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha <= MAX_ALPHA
            or not math.isfinite(alpha)):
        raise _refuse(f'{what}.alpha must be a positive number, at most {MAX_ALPHA}.')
    if not isinstance(value['rankStabilized'], bool):
        raise _refuse(f'{what}.rankStabilized must be true or false. It selects the scaling rule '
                      '(alpha / sqrt(rank) when true, alpha / rank when false), so it is never guessed.')
    targets = value['targetModules']
    if (not isinstance(targets, list) or not targets or len(targets) > MAX_TARGET_MODULES
            or not all(isinstance(name, str) and _MODULE_NAME.fullmatch(name) for name in targets)
            or len(set(targets)) != len(targets)):
        raise _refuse(f'{what}.targetModules must be a list of distinct module names, each a plain name such as '
                      'q_proj. A pattern is refused: the modules an adapter touches are stated, not matched.')
    layers = value.get('layers')
    if layers is not None:
        if (not isinstance(layers, list) or not layers
                or not all(not isinstance(x, bool) and isinstance(x, int) and x >= 0 for x in layers)
                or len(set(layers)) != len(layers)):
            raise _refuse(f'{what}.layers must be a nonempty list of distinct 0-based block numbers, or null for '
                          'every block.')
        layers = tuple(sorted(layers))
    return Adapter(value['fileSHA256'], rank, float(alpha), value['rankStabilized'], tuple(sorted(targets)), layers)


def _declared_file(value, index):
    what = f'nla.files[{index}]'
    value = _object(value, what, {'role', 'repository', 'revision', 'path', 'bytes', 'sha256'},
                    ('role', 'repository', 'revision', 'path', 'bytes', 'sha256'))
    if value['role'] not in ROLES:
        raise _refuse(f'{what}.role must be one of ' + ', '.join(ROLES) + '.')
    _text(value['repository'], f'{what}.repository')
    if not isinstance(value['revision'], str) or not _REVISION.fullmatch(value['revision']):
        raise _refuse(f'{what}.revision must be a 40-character commit, so the file named is one file forever. '
                      'A branch name or a short hash is refused.')
    path = value['path']
    try:
        archives.parts(path)
    except archives.Refusal:
        raise _refuse(f'{what}.path must be an exact relative path inside the repository.') from None
    if any(character in path for character in '*?[]{}'):
        raise _refuse(f'{what}.path holds a pattern character. Each file is named exactly.')
    lowered = path.lower()
    if lowered.endswith(_REFUSED_SUFFIXES):
        raise _refuse(f'{what}.path names {path}, a file type that can carry code. Only safetensors files are '
                      'read; a checkpoint\'s own loader code is never fetched or run.',
                      'Name the safetensors file. If the source publishes only a pickled file, ask the source for '
                      'safetensors, or convert it yourself somewhere you trust and describe your copy.')
    if not lowered.endswith('.safetensors'):
        raise _refuse(f'{what}.path must name a .safetensors file.')
    _integer(value['bytes'], f'{what}.bytes', minimum=1)
    if not isinstance(value['sha256'], str) or not _SHA.fullmatch(value['sha256']):
        raise _refuse(f'{what}.sha256 must be 64 lowercase hexadecimal characters.')
    return DeclaredFile(value['role'], value['repository'].strip(), value['revision'], path, value['bytes'],
                        value['sha256'])


def parse(document):
    """Validate a description and return the instrument it describes.

    Every key set is closed, and every refusal names its key. A form or a
    convention that is known but not built is refused by name with the
    reason, never treated as the nearest thing that is built.
    """
    document = _object(document, 'The instrument description',
                       {'schemaVersion', 'kind', 'modelID', 'modelRevision', 'hiddenSize', 'layerCount', 'source',
                        'nla'},
                       ('schemaVersion', 'kind', 'modelID', 'hiddenSize', 'layerCount', 'nla'))
    if type(document['schemaVersion']) is not int or document['schemaVersion'] != SCHEMA_VERSION:
        raise _refuse(f'schemaVersion must be {SCHEMA_VERSION}.')
    if document['kind'] != KIND:
        raise _refuse(f"kind must be '{KIND}': this is not a natural language autoencoder's description.")
    model_id = _text(document['modelID'], 'modelID').strip()
    revision = document.get('modelRevision')
    if revision is not None and (not isinstance(revision, str) or not _REVISION.fullmatch(revision)):
        raise _refuse('modelRevision must be the 40-character commit of the base model the instrument was trained '
                      'on, or null when the source does not say.')
    hidden = _integer(document['hiddenSize'], 'hiddenSize', minimum=1)
    layer_count = _integer(document['layerCount'], 'layerCount', minimum=1)
    if 'source' in document and not isinstance(document['source'], dict):
        raise _refuse('source must be a JSON object; it is recorded as the source\'s own statement.')

    nla = _object(document['nla'], 'nla',
                  {'weights', 'convention', 'readSite', 'injectionSite', 'verbalizer', 'reconstructor', 'files',
                   'trainingCorpus', 'reportedScores'},
                  ('weights', 'convention', 'readSite', 'injectionSite', 'verbalizer', 'files'))
    if nla['weights'] == WEIGHTS_FULL_MODEL:
        raise _refuse("nla.weights is 'fullModel': the instrument's components are whole fine-tuned models, not "
                      'adapters on the base model. That form is not built.',
                      'Whole models belong in the model cache, which this operation does not yet read an '
                      'instrument from. Use an instrument published as adapters on the base model.',
                      code='nlaFormNotImplemented')
    if nla['weights'] != WEIGHTS_ADAPTERS:
        raise _refuse(f"nla.weights must be '{WEIGHTS_ADAPTERS}' or '{WEIGHTS_FULL_MODEL}'.")
    if nla['convention'] == CONVENTION_EMBEDDING_REPLACE:
        raise _refuse(f"nla.convention is '{CONVENTION_EMBEDDING_REPLACE}': the activation replaces a token's "
                      'embedding at a fixed scale. That convention is not built, and describing such an '
                      'instrument under another convention would produce text that means nothing.',
                      f"Use an instrument trained under '{CONVENTION_ADDITIVE_NORM_MATCHED}'.",
                      code='nlaConventionNotImplemented')
    if nla['convention'] != CONVENTION_ADDITIVE_NORM_MATCHED:
        raise _refuse('nla.convention must be one of: ' + ', '.join(CONVENTIONS) + '.')
    read_block = _site(nla['readSite'], 'nla.readSite', layer_count)
    injection_block = _site(nla['injectionSite'], 'nla.injectionSite', layer_count)
    for key in ('reconstructor', 'trainingCorpus', 'reportedScores'):
        if key in nla and not isinstance(nla[key], dict):
            raise _refuse(f'nla.{key} must be a JSON object.')

    files = nla['files']
    if not isinstance(files, list) or not files or len(files) > MAX_FILES:
        raise _refuse(f'nla.files must list between 1 and {MAX_FILES} files.')
    files = tuple(_declared_file(entry, index) for index, entry in enumerate(files))
    if len({entry.sha256 for entry in files}) != len(files):
        raise _refuse('nla.files lists one SHA-256 twice. Each file is listed once.')

    verbalizer = _object(nla['verbalizer'], 'nla.verbalizer',
                         {'adapters', 'injectionTokenID', 'prompt', 'stopTokenIDs', 'explanation'},
                         ('adapters', 'injectionTokenID', 'prompt'))
    adapters = verbalizer['adapters']
    if not isinstance(adapters, list) or not adapters or len(adapters) > MAX_ADAPTERS:
        raise _refuse(f'nla.verbalizer.adapters must list between 1 and {MAX_ADAPTERS} adapters, in the order '
                      'they are applied.')
    adapters = tuple(_adapter(entry, index) for index, entry in enumerate(adapters))
    by_sha = {entry.sha256: entry for entry in files}
    for index, adapter in enumerate(adapters):
        declared = by_sha.get(adapter.fileSHA256)
        if declared is None or declared.role != ROLE_VERBALIZER_ADAPTER:
            raise _refuse(f'nla.verbalizer.adapters[{index}].fileSHA256 names no file in nla.files with the role '
                          f"'{ROLE_VERBALIZER_ADAPTER}'.")
        if adapter.layers is not None and adapter.layers[-1] >= layer_count:
            raise _refuse(f'nla.verbalizer.adapters[{index}].layers names block {adapter.layers[-1]}, but the '
                          f'model has {layer_count} blocks.')
    if len({adapter.fileSHA256 for adapter in adapters}) != len(adapters):
        raise _refuse('Two verbalizer adapters name the same file. Each adapter has its own file.')
    used = {adapter.fileSHA256 for adapter in adapters}
    unused = [entry.path for entry in files if entry.role == ROLE_VERBALIZER_ADAPTER and entry.sha256 not in used]
    if unused:
        raise _refuse('nla.files lists verbalizer adapter file(s) that no adapter names: ' + ', '.join(unused)
                      + '. A file the verbalizer does not use would be required on the engine and never read.',
                      'Remove the entry, or add the adapter that uses it.')

    token = _integer(verbalizer['injectionTokenID'], 'nla.verbalizer.injectionTokenID')
    prompt = verbalizer['prompt']
    if isinstance(prompt, dict) and 'template' in prompt:
        raise _refuse('nla.verbalizer.prompt gives a template to render with the base model\'s chat template. That '
                      'form is not built.',
                      'Give the prompt as `rendered` text and its `tokenIDs`, as the source rendered them.',
                      code='nlaPromptFormNotImplemented')
    prompt = _object(prompt, 'nla.verbalizer.prompt', {'rendered', 'tokenIDs'}, ('rendered', 'tokenIDs'))
    if not isinstance(prompt['rendered'], str) or not prompt['rendered']:
        raise _refuse('nla.verbalizer.prompt.rendered must be the prompt text.')
    ids = prompt['tokenIDs']
    if (not isinstance(ids, list) or not ids or len(ids) > MAX_PROMPT_TOKENS
            or not all(not isinstance(x, bool) and isinstance(x, int) and x >= 0 for x in ids)):
        raise _refuse(f'nla.verbalizer.prompt.tokenIDs must list between 1 and {MAX_PROMPT_TOKENS} token ids.')
    occurrences = ids.count(token)
    if occurrences != 1:
        raise _refuse(f'The injection token ({token}) occurs {occurrences} times in the verbalizer prompt. It must '
                      'occur exactly once: that position is where the activation is added.',
                      'Check the injection token id and the prompt against the source. A prompt with the token '
                      'twice is ambiguous, and this engine does not choose between them.')
    stops = verbalizer.get('stopTokenIDs')
    stops = [] if stops is None else stops
    if not isinstance(stops, list) or len(stops) > 16 or not all(
            not isinstance(x, bool) and isinstance(x, int) and x >= 0 for x in stops):
        raise _refuse('nla.verbalizer.stopTokenIDs must be a list of at most 16 token ids.')
    opening = closing = None
    if verbalizer.get('explanation') is not None:
        marks = _object(verbalizer['explanation'], 'nla.verbalizer.explanation', {'open', 'close'}, ('open', 'close'))
        opening, closing = _text(marks['open'], 'nla.verbalizer.explanation.open'), _text(
            marks['close'], 'nla.verbalizer.explanation.close')

    try:
        effective = json.loads(archives.encoded(document))
    except ValueError:
        raise _refuse('The instrument description holds a number that is not finite.') from None
    effective['modelID'] = model_id
    effective['modelRevision'] = revision
    effective['nla']['verbalizer']['adapters'] = [adapter.to_dict() for adapter in adapters]
    effective['nla']['verbalizer']['stopTokenIDs'] = list(stops)
    effective['nla']['files'] = [entry.to_dict() for entry in files]
    return Instrument(model_id, revision, hidden, layer_count, nla['convention'], read_block, injection_block,
                      adapters, token, prompt['rendered'], tuple(ids), tuple(stops), opening, closing, files,
                      effective)


def instrument_id(instrument):
    """An instrument's name: ``nla-`` and 32 hexadecimal characters taken
    from its effective description. The same description gives the same name
    on any machine, however its source files were laid out, and a changed
    description is another instrument."""
    identity = {'kind': KIND, 'effectiveDescriptionSHA256': archives.digest(instrument.to_dict())}
    return 'nla-' + archives.digest(identity)[:32]


def read_record(root, relative):
    """The instrument a workspace-relative description file describes, the
    SHA-256 of that file's bytes, and the SHA-256 of the effective
    description."""
    try:
        archives.parts(relative)
        path = archives.ordinary(root, relative, missing=True)
    except archives.Refusal:
        raise _refuse('The instrument description must be an ordinary file in the workspace: ' + str(relative)) from None
    if not path.is_file():
        raise _refuse('The instrument description is missing: ' + relative,
                      'Write the description (docs/NLA-INSTRUMENTS.md) and name its workspace-relative path.')
    if path.stat().st_size > MAX_RECORD_BYTES:
        raise _refuse(f'The instrument description is larger than {MAX_RECORD_BYTES // 1024**2} MiB. It describes '
                      'the files; it does not contain them.')
    data = path.read_bytes()
    try:
        document = json.loads(data)
    except (ValueError, RecursionError):
        raise _refuse('The instrument description is not JSON this engine can read: ' + relative) from None
    instrument = parse(document)
    return instrument, hashlib.sha256(data).hexdigest(), archives.digest(instrument.to_dict())


# --- an adapter library's own configuration, reduced to the whitelist -----------

#: Keys whose value cannot change what a loaded adapter computes at inference.
#: ``revision`` is among them for the arithmetic only: it names the version
#: of the base model the adapter was trained against, and an import compares
#: it with the description's (:func:`peft_base_revision`).
_PEFT_INERT = {'inference_mode', 'lora_dropout', 'peft_version', 'revision', 'task_type',
               'megatron_core', 'qalora_group_size'}
#: How the adapter's own matrices were first filled, where that says nothing
#: about the base model. Every other initialization (PiSSA, OLoRA, CorDA,
#: EVA, LoftQ, and any this version has not reviewed) also rewrites the base
#: weights when the adapter is loaded, so an adapter that still names one
#: cannot be applied to the unmodified base.
_PEFT_PLAIN_INITIALIZATION = (True, False, 'gaussian', 'orthogonal')
#: Keys that must be empty, false, or null. Each names a feature that changes
#: the arithmetic, or lets a file choose code or extra weights to load.
_PEFT_MUST_BE_EMPTY = {
    'modules_to_save': 'saved extra modules (whole replacement weights beside the adapter)',
    'layer_replication': 'layer replication (the adapter changes the model\'s depth)',
    'auto_mapping': 'automatic class mapping (the file names a class to load)',
    'use_dora': 'weight-decomposed adaptation (DoRA)',
    'use_qalora': 'quantization-aware adaptation',
    'use_bdlora': 'block-diagonal adaptation',
    'alora_invocation_tokens': 'activated adaptation',
    'arrow_config': 'adapter routing',
    'corda_config': 'a variant initialization that changes the base weights',
    'eva_config': 'a variant with per-module ranks',
    'kasa_config': 'a variant that changes the base weights',
    'loftq_config': 'a variant that changes the base weights',
    'lora_ga_config': 'a variant that changes the base weights',
    'megatron_config': 'another framework\'s layers',
    'monteclora_config': 'a sampling variant',
    'velora_config': 'a compression variant',
    'target_parameters': 'adapters on bare parameters',
    'trainable_token_indices': 'retrained token embeddings',
    'rank_pattern': 'per-module ranks',
    'alpha_pattern': 'per-module scaling',
    'layers_pattern': 'a layer-name pattern',
    'exclude_modules': 'excluded modules',
    'ensure_weight_tying': 'weight tying',
    'lora_bias': 'adapter bias terms',
    'fan_in_fan_out': 'transposed weights',
}
_PEFT_READ = {'peft_type', 'r', 'lora_alpha', 'use_rslora', 'target_modules', 'layers_to_transform', 'bias',
              'base_model_name_or_path'}


def adapter_from_peft_config(document, *, model_id, file_sha256, index=0):
    """One ``nla.verbalizer.adapters`` entry from an adapter library's
    ``adapter_config.json``, or a refusal naming what it asks for.

    The configuration is read as data. Only the fields that define plain
    low-rank adaptation are carried over; a field that would change the
    arithmetic or load anything else must be empty; and a field this version
    does not know is refused, because an unknown field is an unreviewed
    feature.
    """
    if not isinstance(document, dict):
        raise _refuse('The adapter configuration must be a JSON object.')
    unknown = sorted(set(document) - _PEFT_READ - _PEFT_INERT - set(_PEFT_MUST_BE_EMPTY) - {'init_lora_weights'})
    if unknown:
        raise _refuse('The adapter configuration has field(s) this version does not know: ' + ', '.join(unknown)
                      + '. An unknown field is refused, because it may change what the adapter computes.',
                      'Report the field names; a reviewed release can add them to the whitelist or name them as '
                      'refused.')
    if document.get('peft_type') != 'LORA':
        raise _refuse(f"The adapter type is {document.get('peft_type')!r}; only plain low-rank adapters (LORA) are "
                      'built.')
    for key, feature in _PEFT_MUST_BE_EMPTY.items():
        if document.get(key):
            raise _refuse(f'The adapter configuration uses {feature} (`{key}`), which this engine does not apply. '
                          'Loading the adapter without it would compute something else.',
                      'Use an adapter that is plain low-rank adaptation on named modules.')
    if document.get('bias', 'none') != 'none':
        raise _refuse('The adapter configuration trains bias terms (`bias`), which this engine does not apply.')
    initialization = document.get('init_lora_weights', True)
    if not any(initialization is plain or (isinstance(plain, str) and initialization == plain)
               for plain in _PEFT_PLAIN_INITIALIZATION):
        raise _refuse(f'The adapter configuration names the initialization {initialization!r} (`init_lora_weights`). '
                      'An adapter saved that way expects base weights that were rewritten when it was made, and '
                      'this engine applies an adapter to the unmodified base model.',
                      'Use an adapter that was converted to plain low-rank adaptation before it was published.')
    declared = document.get('base_model_name_or_path')
    # Null and the empty string both mean the configuration names no model.
    if declared and declared != model_id:
        raise _refuse(f'The adapter was trained on {declared!r}, not {model_id}.',
                      'Describe the instrument for the model it was trained on.')
    targets = document.get('target_modules')
    if isinstance(targets, str):
        raise _refuse('The adapter configuration gives its target modules as a pattern. The modules an adapter '
                      'touches are stated as a list of names, not matched.')
    layers = document.get('layers_to_transform')
    if isinstance(layers, int) and not isinstance(layers, bool):
        layers = [layers]
    if not isinstance(document.get('use_rslora'), bool):
        raise _refuse('The adapter configuration does not say whether scaling is rank-stabilized (`use_rslora`). '
                      'It selects the scaling rule, so it is never guessed.')
    entry = {'fileSHA256': file_sha256, 'type': 'lora', 'rank': document.get('r'), 'alpha': document.get('lora_alpha'),
             'rankStabilized': document['use_rslora'], 'targetModules': targets, 'layers': layers}
    return _adapter(entry, index).to_dict()


def peft_base_revision(document):
    """The base model revision an adapter library's configuration names, or
    ``None`` when it names none. It may be a commit or a name that can move
    (a branch or a tag); :func:`is_commit` tells them apart."""
    value = document.get('revision') if isinstance(document, dict) else None
    if value is None:
        return None
    if not isinstance(value, str):
        raise _refuse('The adapter configuration\'s `revision` is not text. It names the version of the base model '
                      'the adapter was trained against.')
    return value.strip() or None


def is_commit(revision):
    """True for a 40-character commit in either case: the only revision that
    names one version of a model forever."""
    return isinstance(revision, str) and re.fullmatch(r'[0-9a-fA-F]{40}', revision) is not None


# --- where the tensor files are kept --------------------------------------------

def library():
    """This engine's folder for instrument files, or ``None`` when it has no
    lens library."""
    from ..jlens import lens_library
    base = lens_library.root()
    return None if base is None else Path(base)


def stored_path(base, sha):
    """Where a file with this SHA-256 is kept under a library folder."""
    try:
        return archives.ordinary(base, f'{LIBRARY_FOLDER}/{sha}/{STORED_NAME}', missing=True)
    except archives.Refusal:
        raise _refuse(f'The instrument library holds a symbolic link, or a file where a folder belongs, at '
                      f'{LIBRARY_FOLDER}/{sha}. Nothing was read there.',
                      'Replace it with an ordinary folder holding the file, then review again.') from None


def holdings(instrument, *, roles=(ROLE_VERBALIZER_ADAPTER,)):
    """What this engine holds of the instrument's files: an existence and
    size check, never a hash (a job hashes the bytes it reads: ``read_verified``).

    Returns ``{'library': path or None, 'files': [...]}``. Nothing is refused
    here: an authoring machine holds none of the files by design, and says so.
    """
    base = library()
    files = []
    for entry in instrument.files:
        if entry.role not in roles:
            continue
        row = {'role': entry.role, 'sha256': entry.sha256, 'bytes': entry.bytes, 'path': entry.path,
               'repository': entry.repository, 'revision': entry.revision, 'held': False}
        if base is not None:
            stored = stored_path(base, entry.sha256)
            try:
                seen = os.lstat(stored)
            except (FileNotFoundError, NotADirectoryError):
                seen = None
            if seen is not None and stat.S_ISREG(seen.st_mode):
                if seen.st_size == entry.bytes:
                    row['held'] = True
                else:
                    row['problem'] = (f'a file is there, but it is {seen.st_size} bytes and the description '
                                      f'declares {entry.bytes}')
        files.append(row)
    return {'library': None if base is None else str(base), 'files': files}


def placement_repair(held):
    """How to place missing files by hand, for the rows of ``holdings``."""
    if held['library'] is None:
        return ('This engine has no lens library, and instrument files are kept in one. Set '
                '`STEERLAB_LENS_LIBRARY_ROOT` to a folder the engine can read (a site profile sets it from its '
                '`lensLibrary` folder), start the engine again, then place the files and review a fresh plan.')
    missing = [row for row in held['files'] if not row['held']]
    lines = [f"{row['repository']} at {row['revision']}, file {row['path']} -> "
             f"{held['library']}/{LIBRARY_FOLDER}/{row['sha256']}/{STORED_NAME}" for row in missing]
    return ('Place each file on the engine under its SHA-256, then review a fresh plan: ' + '; '.join(lines)
            + '. Download the exact revision, and check each file\'s SHA-256 before you place it.')


def require_held(held):
    """Refuse a plan whose instrument files this engine does not hold."""
    missing = [row for row in held['files'] if not row['held']]
    if held['library'] is not None and not missing:
        return
    if held['library'] is None:
        reason = 'This engine has no lens library, so it holds none of the instrument\'s files.'
    else:
        reason = (f"This engine does not hold {len(missing)} of the instrument's {len(held['files'])} file(s): "
                  + '; '.join(row['path'] + ' (' + (row.get('problem') or 'not there') + ')' for row in missing) + '.')
    raise _refuse(reason, placement_repair(held), code='nlaFilesNotHeld')


def verified(instrument, sha):
    """The held file for a declared SHA-256, after hashing it, with the
    fingerprint that file had BEFORE it was hashed.

    This is the check a plan makes when a held file's header is not the
    declared layout, to say whether the file is the wrong file. A job does
    not use it: a job builds its tensors from the bytes it hashed
    (:func:`read_verified`), which needs no fingerprint.

    The fingerprint is taken first, the hash is of the file that fingerprint
    names (the opened file is checked against it), and the fingerprint is
    checked again when the hash is done, so a file put in its place or
    written in place while it was hashed is refused. One pass over the file.
    The fingerprint is the file system's record of the file, and says
    nothing about a folder above it."""
    base = library()
    held = holdings(instrument, roles=ROLES)
    row = next(item for item in held['files'] if item['sha256'] == sha)
    if base is None or not row['held']:
        require_held({'library': held['library'], 'files': [row]})
    path = stored_path(base, sha)
    try:
        fingerprint = _fingerprint(path)
        with open(path, 'rb') as stream:
            opened = os.fstat(stream.fileno())
            if (opened.st_dev, opened.st_ino) != fingerprint[:2]:
                raise _changed(path)
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    except FileNotFoundError:
        raise _changed(path) from None
    except OSError as exc:
        raise _unreadable(row, exc) from None
    if actual != sha:
        raise _refuse(f"The file held for {row['path']} has SHA-256 {actual}, not the declared {sha}. No tensor "
                      'was read from it.',
                      'Remove that file from the engine, place the exact file the description declares, then '
                      'review a fresh plan.', code='nlaFileBytesDiffer')
    unchanged(path, fingerprint)
    return path, fingerprint


def _fingerprint(path):
    """What names one unchanged file: where it is stored, its size, and when
    its bytes and its record last changed. A file put in its place has
    another identity, and a write in place moves the times."""
    value = os.stat(path, follow_symlinks=False)
    if not stat.S_ISREG(value.st_mode):
        raise OSError(errno.EINVAL, 'not an ordinary file')
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns, value.st_mode)


def _unreadable(row, exc):
    return _refuse(f"The engine holds a file for {row['path']} and cannot read it "
                   f"({exc.strerror or type(exc).__name__}).",
                   'Make the file an ordinary file that the engine\'s account can read, then review a fresh '
                   'plan.', code='nlaFileUnreadable')


def read_verified(instrument, sha):
    """The tensors of the held file for a declared SHA-256, built from the
    bytes that were hashed: ``{name: tensor}`` on the CPU.

    The file is opened once and read once. The SHA-256 is of those bytes,
    and the tensors are built from those same bytes, so a report that names
    this SHA-256 names what was used, whatever happens to the file, or to a
    folder above it, before, during, or after the read. Nothing here rests
    on the file system's record of the file.

    The cost is host memory: the file's length while it is hashed, and about
    that again for the tensors, which are held until they are placed on the
    model. A safetensors file is data; nothing in it is run.
    """
    base = library()
    held = holdings(instrument, roles=ROLES)
    row = next(item for item in held['files'] if item['sha256'] == sha)
    if base is None or not row['held']:
        require_held({'library': held['library'], 'files': [row]})
    path = stored_path(base, sha)
    try:
        data = _read_file(path, row['bytes'])
    except FileNotFoundError:
        raise _changed(path) from None
    except OSError as exc:
        raise _unreadable(row, exc) from None
    if len(data) != row['bytes']:
        raise _refuse(f"The file held for {row['path']} is not the declared {row['bytes']} bytes long, so it is "
                      'not the declared file. No tensor was read from it.',
                      'Remove that file from the engine, place the exact file the description declares, then '
                      'review a fresh plan.', code='nlaFileBytesDiffer')
    actual = hashlib.sha256(data).hexdigest()
    if actual != sha:
        raise _refuse(f"The file held for {row['path']} has SHA-256 {actual}, not the declared {sha}. No tensor "
                      'was read from it.',
                      'Remove that file from the engine, place the exact file the description declares, then '
                      'review a fresh plan.', code='nlaFileBytesDiffer')
    from safetensors.torch import load
    try:
        return load(data)
    except Exception as exc:  # noqa: BLE001 - any failure to parse is the answer
        raise _refuse(f'The adapter file does not open as safetensors ({type(exc).__name__}).',
                      'Place the exact file the description declares.') from None


def _read_file(path, expected):
    """An ordinary file's bytes from one open: at most one byte more than
    ``expected``, so a file of another length is seen and not read through.
    A symbolic link is not followed."""
    # Non-blocking, so that a pipe put at the path cannot hold the open.
    descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise OSError(errno.EINVAL, 'not an ordinary file')
        stream = os.fdopen(descriptor, 'rb')
    except BaseException:
        os.close(descriptor)
        raise
    with stream:
        # A buffered reader reads until it has every byte asked for; one raw
        # read of a file of more than 2 GiB can return fewer.
        return stream.read(expected + 1)


def _changed(path):
    return _refuse('An instrument file changed on the engine while the job was reading it, so what was read is '
                   'not known to be what was verified: ' + str(Path(path).parent.name),
                   'Leave the library as it is while a job runs, then submit the job again.',
                   code='nlaFileBytesDiffer')


def unchanged(path, fingerprint):
    """Refuse when a file is not the one that was hashed: replaced or
    rewritten between the hash and the end of the read."""
    try:
        now = _fingerprint(path)
    except OSError:
        now = None
    if now != fingerprint:
        raise _changed(path)


# --- an adapter file's layout, from its header -----------------------------------

@dataclass(frozen=True)
class TensorSite:
    """One adapted linear layer: block, module path inside the block, and
    the two tensors' names and shapes."""

    block: int
    module: str
    nameA: str
    nameB: str
    shapeA: tuple
    shapeB: tuple


def adapter_layout(path, adapter, layer_count):
    """Every adapted layer an adapter file declares, checked against the
    whitelisted description. Reads the file's header only.

    Refused: a tensor whose name is not a plain low-rank pair on a module
    inside a block (so a saved extra module, an embedding adapter, or a
    decomposed adapter's magnitudes cannot pass), a module the description
    does not target, a block outside the model or the declared layers, a
    missing half, and a rank other than the declared one.
    """
    from safetensors import safe_open
    try:
        with safe_open(str(path), framework='np') as handle:
            names = list(handle.keys())
            slices = {name: handle.get_slice(name) for name in names}
            shapes = {name: tuple(slices[name].get_shape()) for name in names}
            kinds = {name: str(slices[name].get_dtype()) for name in names}
    except Exception as exc:  # noqa: BLE001 - any failure to open is the answer
        raise _refuse(f'The adapter file does not open as safetensors ({type(exc).__name__}).',
                      'Place the exact file the description declares.') from None
    sites = layout(shapes, adapter, layer_count)
    # The header names each tensor's type, so a plan can say what the job
    # would otherwise find only after the model has loaded.
    whole = sorted(name for name in names if kinds[name] not in _FLOAT_KINDS)
    if whole:
        raise _refuse(f'The adapter file holds {len(whole)} tensor(s) that are not floating-point numbers, for '
                      'example ' + ', '.join(whole[:3]) + '.',
                      'Place the exact file the description declares; if it is that file, the instrument is '
                      'damaged at its source.')
    return sites


#: The safetensors names of the floating-point types.
_FLOAT_KINDS = {'F16', 'BF16', 'F32', 'F64'}


def layout(shapes, adapter, layer_count):
    """:func:`adapter_layout`, from tensor names and shapes already read
    (``{name: shape}``). Names are taken in sorted order, so a refusal's
    examples do not depend on how the names were read."""
    names = sorted(shapes)
    halves, prefixes, strangers = {}, set(), []
    for name in names:
        match = _TENSOR_NAME.fullmatch(name)
        if match is None:
            strangers.append(name)
            continue
        prefixes.add(match['prefix'])
        halves.setdefault((int(match['block']), match['module']), {})[match['half']] = name
    if strangers:
        raise _refuse(f'The adapter file holds {len(strangers)} tensor(s) that are not a plain low-rank pair on a '
                      'module inside a block, for example ' + ', '.join(strangers[:3]) + '. This engine applies '
                      'only plain low-rank adapters, and applying this file without those tensors would compute '
                      'something else.')
    if len(prefixes) > 1:
        raise _refuse('The adapter file addresses blocks under more than one path (' + ', '.join(
            sorted(repr(p) for p in prefixes)) + '), so a tensor cannot be bound to one stack of blocks.')
    foreign = sorted(prefixes - set(DECODER_PATHS))
    if foreign:
        raise _refuse(f'The adapter file addresses blocks at `{foreign[0]}layers`, which is not a path to a '
                      "language model's decoder blocks that this engine knows (" + ', '.join(
                          f'`{path}layers`' for path in DECODER_PATHS) + '). Its tensors may belong to another '
                      'stack of blocks, such as a vision encoder.',
                      'Use an adapter trained on the language model. If this is one, report the path; a reviewed '
                      'release can add it.')
    if not halves:
        raise _refuse('The adapter file holds no adapter tensors.')
    targets = set(adapter.targetModules)
    sites = []
    for (block, module), pair in sorted(halves.items()):
        where = f'block {block}, module {module}'
        if set(pair) != {'A', 'B'}:
            raise _refuse(f'The adapter file holds only one half of the pair at {where}.')
        if block >= layer_count:
            raise _refuse(f'The adapter file adapts {where}, but the model has {layer_count} blocks.')
        if adapter.layers is not None and block not in adapter.layers:
            raise _refuse(f'The adapter file adapts {where}, a block the description\'s `layers` does not list.')
        if module.rsplit('.', 1)[-1] not in targets:
            raise _refuse(f'The adapter file adapts {where}, a module the description\'s `targetModules` does not '
                          'list.')
        shape_a, shape_b = shapes[pair['A']], shapes[pair['B']]
        if len(shape_a) != 2 or len(shape_b) != 2 or shape_a[0] != adapter.rank or shape_b[1] != adapter.rank:
            raise _refuse(f'The adapter tensors at {where} have shapes {list(shape_a)} and {list(shape_b)}, which '
                          f'are not a rank-{adapter.rank} pair on a linear layer.')
        sites.append(TensorSite(block, module, pair['A'], pair['B'], shape_a, shape_b))
    return sites


# --- applying adapters to a loaded model ------------------------------------------

def bind(sites, adapter, blocks):
    """The linear layer each site adapts in this model, in the same order.

    Refused: a module the model does not have, one that is not a plain
    linear layer, a shape that does not fit it, and a targeted linear layer
    in a covered block that the file has no tensors for (the adapter was
    trained with one there, so a model without it is not the verbalizer).
    """
    import torch
    modules, bound = [], set()
    for site in sites:
        where = f'block {site.block}, module {site.module}'
        try:
            module = blocks[site.block].get_submodule(site.module)
        except (AttributeError, IndexError):
            raise _refuse(f'The adapter adapts {where}, which this model does not have.',
                          'Check that the instrument was trained on this model and revision.') from None
        if type(module) is not torch.nn.Linear:
            raise _refuse(f'The adapter adapts {where}, which is a {type(module).__name__} here, not a plain '
                          'linear layer. Only plain linear layers are adapted.')
        if site.shapeA[1] != module.in_features or site.shapeB[0] != module.out_features:
            raise _refuse(f'The adapter tensors at {where} are for a layer of {site.shapeA[1]} inputs and '
                          f'{site.shapeB[0]} outputs; this model\'s has {module.in_features} and '
                          f'{module.out_features}.',
                          'Check that the instrument was trained on this model and revision.')
        modules.append(module)
        bound.add((site.block, site.module))
    targets = set(adapter.targetModules)
    covered = range(len(blocks)) if adapter.layers is None else adapter.layers
    uncovered = []
    for block in covered:
        for name, module in blocks[block].named_modules():
            if name and type(module) is torch.nn.Linear and name.rsplit('.', 1)[-1] in targets \
                    and (block, name) not in bound:
                uncovered.append(f'block {block} {name}')
    if uncovered:
        raise _refuse(f'The adapter file has no tensors for {len(uncovered)} targeted linear layer(s) of this '
                      'model, for example ' + ', '.join(uncovered[:3]) + '. An adapter trained on these modules '
                      'has a pair for each.',
                      'Check that the instrument was trained on this model and revision, and that the '
                      'description\'s `targetModules` and `layers` are the source\'s.')
    return modules


def load_adapter(source, adapter, blocks, *, layer_count):
    """An adapter's tensors, bound to this model's layers and placed with
    them: ``[(module, A, B, scale), ...]``. Values must be finite.

    ``source`` is what :func:`read_verified` returned, the tensors built
    from the bytes that were hashed; a job passes that and opens no file
    here. A path is read as it is, with no check of its bytes, for a caller
    that has no declared hash to hold it to.
    """
    import torch
    if isinstance(source, dict):
        tensors = source
    else:
        from safetensors.torch import load_file
        try:
            tensors = load_file(str(source), device='cpu')
        except Exception as exc:  # noqa: BLE001 - any failure to open is the answer
            raise _refuse(f'The adapter file does not open as safetensors ({type(exc).__name__}).',
                          'Place the exact file the description declares.') from None
    sites = layout({name: tuple(tensor.shape) for name, tensor in tensors.items()}, adapter, layer_count)
    modules = bind(sites, adapter, blocks)
    loaded = []
    for site, module in zip(sites, modules):
        pair = []
        for name in (site.nameA, site.nameB):
            tensor = tensors[name]
            if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
                raise _refuse(f'The adapter tensor {name} holds values that are not finite numbers.',
                              'Place the exact file the description declares; if it is that file, the '
                              'instrument is damaged at its source.')
            pair.append(tensor.to(device=module.weight.device, dtype=module.weight.dtype))
        loaded.append((module, pair[0], pair[1], adapter.scale))
    return loaded


def _delta_hook(pairs):
    import torch.nn.functional as functional

    def hook(_module, inputs, output):
        x = inputs[0]
        result = output
        for a, b, scale in pairs:
            result = result + functional.linear(functional.linear(x.to(a.dtype), a), b) * scale
        return result.to(output.dtype)
    return hook


@contextmanager
def attached(adapters):
    """Apply loaded adapters for the duration of the block.

    ``adapters`` is a list, in the description's order, of what
    :func:`load_adapter` returned. Each adapted layer computes
    ``W x + Σ s·B(A x)`` over its adapters in that order. The model's own
    modules and weights are not replaced; leaving the block removes every
    hook, so the model is the base model again.
    """
    per_module, order = {}, []
    for loaded in adapters:
        for module, a, b, scale in loaded:
            if id(module) not in per_module:
                per_module[id(module)] = []
                order.append(module)
            per_module[id(module)].append((a, b, scale))
    handles = []
    try:
        for module in order:
            handles.append(module.register_forward_hook(_delta_hook(per_module[id(module)])))
        yield len(order)
    finally:
        for handle in handles:
            handle.remove()
