"""Describe directions in words with an imported natural language autoencoder.

The instrument's verbalizer (``nla_instrument``) is the base model plus the
instrument's adapters. For each direction it is given, this operation adds
the direction at the one marked token of the verbalizer's own prompt
(``steering.token_addition``) and keeps the text the verbalizer writes.

**Direct mode only.** The direction is the vector file's row at the
instrument's read site: the layer the instrument was trained to read. Only
the direction enters; the vector's length does not.

**A description is never shown alone.** Each direction is described several
times (once greedily, then sampled with recorded seeds), and beside it the
same is done for its negation and for random directions. A theme that also
appears for random directions may be less specific to the chosen vector. A
few random directions cannot say where such a theme comes from, and a theme
they lack is only weak evidence that it is specific.

**The report names the inputs that were used.** Each workspace input is read
once, hashed, and loaded from those same bytes, and a queued job compares
them with the plan that was reviewed (:func:`_require_reviewed`).

The result is exploratory evidence. It enters no frozen manifest and adds no
freeze gate. An interrupted run publishes nothing: the run directory appears
only when every description is written.

The portable client imports this module to check a request, so ``torch`` and
the engine's model code are imported only inside :func:`describe`.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import contextvars
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import time
import uuid

from . import diagnostic_archives as archives
from . import nla_instrument as instruments

OPERATION = 'nla-describe'
RUN_TYPE = 'nla-describe'
REPORT = 'report.json'
ROWS = 'descriptions.jsonl'
SCHEMA_VERSION = 1
MODE_DIRECT = 'direct'

#: The engine whose activations a direction must come from. Activations do
#: not transfer between engines (``steering.vector_store.SUBSTRATE``; a test
#: holds the two equal).
NATIVE_SUBSTRATE = 'python-hf-transformers'

DTYPES = ('bfloat16', 'float16', 'float32', 'auto')
_DTYPE_BYTES = {'bfloat16': 2, 'float16': 2, 'float32': 4}
MAX_DIRECTIONS = 64
MAX_RANDOM_DIRECTIONS = 16
MAX_SAMPLED = 32
MAX_NEW_TOKENS = 2048
#: The source instruments sample from the plain temperature-scaled
#: distribution: no nucleus and no top-k cut. Stated in every report.
SAMPLING_TOP_P = 1.0
SAMPLING_TOP_K = 0

ROLE_DIRECTION = 'direction'
ROLE_NEGATION = 'negation'
ROLE_RANDOM = 'random'

_ABOUT_TEXT = (
    'A description is text written by a separately trained verbalizer about a direction. It is not a measurement '
    'of the described model, and it can state specifics (names, places, cases, and numbers) that the direction '
    'does not carry.')
_ABOUT_SOURCE = (
    'The verbalizer was trained on activations the model produces. A vector made to steer can lie far from '
    'those, and fluent text does not show that the vector was read as intended.')
_AFTER_CONTROLS = (
    'Only the direction enters. The vector\'s length, and any strength an agent would apply to it, do not.',
    'Direct mode reads a vector at the layer the instrument was trained to read. It does not show what an agent '
    'that steers at another layer does to that layer.',
    'No reconstruction score is computed in this version, so no description carries a consistency score.',
    'Exploratory evidence: it enters no frozen manifest and supports no confirmatory claim on its own.',
)
_NEXT_TEST = ('A promising difference suggests a hypothesis to test on fresh prompts. It does not establish what '
              'the direction does.')


def limitations(negation, random_directions):
    """What a reader must hold in mind, written for the controls this run
    actually has: a run without a comparison is told so, with how to add one."""
    if negation and random_directions:
        controls = ('Read a direction\'s descriptions beside those of its negation and of the random directions. '
                    'A theme that also appears for random directions may be less specific to your chosen vector. '
                    + _NEXT_TEST)
    elif random_directions:
        controls = ('Read a direction\'s descriptions beside those of the random directions. A theme that also '
                    'appears for random directions may be less specific to your chosen vector. This run does not '
                    'describe the negation; set negation to true to add it. ' + _NEXT_TEST)
    elif negation:
        controls = ('Read a direction\'s descriptions beside those of its negation. This run describes no random '
                    'direction, so nothing in it shows which themes the verbalizer writes for an unrelated '
                    'direction; set randomDirections above 0 to add that comparison. ' + _NEXT_TEST)
    else:
        controls = ('This run offers no comparison: it describes neither the negation nor a random direction. '
                    'Set negation to true, or randomDirections above 0, before reading any theme as specific to '
                    'the vector.')
    result = [_ABOUT_TEXT, controls]
    if random_directions:
        result.append(
            f'{random_directions} random direction(s) is a small comparison. Each is one direction described '
            'several times, so the repeated descriptions are not independent, and a theme the random directions '
            'lack is weak evidence that the theme is specific. Unrelated vectors from the same layer are a '
            'stronger comparison.')
    return result + [_ABOUT_SOURCE, *_AFTER_CONTROLS]


#: The default request's limitations (the negation and three random directions).
LIMITATIONS = tuple(limitations(True, 3))


class DescribeError(archives.Refusal):
    code = 'nlaDescribeRefused'
    repair_action = ('Correct the instrument, the directions, or the settings named in the reason, review a fresh '
                     'plan, then submit its exact planSHA256.')


def _refuse(reason, repair=None):
    error = DescribeError(reason)
    if repair:
        error.repair_action = repair
    return error


def _relative(value, key):
    try:
        archives.parts(value)
    except archives.Refusal as exc:
        raise _refuse(f'{key}: {exc}', 'Name a path inside the workspace, relative to its root.') from None


def _count(value, key, *, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise _refuse(f'{key} must be an integer from {minimum} to {maximum}.')
    return value


@dataclass(frozen=True)
class DescribeConfig:
    modelID: str
    revision: str
    instrumentRecord: str
    directions: list
    negation: bool = True
    randomDirections: int = 3
    sampledDescriptions: int = 4
    temperature: float = 0.7
    #: The first live run's descriptions ran 177 to 256 tokens (median 217)
    #: and four of 25 stopped at a 256-token cap without their closing mark.
    maxNewTokens: int = 384
    seed: int = 0
    dtype: str = 'bfloat16'
    device: str | None = None

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise _refuse('The describe config must be a JSON object.')
        unknown = sorted(set(value) - set(cls.__dataclass_fields__))
        if unknown:
            raise _refuse('Unknown describe config key(s): ' + ', '.join(unknown) + '.',
                          'Use only the documented nla-describe fields.')
        missing = [key for key in ('modelID', 'revision', 'instrumentRecord', 'directions') if key not in value]
        if missing:
            raise _refuse('Name the model, its exact revision, the instrument description, and the directions '
                          '(missing: ' + ', '.join(missing) + ').')
        value = dict(value)
        for key in ('modelID', 'revision', 'instrumentRecord'):
            if not isinstance(value[key], str) or not value[key].strip():
                raise _refuse(f'{key} must be a nonempty string.')
            value[key] = value[key].strip()
        _relative(value['instrumentRecord'], 'instrumentRecord')
        directions = value['directions']
        if (not isinstance(directions, list) or not directions or len(directions) > MAX_DIRECTIONS
                or not all(isinstance(x, str) and x.strip() for x in directions)):
            raise _refuse(f'directions must list between 1 and {MAX_DIRECTIONS} vector artifacts.')
        for reference in directions:
            _relative(reference, 'directions')
        if len(set(directions)) != len(directions):
            raise _refuse('List each direction once.')
        value['directions'] = list(directions)
        if not isinstance(value.get('negation', True), bool):
            raise _refuse('negation must be true or false.')
        _count(value.get('randomDirections', 3), 'randomDirections', minimum=0, maximum=MAX_RANDOM_DIRECTIONS)
        # At least one sampled description: a single description is never
        # the whole reading of a direction.
        _count(value.get('sampledDescriptions', 4), 'sampledDescriptions', minimum=1, maximum=MAX_SAMPLED)
        _count(value.get('maxNewTokens', 384), 'maxNewTokens', minimum=1, maximum=MAX_NEW_TOKENS)
        _count(value.get('seed', 0), 'seed', minimum=0, maximum=2**31 - 1)
        temperature = value.get('temperature', 0.7)
        if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
                or not math.isfinite(temperature) or not 0 < temperature <= 2):
            raise _refuse('temperature must be a number above 0 and at most 2. It applies to the sampled '
                          'descriptions; the first description of every direction is greedy.')
        value['temperature'] = float(temperature)
        if value.get('dtype', 'bfloat16') not in DTYPES:
            raise _refuse('dtype must be one of ' + ', '.join(DTYPES) + '.')
        if value.get('device') is not None and (not isinstance(value['device'], str) or not value['device'].strip()):
            raise _refuse('device must be a nonempty string such as cuda, mps, or cpu; omit it for the engine '
                          'default.')
        return cls(**value)

    def to_dict(self):
        return asdict(self)

    @property
    def rows_per_direction(self):
        return 1 + int(self.negation) + self.randomDirections

    @property
    def descriptions_per_row(self):
        return 1 + self.sampledDescriptions

    @property
    def generations(self):
        return len(self.directions) * self.rows_per_direction * self.descriptions_per_row


# --- review ----------------------------------------------------------------------

def cached_tokenizer(config):
    """The pinned revision's own tokenizer from the local cache, or why it is
    unavailable. Nothing is downloaded, and nothing is read from a checkpoint."""
    from .jlens_probe_batch import cached_tokenizer as cached
    return cached(config)


def _require_model(config, instrument):
    if instrument.modelID != config.modelID:
        raise _refuse(f'The instrument was trained on {instrument.modelID}, not {config.modelID}. A verbalizer '
                      'reads the residual stream of the model it was trained on.',
                      'Describe directions of the model the instrument was trained on.')
    if instrument.modelRevision is None:
        return ('The instrument\'s source does not say which revision of the model it was trained on. The run '
                'proceeds and records that the trained-on revision is unknown.')
    if instrument.modelRevision.lower() != config.revision.lower():
        raise _refuse(f'The instrument was trained on revision {instrument.modelRevision} of {config.modelID}; '
                      f'the request pins {config.revision}.',
                      'Pin the revision the instrument was trained on, and prepare that revision on the engine.')
    return None


def _require_prompt(instrument, tokenizer):
    """The base model's own tokenizer must render the verbalizer's prompt to
    exactly the token ids the instrument was trained with."""
    try:
        ids = list(tokenizer.encode(instrument.promptRendered, add_special_tokens=False))
    except Exception as exc:  # noqa: BLE001 - any failure to encode is the answer
        raise _refuse(f'The base model\'s tokenizer could not encode the verbalizer prompt ({type(exc).__name__}).') from None
    if ids != list(instrument.promptTokenIDs):
        first = next((index for index, (a, b) in enumerate(zip(ids, instrument.promptTokenIDs)) if a != b),
                     min(len(ids), len(instrument.promptTokenIDs)))
        raise _refuse('The base model\'s tokenizer does not render the verbalizer prompt to the token ids the '
                      f'instrument declares ({len(ids)} tokens here, {len(instrument.promptTokenIDs)} declared; '
                      f'first difference at position {first}). The verbalizer would read a prompt it was not '
                      'trained on.',
                      'Check that the pinned revision is the one the instrument was trained on, and that the '
                      'description\'s prompt text and token ids are the source\'s.')


#: A commit: the only revision that names one version of a model forever.
_COMMIT = re.compile(r'[0-9a-fA-F]{40}')
#: A vector artifact is one row per layer. A file larger than this is not one.
MAX_VECTOR_BYTES = 1024**3

REVISION_MATCHES = 'matches'
REVISION_UNKNOWN = 'unknown'
REVISION_NOT_COMPARABLE = 'notComparable'


def _read_once(root, relative, reference):
    """An ordinary workspace file's bytes and their SHA-256, from one read.
    Everything this operation says about the file comes from these bytes."""
    try:
        path = archives.ordinary(root, relative, missing=True)
    except archives.Refusal:
        raise _refuse('A direction must be an ordinary vector artifact in the workspace: ' + reference) from None
    if not path.is_file():
        raise _refuse('The vector artifact is missing: ' + relative,
                      'Name vector artifacts by their workspace-relative path without the extension.')
    try:
        # One bounded read: a file that grows after a size check is still
        # not read past the bound.
        with path.open('rb') as stream:
            data = stream.read(MAX_VECTOR_BYTES + 1)
    except OSError:
        raise _refuse('The vector artifact could not be read: ' + relative) from None
    if len(data) > MAX_VECTOR_BYTES:
        raise _refuse(f'{relative} is larger than 1 GiB, so it is not a vector artifact and was not used.',
                      'Name a vector artifact: one row per layer, with its sidecar beside it.')
    return data, hashlib.sha256(data).hexdigest()


def _revision_check(config, reference, extracted):
    """How a direction's recorded extraction revision compares with the
    request's pinned revision, and what to tell the researcher about it.

    Two commits that differ are refused: a direction is a direction of one
    version of the weights. Equal width does not make two revisions
    compatible, so nothing is inferred from it. An absent revision, or a
    name that can move (a branch or a tag), cannot be compared, and is
    reported and recorded as it is, never read as a match.
    """
    if extracted is None or (isinstance(extracted, str) and not extracted.strip()):
        return REVISION_UNKNOWN, (
            f'The direction {reference} does not record which revision of {config.modelID} it was extracted '
            'on. The run proceeds and records that as unknown.')
    if not isinstance(extracted, str):
        raise _refuse(f'The direction {reference} records a revision that is not text.',
                      'Extract the direction again, or choose an artifact with an ordinary sidecar.')
    extracted = extracted.strip()
    if _COMMIT.fullmatch(extracted) and _COMMIT.fullmatch(config.revision):
        if extracted.lower() == config.revision.lower():
            return REVISION_MATCHES, None
        raise _refuse(f'The direction {reference} was extracted at revision {extracted} of {config.modelID}; the '
                      f'request pins {config.revision}. A direction belongs to the weights it was extracted from.',
                      'Describe directions extracted on the pinned revision. If the instrument was trained on '
                      'the revision the direction came from, pin that revision instead.')
    return REVISION_NOT_COMPARABLE, (
        f'The direction {reference} records its extraction revision as {extracted!r}, and the request pins '
        f'{config.revision}. One of these is not a full 40-character commit (it is a branch, a tag, or a '
        'shortened commit), and a name that can move identifies no version, so they are not compared. The run '
        'proceeds and records both as written.')


def _sidecar(config, instrument, reference, data):
    """A direction's sidecar facts from the sidecar's bytes, refusing what
    direct mode cannot read. Returns the facts and an advisory, if any."""
    try:
        document = json.loads(data)
    except (ValueError, RecursionError):
        raise _refuse('The vector sidecar is not JSON: ' + reference + '.json') from None
    if not isinstance(document, dict):
        raise _refuse('The vector sidecar is not a JSON object: ' + reference + '.json')
    model = document.get('modelID')
    if not isinstance(model, str) or not model.strip():
        raise _refuse(f'The direction {reference} does not name the model it was extracted on, so it cannot be '
                      f'shown to be a direction of {config.modelID}.',
                      'Extract the direction again, or choose an artifact whose sidecar names its model.')
    if model != config.modelID:
        raise _refuse(f'The direction {reference} was extracted on {model}, not {config.modelID}; residual bases '
                      'are model-specific.', 'Choose directions extracted on this model.')
    revision_check, advisory = _revision_check(config, reference, document.get('revision'))
    substrate = document.get('substrate')
    if substrate is not None and substrate != NATIVE_SUBSTRATE:
        raise _refuse(f'The direction {reference} was extracted on the {substrate!r} engine. The instrument runs '
                      f'on {NATIVE_SUBSTRATE!r}, and activations do not transfer between engines.',
                      'Extract the direction on the Python engine, then describe that artifact.')
    layers, hidden = document.get('layerCount'), document.get('hiddenSize')
    if type(hidden) is int and hidden != instrument.hiddenSize:
        raise _refuse(f'The direction {reference} has width {hidden}; the instrument reads width '
                      f'{instrument.hiddenSize}.')
    if type(layers) is int and layers <= instrument.readBlock:
        raise _refuse(f'The direction {reference} has {layers} layer rows, so it has none at the instrument\'s read '
                      f'site (block {instrument.readBlock}).')
    norms = document.get('normsPerLayer')
    norm = None
    if isinstance(norms, list) and len(norms) > instrument.readBlock and isinstance(
            norms[instrument.readBlock], (int, float)) and not isinstance(norms[instrument.readBlock], bool):
        norm = float(norms[instrument.readBlock])
        if norm == 0.0:
            raise _zero_norm(reference, instrument)
    revision = document.get('revision')
    return {'reference': reference, 'concept': document.get('concept'), 'substrate': substrate,
            'modelID': model, 'extractionRevision': revision.strip() if isinstance(revision, str) and revision.strip() else None,
            'revisionCheck': revision_check, 'sidecarSHA256': hashlib.sha256(data).hexdigest(),
            'recordedNormAtReadLayer': norm}, advisory


def _zero_norm(reference, instrument):
    return _refuse(f'The direction {reference} is zero at block {instrument.readBlock}, the layer the instrument '
                   'reads. Direct mode describes a vector at that layer only (an imported feature direction, '
                   'for example, is nonzero at its own layer and zero elsewhere).',
                   'Choose a vector that is defined at the instrument\'s read layer. Reading what a direction at '
                   'another layer does to this one is propagated mode, which is not built yet.')


def memory_estimate(config, instrument, geometry, held, layouts=None, *, device=None):
    """:func:`_memory_estimate`, saying so where the base model's weights
    are counted at the least they can be (a checkpoint whose parts name two
    stored precisions: ``jlens_probe_batch.cached_geometry``)."""
    from ..steering import run_precision
    return run_precision.counted_at_least(
        _memory_estimate(config, instrument, geometry, held, layouts, device=device), geometry)


def _memory_estimate(config, instrument, geometry, held, layouts=None, *, device=None):
    """Device memory that is resident whatever is described.

    Only what is known enters the certain part, because the certain part can
    refuse a GPU type. The base model's weights are certain when both the
    stored and the run precision are known. An adapter's tensors are moved
    to the precision of the layers they adapt, so their resident size is
    their element count times the run precision, which is known only where
    the files' headers were read (``layouts``, one list of sites per
    adapter). A file's length on disk is not resident memory: it holds the
    stored precision and a header. It is reported under its own name and
    never added to the certain part.

    The run precision is the request's, or what ``auto`` means on the
    request's device (``steering.run_precision``, the loader's own policy).
    A request with ``auto`` and no device has no certain part: the engine
    chooses the device where the job runs. Its estimate carries ``onCUDA``,
    the same estimate for a CUDA GPU, which is what a job placed on a
    scheduler's GPU runs on (``api.science_placement`` reads it there).
    ``device`` is that assumption, and is no part of a request.
    """
    on_disk = sum(row['bytes'] for row in held['files'])
    largest = max((row['bytes'] for row in held['files']), default=0)
    # Host memory, not device memory, and never part of the certain sum: a
    # job reads each file whole, so it holds every file's tensors while the
    # model loads, and for a moment the bytes of the one it is reading too.
    result = {'adapterFileBytes': on_disk, 'hostBytesHeldWhileTheModelLoads': on_disk,
              'hostBytesAtPeak': on_disk + largest, 'tokenBasis': 'exact',
              'exceedsRepair': 'use a lower precision, or review a fresh plan with a GPU type that holds them.'}
    disk_text = f'{on_disk / 1024**3:.2f} GiB on disk'
    geometry = geometry or {}
    if not geometry.get('checkpointBytes'):
        return {**result, 'status': 'partial', 'missing': ['checkpointBytes'],
                'summary': f'Partial estimate: the instrument\'s adapter files are {disk_text}. The base model\'s '
                           'checkpoint size is not in the local cache here, so memory is not compared with a GPU.'}
    from ..steering import run_precision
    stored = run_precision.stored_bytes(geometry.get('storedDtype'))
    run_name, unknown = run_precision.planned(config.dtype, device or config.device, config.modelID)
    if stored is not None and run_name is None:
        partial = {**result, 'status': 'partial', 'missing': ['runDtype'],
                   'summary': f"Partial estimate: the base model's checkpoint is "
                              f"{geometry['checkpointBytes'] / 1024**3:.1f} GiB on disk and the instrument's "
                              f'adapter files are {disk_text}. ' + run_precision.unresolved_sentence(unknown)}
        if unknown != run_precision.NO_DEVICE:
            return {**partial, 'summary': partial['summary'] + ' Their size in memory is not compared with a GPU.'}
        on_cuda = memory_estimate(config, instrument, geometry, held, layouts, device='cuda')
        return {**partial, 'onCUDA': {**on_cuda, 'runDtype': 'bfloat16', 'runDtypeBasis': 'a CUDA GPU'},
                'summary': partial['summary'] + ' On a CUDA GPU: ' + on_cuda['summary']}
    run = _DTYPE_BYTES.get(run_name)
    if stored is None or run is None:
        return {**result, 'status': 'partial', 'missing': ['storedDtype'],
                'summary': f"Partial estimate: the base model's checkpoint is "
                           f"{geometry['checkpointBytes'] / 1024**3:.1f} GiB on disk and the instrument's adapter "
                           f'files are {disk_text}. The precision the checkpoint is stored in is not in the '
                           'local cache here, so their size in memory is not known and is not compared with a '
                           'GPU.'}
    weights = int(geometry['checkpointBytes'] * run / stored)
    limitation = 'From the cached configuration, file sizes, and tensor shapes, not a measurement.'
    tail = ('Activations for a short prompt and its description are small beside these and are not estimated. '
            f'In host memory, the job holds the adapter files ({disk_text}) while the model loads, and for a '
            f'moment about {(on_disk + largest) / 1024**3:.2f} GiB.')
    if layouts is None:
        return {**result, 'status': 'certainOnly', 'runDtype': run_name, 'weightBytes': weights, 'certainBytes': weights,
                'certainName': 'the weights', 'adapterDeviceBytes': None,
                'summary': f'At least {weights / 1024**3:.1f} GiB of device memory for the weights. The '
                           f'instrument\'s adapter files are {disk_text}; their size in memory depends on the '
                           'precision they are stored in, and is counted where the engine holds them. ' + tail,
                'limitation': limitation}
    elements = sum(_elements(site.shapeA) + _elements(site.shapeB) for sites in layouts for site in sites)
    adapters = elements * run
    return {**result, 'status': 'certainOnly', 'runDtype': run_name, 'weightBytes': weights, 'adapterDeviceBytes': adapters,
            'certainBytes': weights + adapters, 'certainName': 'the weights and the instrument\'s adapters',
            'summary': f'At least {(weights + adapters) / 1024**3:.1f} GiB of device memory: '
                       f'{weights / 1024**3:.1f} GiB of weights and {adapters / 1024**3:.2f} GiB of adapters at the '
                       f'run precision (their files are {disk_text}). ' + tail,
            'limitation': limitation}


def _elements(shape):
    count = 1
    for size in shape:
        count *= int(size)
    return count


#: Where an import publishes an instrument's description
#: (``nla_instrument_import``), as path parts.
_IMPORTED = ('runs', 'nla-instruments')
_IMPORTED_NAME = 'instrument.json'


def _imported_identity(reference, instrument):
    """The instrument's name, and whether the request names the description
    an import published under that name.

    The name comes from the description, so the two must agree: a
    description at ``runs/nla-instruments/<name>/instrument.json`` that makes
    another name was changed after its import, copied from another
    instrument's folder, or written there by hand, and is refused. A
    description anywhere else in the workspace is used as written and
    reported as not imported.

    The place is matched without regard to case: on a disk that ignores
    case, another spelling of the same path is the same file.
    """
    name = instruments.instrument_id(instrument)
    parts = Path(reference).parts
    if (len(parts) != 4 or tuple(part.casefold() for part in parts[:2]) != _IMPORTED
            or parts[3].casefold() != _IMPORTED_NAME):
        return name, False
    if parts[2] != name:
        raise _refuse(
            f'{reference} does not describe instrument {parts[2]}: its contents make the name {name}. That '
            'folder is where imports publish, each under the name its description makes, so a description '
            'there is never edited in place or written by hand.',
            'Import the description you mean to use (science artifact-plan, then science artifact-import), '
            'and name the instrument.json that import publishes. To use a description without importing it, '
            'keep it in another folder of the workspace.')
    return name, True


def preflight(config, root):
    """What the job will do, stated before submission; refuses what cannot
    run as asked. See :func:`_review`."""
    return _review(config, root, read_headers=True)[0]


def _review(config, root, *, read_headers):
    """The review, and what it read: the instrument, the description's hash,
    and each direction's row with its facts (empty where the tensor
    libraries are absent). A job describes exactly those rows, so what it
    reports about an input is about the bytes it used.

    ``read_headers`` is true wherever a plan is made. Each held file's
    header (tensor names and shapes; a safetensors header is data, and
    reading it runs nothing) is then checked against the description, on
    bytes that have only been sized. The job passes false: it reads each
    file once, hashes those bytes, and takes the layout from the same bytes.

    A machine that only authors the request holds none of the instrument's
    tensor files, by design, so their absence is reported here and never
    refused. The engine that will run the job refuses a plan whose files it
    does not hold (:func:`require_files`).
    """
    root = Path(root).resolve()
    instrument, record_sha, description_sha = instruments.read_record(root, config.instrumentRecord)
    instrument_id, imported = _imported_identity(config.instrumentRecord, instrument)
    advisories = []
    revision_note = _require_model(config, instrument)
    if revision_note:
        advisories.append(revision_note)
    from .jlens_probe_batch import cached_geometry
    geometry = cached_geometry(config.modelID, config.revision)
    if geometry:
        if geometry.get('hiddenSize') and geometry['hiddenSize'] != instrument.hiddenSize:
            raise _refuse(f'The instrument declares width {instrument.hiddenSize}, but {config.modelID} has hidden '
                          f"size {geometry['hiddenSize']}.",
                          'Correct the description, or name the model the instrument was trained on.')
        if geometry.get('layers') and geometry['layers'] != instrument.layerCount:
            raise _refuse(f'The instrument declares {instrument.layerCount} blocks, but {config.modelID} has '
                          f"{geometry['layers']}. Its layer sites would name other blocks.",
                          'Correct the description, or name the model the instrument was trained on.')
    # The sidecar's norms are a claim and the tensor is the fact, so the
    # tensor is read wherever it can be (a small workspace file). A client
    # without the tensor libraries reads the sidecar alone and says so.
    try:
        import numpy, safetensors  # noqa: F401, E401
        tensors_read = True
    except ImportError:
        tensors_read = False
    directions, loaded_directions = [], []
    for reference in config.directions:
        if tensors_read:
            row, facts, advisory = _load_direction(config, instrument, reference, root)
            loaded_directions.append((row, facts))
        else:
            data, _sha = _read_once(root, reference + '.json', reference)
            facts, advisory = _sidecar(config, instrument, reference, data)
        directions.append(facts)
        if advisory:
            advisories.append(advisory)
    if not tensors_read:
        advisories.append('The vector files were not opened on this machine: each direction is checked from its '
                          'sidecar here, and from its tensor when the engine plans the job.')
    tokenizer, unavailable = cached_tokenizer(config)
    if tokenizer is not None:
        _require_prompt(instrument, tokenizer)
        prompt_check = 'matches'
    else:
        prompt_check = 'unavailable'
        advisories.append(unavailable + ' The prompt\'s token ids are checked against the base model\'s tokenizer '
                          'when the model loads, before any description is written.')
    held = instruments.holdings(instrument)
    missing = [row for row in held['files'] if not row['held']]
    layouts = None
    if missing or held['library'] is None:
        files_line = (f"Files: this machine has the instrument's description and "
                      f"{len(held['files']) - len(missing)} of its {len(held['files'])} verbalizer file(s). They "
                      'are kept where the instrument runs. Next: review this request on the engine that will run '
                      'it, after the files are placed there; that engine refuses a plan whose files it does not '
                      'hold.')
    else:
        files_line = (f"Files: this engine holds the instrument's description and all {len(held['files'])} "
                      'verbalizer file(s). Next: submit this plan; each file is read once, and hashed before '
                      'anything is made from it.')
    files_absent = bool(missing) or held['library'] is None
    if files_absent:
        # One statement of it: the line is the advisory.
        advisories.append(files_line)
    elif read_headers and tensors_read:
        # Header only: names, pairing, rank, targets, and block numbers.
        layouts = []
        for adapter in instrument.adapters:
            try:
                layouts.append(instruments.adapter_layout(
                    instruments.stored_path(Path(held['library']), adapter.fileSHA256), adapter,
                    instrument.layerCount))
            except instruments.InstrumentRefusal:
                # A file that is not the declared one is the likelier cause,
                # and has another repair: hash it, and say that instead.
                instruments.verified(instrument, adapter.fileSHA256)
                raise
    if instrument.hasReconstructor:
        advisories.append('The description carries a reconstructor. This version does not check or run it, so no '
                          'description carries a consistency score.')
    memory = memory_estimate(config, instrument, geometry, held, layouts)
    matching = sum(facts['revisionCheck'] == REVISION_MATCHES for facts in directions)
    checks = ('Model checks: the instrument '
              + ('was trained on the pinned revision' if instrument.modelRevision
                 else 'does not say which revision it was trained on')
              + f'; {matching} of {len(directions)} direction(s) record the pinned revision'
              + ('; the verbalizer prompt matches the base model\'s tokenizer.' if prompt_check == 'matches'
                 else '; the verbalizer prompt is checked against the tokenizer when the model loads.'))
    summary = [
        f'{len(config.directions)} direction(s), each beside '
        + ('its negation and ' if config.negation else '')
        + f'{config.randomDirections} random direction(s): {len(config.directions) * config.rows_per_direction} '
        f'described directions, {config.descriptions_per_row} descriptions each (1 greedy and '
        f'{config.sampledDescriptions} sampled at temperature {config.temperature:g}), {config.generations} '
        f'generations of up to {config.maxNewTokens} tokens.',
        f'Direct mode: each vector is read at block {instrument.readBlock} (the instrument\'s read site) and added '
        f'at block {instrument.injectionBlock}, at position {instrument.injectionPosition} of the verbalizer\'s '
        f'{len(instrument.promptTokenIDs)}-token prompt. Only the direction enters.',
        'One description is generated at a time. The rate on this engine is unmeasured, so no walltime is '
        'estimated.',
        checks,
        *([] if files_absent else [files_line]),
        memory['summary'],
    ] + advisories
    return {'mode': MODE_DIRECT,
            'directionTensorCheck': 'read' if tensors_read else 'unavailable',
            'instrument': {'record': config.instrumentRecord, 'recordSHA256': record_sha,
                           'descriptionSHA256': description_sha, 'instrumentID': instrument_id,
                           'imported': imported, 'modelID': instrument.modelID,
                           'modelRevision': instrument.modelRevision, 'convention': instrument.convention,
                           'readBlock': instrument.readBlock, 'injectionBlock': instrument.injectionBlock,
                           'injectionPosition': instrument.injectionPosition,
                           'promptTokens': len(instrument.promptTokenIDs), 'adapters': len(instrument.adapters),
                           'reconstructor': 'recordedNotRun' if instrument.hasReconstructor else 'absent'},
            'directions': directions, 'promptTokenCheck': prompt_check,
            'files': held, 'filesHeld': not missing and held['library'] is not None,
            'counts': {'directions': len(config.directions), 'rowsPerDirection': config.rows_per_direction,
                       'descriptionsPerRow': config.descriptions_per_row, 'generations': config.generations},
            'geometry': geometry or {'status': 'unavailable'}, 'memoryEstimate': memory,
            'revisions': {'request': config.revision, 'instrumentTrainedOn': instrument.modelRevision,
                          'instrumentCheck': REVISION_MATCHES if instrument.modelRevision else REVISION_UNKNOWN,
                          'directions': [{'reference': facts['reference'], 'modelID': facts['modelID'],
                                          'extractionRevision': facts['extractionRevision'],
                                          'check': facts['revisionCheck']} for facts in directions]},
            'advisories': advisories, 'qualification': 'notPerformed',
            'limitations': limitations(config.negation, config.randomDirections),
            # What this run's own controls can and cannot show, for a client
            # that shows one sentence of guidance beside the summary.
            'controlsGuidance': limitations(config.negation, config.randomDirections)[1],
            'summary': summary}, (instrument, description_sha, loaded_directions)


def require_direction_hashes(review):
    """Refuse a plan that did not open the vector files. A job compares what
    it reads with the hashes its plan states, so such a plan could only be
    refused later, on the node."""
    if review.get('directionTensorCheck') != 'read':
        raise _refuse('This engine could not open the vector files, so the plan cannot state what a job must '
                      'find in them.',
                      'Install the engine\'s full requirements (numpy and safetensors), then review a fresh plan.')


def require_files(review):
    """The executing engine's gate: every verbalizer file is held here.

    Called where a plan is made for execution, so a request that cannot run
    is refused while the researcher is present, not after the queue.
    """
    instruments.require_held(review['files'])


# --- execution -------------------------------------------------------------------

def _identity(config, description_sha):
    return archives.digest({'operation': OPERATION, 'descriptionSHA256': description_sha, 'modelID': config.modelID,
                            'revision': config.revision, 'seed': config.seed})


def _load_direction(config, instrument, reference, root):
    """The direction's row at the read site, what identifies the files, and
    an advisory, if any.

    Each file is read once. Its SHA-256 is of those bytes, and the sidecar
    facts and the row are parsed from those same bytes, so the hashes a plan
    or a report states are of what was loaded.
    """
    import numpy as np
    from ..steering import vector_store
    sidecar_bytes, _sidecar_sha = _read_once(root, reference + '.json', reference)
    facts, advisory = _sidecar(config, instrument, reference, sidecar_bytes)
    tensor_bytes, tensor_sha = _read_once(root, reference + '.safetensors', reference)
    try:
        vectors, sidecar = vector_store.load_bytes(tensor_bytes, sidecar_bytes, artifact=reference)
    except Exception as exc:  # noqa: BLE001 - any failure to read the artifact is the answer
        raise _refuse(f'The vector artifact {reference} could not be read: {exc}') from None
    try:
        vector_store.require_native_substrate(sidecar, reference)
    except ValueError as exc:
        raise _refuse(str(exc), 'Extract the direction on the Python engine, then describe that artifact.') from None
    if vectors.layer_count <= instrument.readBlock or vectors.hidden_size != instrument.hiddenSize:
        raise _refuse(f'The direction {reference} has {vectors.layer_count} layer rows of width '
                      f'{vectors.hidden_size}; the instrument reads block {instrument.readBlock} at width '
                      f'{instrument.hiddenSize}.')
    try:
        row = np.asarray(vectors.per_layer[instrument.readBlock], dtype=np.float32)
    except (ValueError, TypeError):
        row = None
    # The row that is read, not the first row: a file can hold rows of
    # different shapes, and only this one enters the verbalizer.
    if row is None or row.shape != (instrument.hiddenSize,):
        shape = 'an irregular shape' if row is None else 'shape ' + str(list(row.shape))
        raise _refuse(f'The direction {reference} has {shape} at block {instrument.readBlock}, the layer the '
                      f'instrument reads. A direction there is one row of {instrument.hiddenSize} numbers.',
                      'Extract the direction again, or choose an artifact that was not edited by hand.')
    norm = float(np.linalg.norm(row))
    if not np.isfinite(row).all() or not math.isfinite(norm):
        raise _refuse(f'The direction {reference} holds values that are not finite numbers at block '
                      f'{instrument.readBlock}.')
    if norm == 0.0:
        raise _zero_norm(reference, instrument)
    return row, {**facts, 'tensorSHA256': tensor_sha, 'normAtReadLayer': norm}, advisory


#: The operation review of the plan a queued job was submitted under, for
#: the duration of that job. The worker sets it around the owner's call
#: (:func:`submitted_under`); the common dispatch that reaches the owner is
#: shared by every method and carries no such argument.
_SUBMITTED_UNDER = contextvars.ContextVar('nla_describe_submitted_under', default=None)


@contextmanager
def submitted_under(operation_review):
    """Run a queued job's owner under the review its plan carries. A plan
    that carries none counts as an empty review, which :func:`describe`
    refuses, so a queued job is never described with its inputs uncompared."""
    token = _SUBMITTED_UNDER.set(operation_review if isinstance(operation_review, dict) else {})
    try:
        yield
    finally:
        _SUBMITTED_UNDER.reset(token)


def _require_reviewed(reviewed, review):
    """Refuse a job whose inputs are not the ones its plan reviewed.

    ``reviewed`` is the operation review inside the plan the researcher
    submitted. A queued job reads the workspace again when it starts, so a
    file changed in between would otherwise be described, and reported with
    its new hash, under a plan that named another. Compared: the
    description file and what it makes, and each direction's tensor and
    sidecar. Returns what was compared, for the report.
    """
    if reviewed is None:
        return {'status': 'notCompared',
                'reason': 'This run was not started from a reviewed plan, so there was nothing to compare with.'}
    if not isinstance(reviewed, dict) or not reviewed.get('instrument') or not reviewed.get('directions'):
        error = _refuse('The plan this job was submitted under carries no review of its inputs, so the inputs '
                        'cannot be shown to be the ones that were reviewed. Nothing was described, and no run '
                        'was published.',
                        'Review a fresh plan on this engine, then submit its exact planSHA256.')
        error.code = 'nlaInputsChanged'
        raise error
    changed, compared = [], []
    planned = reviewed.get('instrument') if isinstance(reviewed.get('instrument'), dict) else {}
    for key, what in (('recordSHA256', 'the instrument description file'),
                      ('descriptionSHA256', 'the instrument the description makes')):
        compared.append(what)
        if planned.get(key) != review['instrument'][key]:
            changed.append(what)
    rows = reviewed.get('directions') if isinstance(reviewed.get('directions'), list) else []
    by_reference = {row.get('reference'): row for row in rows if isinstance(row, dict)}
    for facts in review['directions']:
        reference = facts['reference']
        planned_row = by_reference.get(reference)
        for key, what in (('sidecarSHA256', f'{reference}.json'), ('tensorSHA256', f'{reference}.safetensors')):
            if planned_row is None or not isinstance(planned_row.get(key), str):
                # A plan that did not open the file cannot vouch for it.
                changed.append(what + ' (the reviewed plan does not state its hash)')
                continue
            compared.append(what)
            if planned_row[key] != facts.get(key):
                changed.append(what)
    if changed:
        error = _refuse('These inputs are not the ones the reviewed plan named: ' + '; '.join(changed)
                        + '. Nothing was described, and no run was published.',
                        'Review a fresh plan of the files as they are now, then submit its exact planSHA256.')
        error.code = 'nlaInputsChanged'
        raise error
    return {'status': 'matchReviewedPlan', 'compared': compared}


#: A measured study's random-direction rule, by the same name
#: (``condition_execution.RANDOM_VECTOR_ALGORITHM``). A test holds the two
#: strings, and the two constructions, equal.
RANDOM_VECTOR_ALGORITHM = 'gaussian-isotropic-v1'


def _random_direction(seed_text, dimension, norm):
    """An isotropic Gaussian direction rescaled to ``norm``, seeded by string
    so it is the same in every process and on every platform."""
    import random
    from ..steering import vector_math
    generator = random.Random(seed_text)
    direction = [generator.gauss(0.0, 1.0) for _ in range(dimension)]
    scale = norm / vector_math.l2_norm(direction)
    return [value * scale for value in direction]


def _described_rows(config, identity, reference, row):
    """The directions described for one input, in order: the direction, its
    negation, then the seeded random directions."""
    import numpy as np
    rows = [{'role': ROLE_DIRECTION, 'randomIndex': None, 'vector': row}]
    if config.negation:
        rows.append({'role': ROLE_NEGATION, 'randomIndex': None, 'vector': -row})
    norm = float(np.linalg.norm(row))
    for index in range(config.randomDirections):
        seed_text = f'{identity}|{reference}|{ROLE_RANDOM}|{index}'
        rows.append({'role': ROLE_RANDOM, 'randomIndex': index, 'randomSeedText': seed_text,
                     'randomAlgorithm': RANDOM_VECTOR_ALGORITHM,
                     'vector': np.asarray(_random_direction(seed_text, row.shape[0], norm), dtype=np.float32)})
    return rows


def _condition(described):
    return described['role'] if described['randomIndex'] is None else f"{described['role']}-{described['randomIndex']}"


def _stop_ids(instrument, model):
    """Every token that ends a description: the base tokenizer's end token,
    the end tokens the base model's own generation settings list (a chat
    model often has two), and the instrument's declared stops."""
    base = getattr(getattr(model.model, 'generation_config', None), 'eos_token_id', None)
    base = base if isinstance(base, (list, tuple)) else [base]
    stops = []
    for token in [getattr(model.tokenizer, 'eos_token_id', None), *base, *instrument.stopTokenIDs]:
        if isinstance(token, int) and not isinstance(token, bool) and token not in stops:
            stops.append(token)
    return stops


@contextmanager
def _library_default_generation(model):
    """Set the base model's own generation settings aside for the block.

    A checkpoint can ship a repetition penalty, a nucleus cut, or other
    processors in its generation settings, and ``generate`` applies whatever
    it is not told to override. The source instruments decode from a model
    built without those settings, so a description is written under the
    library's defaults and this operation's explicit arguments only.
    """
    from transformers import GenerationConfig
    kept = model.model.generation_config
    model.model.generation_config = GenerationConfig()
    try:
        yield
    finally:
        model.model.generation_config = kept


def _generate(model, instrument, vector, *, temperature, seed, max_new_tokens, stops):
    """One description: the token ids the verbalizer wrote after its prompt."""
    import torch
    from transformers import LogitsProcessorList
    from ..steering.token_addition import NormMatchedTokenAddition
    from . import generate as generation, sampling
    prompt = list(instrument.promptTokenIDs)
    injection = NormMatchedTokenAddition(
        torch.as_tensor(vector), layer=instrument.injectionBlock, position=instrument.injectionPosition,
        prompt_length=len(prompt))
    input_ids = torch.tensor([prompt], device=model.device)
    guard = generation.FiniteLogitsGuard(dtype=str(getattr(model, 'dtype', None)), device=str(model.device),
                                         injection_count=1, adapter_active=True)
    kwargs = dict(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), max_new_tokens=max_new_tokens,
                  use_cache=True, logits_processor=LogitsProcessorList([guard]))
    if temperature > 0:
        kwargs.update(do_sample=True, temperature=temperature, top_p=SAMPLING_TOP_P, top_k=SAMPLING_TOP_K)
    else:
        kwargs.update(do_sample=False)
    if stops:
        kwargs.update(eos_token_id=list(stops), pad_token_id=stops[0])
    with _library_default_generation(model), model.hooked.session([injection]):
        with sampling.seeded_generation(temperature, seed if seed is not None else 0), torch.no_grad():
            output = model.model.generate(**kwargs)
    if injection.fired != 1:
        raise RuntimeError(
            f'the activation was added in {injection.fired} passes of one generation, not exactly one: the hook '
            'did not see the prompt this operation built, so the description is not reported')
    return [int(token) for token in output[0, len(prompt):].tolist()], injection.scope()


def describe(config, *, root, log=print, model=None, reviewed=None):
    """Describe every direction with its controls; publish one run directory.

    ``model`` is a loaded model (tests pass a tiny one); otherwise the pinned
    base model is loaded. ``reviewed`` is the operation review of the plan
    this job was submitted under; a queued job's worker supplies it through
    :func:`submitted_under`. When there is one, the inputs read here must be
    the ones it named (:func:`_require_reviewed`), before any model loads.
    Returns a small record for the job: the run, its report, and the counts.
    The descriptions stay on disk.
    """
    from . import generate as generation, sampling
    from .run_config import write_run_config
    started = time.monotonic()
    root = Path(root).resolve()
    if reviewed is None:
        reviewed = _SUBMITTED_UNDER.get()
    review, (instrument, description_sha, loaded_directions) = _review(config, root, read_headers=False)
    if len(loaded_directions) != len(config.directions):
        raise _refuse('This engine cannot open vector files (numpy and safetensors are not installed).',
                      'Run the job on an engine with its full requirements installed.')
    reviewed_inputs = _require_reviewed(reviewed, review)
    require_files(review)
    identity = _identity(config, description_sha)
    verify_started = time.monotonic()
    files = []
    for adapter in instrument.adapters:
        declared = instrument.file(adapter.fileSHA256)
        log(f'[nla-describe] reading and verifying {declared.path} ({declared.bytes / 1024**3:.2f} GiB) …')
        # One read: the hash is of these bytes, and so are the tensors, so
        # nothing done to the file before or after can come between them.
        files.append((adapter, instruments.read_verified(instrument, adapter.fileSHA256), declared))
    verify_seconds = time.monotonic() - verify_started

    load_started = time.monotonic()
    if model is None:
        from ..steering import model_loader
        log(f'[nla-describe] loading {config.modelID} …')
        model = model_loader.load(config.modelID, config.revision, dtype=config.dtype, device=config.device)
    load_seconds = time.monotonic() - load_started
    blocks = list(model.hooked.layers)
    if len(blocks) != instrument.layerCount or model.hidden_size != instrument.hiddenSize:
        raise _refuse(f'The loaded model has {len(blocks)} blocks of width {model.hidden_size}; the instrument '
                      f'declares {instrument.layerCount} of width {instrument.hiddenSize}.',
                      'Correct the description, or name the model the instrument was trained on.')
    _require_prompt(instrument, model.tokenizer)
    try:
        generation.check_context_budget(model, len(instrument.promptTokenIDs), config.maxNewTokens)
    except generation.ContextBudgetError as exc:
        raise _refuse(f'The verbalizer prompt and maxNewTokens do not fit the model\'s context window: {exc}',
                      'Lower maxNewTokens.') from None
    stops = _stop_ids(instrument, model)
    adapters = []
    for adapter, tensors, _declared in files:
        adapters.append(instruments.load_adapter(tensors, adapter, blocks, layer_count=instrument.layerCount))
    verified_files = [declared for _adapter, _tensors, declared in files]
    del files, tensors          # the host copies; the placed tensors are in ``adapters``

    rows, scope, unparsed, truncated = [], None, 0, 0
    generate_started = time.monotonic()
    with instruments.attached(adapters) as adapted_layers:
        log(f'[nla-describe] {len(instrument.adapters)} adapter(s) on {adapted_layers} linear layers; '
            f'{config.generations} descriptions to write')
        for (vector, facts) in loaded_directions:
            reference = facts['reference']
            for described in _described_rows(config, identity, reference, vector):
                condition = _condition(described)
                for sample in range(config.descriptions_per_row):
                    greedy = sample == 0
                    seed = None if greedy else sampling.derive_seed(identity, condition, reference, sample)
                    tokens, scope = _generate(
                        model, instrument, described['vector'], temperature=0.0 if greedy else config.temperature,
                        seed=seed, max_new_tokens=config.maxNewTokens, stops=stops)
                    cut = len(tokens) >= config.maxNewTokens and (not stops or tokens[-1] not in stops)
                    raw = model.tokenizer.decode(tokens, skip_special_tokens=True)
                    parsed = instrument.explanation(raw)
                    unparsed += parsed is None
                    truncated += bool(cut)
                    rows.append({
                        'direction': reference, 'role': described['role'], 'randomIndex': described['randomIndex'],
                        'randomSeedText': described.get('randomSeedText'),
                        'sample': sample, 'sampling': 'greedy' if greedy else 'sampled',
                        'temperature': 0.0 if greedy else config.temperature, 'seed': seed,
                        'tokenCount': len(tokens), 'truncated': bool(cut), 'raw': raw, 'description': parsed})
            log(f'[nla-describe] described {reference}')
    generate_seconds = time.monotonic() - generate_started

    try:
        set_aside = model.model.generation_config.to_diff_dict()
        set_aside = json.loads(json.dumps(set_aside, default=str))
    except Exception:  # noqa: BLE001 - provenance only
        set_aside = None
    report = {
        'schemaVersion': SCHEMA_VERSION, 'operation': OPERATION, 'runType': RUN_TYPE, 'status': 'completed',
        'mode': MODE_DIRECT, 'config': config.to_dict(),
        'instrument': {**review['instrument'],
                       'trainedOnRevision': 'matches' if instrument.modelRevision else 'unknown',
                       'filesVerified': [{'role': declared.role, 'path': declared.path, 'sha256': declared.sha256,
                                          'bytes': declared.bytes, 'repository': declared.repository,
                                          'revision': declared.revision} for declared in verified_files],
                       'filesVerifiedBy': 'sha256OfTheBytesTheTensorsWereBuiltFrom',
                       'adaptedLinearLayers': adapted_layers,
                       'description': instrument.to_dict()},
        'model': {'modelID': config.modelID, 'revision': config.revision,
                  'dtype': str(getattr(model, 'dtype', None)), 'device': str(model.device),
                  'attentionImplementation': getattr(model, 'attn_implementation', None)},
        'directions': [facts for _vector, facts in loaded_directions],
        'reviewedInputs': reviewed_inputs, 'revisions': review['revisions'],
        'controls': {'negation': config.negation, 'randomDirections': config.randomDirections,
                     'randomAlgorithm': RANDOM_VECTOR_ALGORITHM if config.randomDirections else None,
                     'randomSeedRule': 'identity|direction|random|index, where identity binds the description, '
                                       'the model revision, and the request seed'},
        'sampling': {'greedyDescriptions': 1, 'sampledDescriptions': config.sampledDescriptions,
                     'temperature': config.temperature, 'topP': SAMPLING_TOP_P, 'topK': SAMPLING_TOP_K,
                     'seedRule': 'derivedSHA256 over (identity, condition, direction, sample), where condition '
                                 'is direction, negation, or random-<index>, and sample counts from 1; the greedy '
                                 'description (sample 0) uses no seed',
                     'stopTokenIDs': stops,
                     'stopTokenSources': 'the base tokenizer\'s end token, the base model\'s own end tokens, and '
                                         'the instrument\'s declared stops',
                     'generationSettings': 'libraryDefaults',
                     'baseModelGenerationSettingsNotApplied': set_aside},
        'identitySHA256': identity,
        'interventionScope': scope.to_dict() if scope is not None else None,
        'counts': {'descriptions': len(rows), 'unparsed': int(unparsed), 'truncated': int(truncated)},
        'reconstruction': {'status': 'notComputed',
                           'reason': 'The reconstructor is not built in this version.'},
        'rowsFile': ROWS,
        'timings': {'verifySeconds': round(verify_seconds, 3), 'modelLoadSeconds': round(load_seconds, 3),
                    'generateSeconds': round(generate_seconds, 3),
                    'secondsPerDescription': round(generate_seconds / max(len(rows), 1), 3),
                    'totalSeconds': round(time.monotonic() - started, 3)},
        'evidenceTier': 'exploratory', 'qualification': 'notPerformed',
        'limitations': limitations(config.negation, config.randomDirections),
    }
    runs = archives.ordinary(root, 'runs', missing=True)
    runs.mkdir(exist_ok=True)
    slug = re.sub(r'[^A-Za-z0-9_.-]+', '-', config.modelID).strip('-')
    target = runs / f'{RUN_TYPE}-{slug}-{uuid.uuid4().hex}'
    with tempfile.TemporaryDirectory(dir=runs, prefix='.nla-describe-') as staging:
        output = Path(staging) / target.name
        output.mkdir()
        write_run_config(str(output), RUN_TYPE, model_id=config.modelID, revision=config.revision,
                         temperature=config.temperature, samples_per_item=config.descriptions_per_row,
                         seed_policy='derivedSHA256', dtype=str(getattr(model, 'dtype', None)),
                         notes={'instrumentRecord': config.instrumentRecord, 'descriptionSHA256': description_sha,
                                'mode': MODE_DIRECT, 'evidenceTier': 'exploratory',
                                'qualification': 'notPerformed'})
        (output / ROWS).write_text(''.join(json.dumps(row, sort_keys=True, ensure_ascii=False) + '\n'
                                           for row in rows), encoding='utf-8')
        (output / REPORT).write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False,
                                                allow_nan=False) + '\n', encoding='utf-8')
        (output / 'COMPLETED').write_text(OPERATION + '\n')
        archives.publish_directory(output, target)
    log(f'[nla-describe] {len(rows)} description(s), {unparsed} unparsed, {truncated} truncated → {target}')
    return {'runDirectory': str(target), 'reportPath': str(target / REPORT), 'descriptions': len(rows),
            'unparsed': int(unparsed), 'truncated': int(truncated), 'evidenceTier': 'exploratory'}
