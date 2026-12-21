"""``vector-norms``: a vector's residual norms, measured as a scheduler job.

A strength in residual-norm units needs the vector's record to carry
``residualNormPerLayer``, measured on a pinned neutral corpus. The on-machine
route (``vectors backfill-norms``, ``POST /api/vectors/backfill-norms``) needs
the model in the serving process, which a cluster controller never holds. This
managed operation does the same work as an ordinary scheduler job, through the
same review, submission, export, and import path as every managed operation,
with no interactive GPU session and no token handling.

The measurement is the backfill's own (:mod:`steering.norm_backfill`), and
what it depends on is the table's identity (:mod:`steering.norm_table`): the
model, its pinned revision, the corpus bytes, the reading position, and the
convention. When the engine already holds that table, the job stamps the new
artifact from it and loads no model.

**The table outlives the job.** The job writes the table it used, byte for
byte, into its own run folder (``residual-norm-table.json``), beside the new
artifact. After the job's record says it succeeded, the queued worker keeps
that table in the engine's own store (:func:`keep_table`, called by
``api.scientific_execution.execute_packet``), after checking its identity hash
and that the stamped artifact names it. A staged job runs in an isolated copy
of its inputs whose ``runs/`` the engine never reads again, so a table left
there would be lost; the kept copy is what a later ``jlens derive`` with the
same corpus finds. The store is the one :func:`norm_table.directories` names
first for the serving engine: its lens library when it has one, else its run
root. It is computed before the worker is pointed at the execution copy
(:func:`engine_tables`).

Nothing written into the run folder names a machine's path: the source vector
is named relative to the workspace, the table by store and file name, and the
measuring run by its folder name.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from . import diagnostic_archives as archives

OPERATION = 'vector-norms'
RUN_TYPE = 'vector-norms'
REPORT = 'norms-report.json'
TABLE = 'residual-norm-table.json'
CONFIG = 'config.json'          # run_config.RUN_CONFIG_FILENAME; a test pins them equal
COMPLETED = 'COMPLETED'
#: Every file this job writes into its run folder besides the new vector. An
#: output name (explicit, or inherited from the source vector) whose
#: ``<name>.json`` or ``<name>.safetensors`` is one of these, in any case, is
#: refused before any model loads: one file would replace the other.
RUN_FILES = (CONFIG, REPORT, TABLE, COMPLETED)
SCHEMA_VERSION = 1
DTYPES = ('bfloat16', 'float16', 'float32', 'auto')
_COMMIT = re.compile(r'[0-9a-fA-F]{40}')
_SHA256 = re.compile(r'[0-9a-f]{64}')
_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')
#: ``norm_backfill.MINIMUM_CORPUS_TEXTS``, the extraction gate a denominator
#: must clear. Repeated here so a review imports no model code; a test pins the
#: two equal.
MINIMUM_CORPUS_TEXTS = 4


#: What a plan adds when a stored table already matches: the routes that stamp
#: it with no scheduler job at all.
NO_GPU_JOB_NEEDED = ('Because a stored table already matches, the catalogued action (science-call vector-norms '
                     '--action post-vectors-backfill-norms) or steerlab-server jlens derive --corpus stamps it '
                     'without waiting for a GPU job.')

#: What a report says when a finished measurement came with no table.
TABLE_NOT_WRITTEN = ('The norms were measured and the artifact was published, but the measurement could not be '
                     'written as a residual-norm table, so the artifact carries its own measurement and no table '
                     'is kept for later derives.')
TABLE_REPAIR = ('Nothing to repair for this artifact. To keep a table for later derives, check that the run root '
                'can be written, then measure again with remeasure set to true.')


class VectorNormsRefusal(archives.Refusal):
    code = 'vectorNormsRefused'
    repair_action = ('Correct the vector, the corpus, or the settings named in the reason, review a fresh plan, '
                     'then submit its exact planSHA256.')


def _refuse(reason, repair=None):
    error = VectorNormsRefusal(reason)
    if repair:
        error.repair_action = repair
    return error


@dataclass(frozen=True)
class VectorNormsConfig:
    modelID: str
    revision: str
    vectorArtifact: str
    neutralCorpus: dict
    outputName: str | None = None
    redenominate: bool = False
    remeasure: bool = False
    dtype: str | None = None
    device: str | None = None

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise _refuse('The vector-norms config must be a JSON object.')
        unknown = sorted(set(value) - set(cls.__dataclass_fields__))
        if unknown:
            raise _refuse('Unknown vector-norms config key(s): ' + ', '.join(unknown) + '.',
                          'Use only the documented vector-norms fields.')
        missing = [key for key in ('modelID', 'revision', 'vectorArtifact', 'neutralCorpus') if key not in value]
        if missing:
            raise _refuse('Name the model, its exact revision, the vector artifact, and the neutral corpus '
                          '(missing: ' + ', '.join(missing) + ').')
        value = dict(value)
        for key in ('modelID', 'revision', 'vectorArtifact'):
            if not isinstance(value[key], str) or not value[key].strip():
                raise _refuse(f'{key} must be a nonempty string.')
            value[key] = value[key].strip()
        if not _COMMIT.fullmatch(value['revision']):
            raise _refuse('revision must be the full 40-character commit of the model.',
                          'Inspect the prepared model and copy its commit; never type a guessed pin.')
        # One spelling for review, lookup, the model load, and the table.
        value['revision'] = value['revision'].lower()
        _relative(value['vectorArtifact'], 'vectorArtifact')
        corpus = value['neutralCorpus']
        if (not isinstance(corpus, dict) or set(corpus) != {'path', 'sha256'}
                or not isinstance(corpus['path'], str) or not isinstance(corpus['sha256'], str)
                or not _SHA256.fullmatch(corpus['sha256'])):
            raise _refuse('neutralCorpus must be {"path": <workspace-relative file>, "sha256": <its SHA-256>}.',
                          'Author the request with science draft, which records the corpus and its hash.')
        _relative(corpus['path'], 'neutralCorpus')
        value['neutralCorpus'] = dict(corpus)
        name = value.get('outputName')
        if name is not None and (not isinstance(name, str) or not _NAME.fullmatch(name)):
            raise _refuse('outputName must be a plain name: letters, digits, ".", "_", or "-", with no path.')
        _require_free_name(name if name is not None else Path(value['vectorArtifact']).name,
                           inherited=name is None)
        for key in ('redenominate', 'remeasure'):
            if not isinstance(value.get(key, False), bool):
                raise _refuse(f'{key} must be true or false.')
        if value.get('dtype') is not None and value['dtype'] not in DTYPES:
            raise _refuse('dtype must be one of ' + ', '.join(DTYPES) + ', or omitted for the engine default.')
        if value.get('device') is not None and (not isinstance(value['device'], str) or not value['device'].strip()):
            raise _refuse('device must be a nonempty string such as cuda, mps, or cpu; omit it for the engine '
                          'default.')
        return cls(**value)

    def to_dict(self):
        return asdict(self)


def output_name(config):
    """The name the new vector is written under: ``outputName``, else the
    source vector's own name."""
    return config.outputName or Path(config.vectorArtifact).name


def _require_free_name(name, *, inherited):
    """Refuse a resolved output name that one of the run's own files has."""
    from ..steering import norm_table
    clash = norm_table.output_name_clash(name, RUN_FILES)
    if clash:
        how = ('The source vector\'s name is used when outputName is omitted, and ' if inherited else '')
        raise _refuse(how + clash[0].upper() + clash[1:] + '.',
                      f'Set outputName to {norm_table.safe_output_name(name, RUN_FILES)!r}, or to another name '
                      'that is not one of the run\'s own files, then review a fresh plan.')


def _relative(value, key):
    try:
        archives.parts(value)
    except archives.Refusal as exc:
        raise _refuse(f'{key}: {exc}', 'Name a path inside the workspace, relative to its root.') from None


# --- where tables are read and kept ---------------------------------------------

_ENGINE_TABLES = contextvars.ContextVar('vector_norms_engine_tables', default=None)
#: The operation review inside the plan a queued job was submitted under
#: (``_NOT_SUBMITTED`` when the job was not started from one).
_NOT_SUBMITTED = object()
_SUBMITTED_REVIEW = contextvars.ContextVar('vector_norms_submitted_review', default=_NOT_SUBMITTED)


@contextlib.contextmanager
def engine_tables(labelled):
    """The serving engine's table stores, ``(store, folder)`` pairs as
    :func:`norm_table.labelled_directories` gives them, for a job that runs
    against another root (a staged execution copy). The queued worker
    computes them before it is pointed at that root and sets them here."""
    token = _ENGINE_TABLES.set(list(labelled))
    try:
        yield
    finally:
        _ENGINE_TABLES.reset(token)


@contextlib.contextmanager
def submitted(labelled, review):
    """Run a queued job under the serving engine's table stores
    (:func:`engine_tables`) and the operation review its plan carries, so
    the job's report can say whether the norms were obtained the way the
    reviewed plan expected. The job is never stopped for a difference: it
    completes, and its report marks what changed."""
    token = _SUBMITTED_REVIEW.set(review if isinstance(review, dict) else {})
    try:
        with engine_tables(labelled):
            yield
    finally:
        _SUBMITTED_REVIEW.reset(token)


def table_directories(root):
    """Where this job reads tables, as ``(store, folder)`` pairs: the
    engine's stores, then the execution root's own ``runs/norm-tables``, each
    once."""
    from ..steering import norm_table
    engine = _ENGINE_TABLES.get()
    found = list(engine) if engine is not None else norm_table.labelled_directories()
    found.append(('runRoot', os.path.join(str(root), 'runs', norm_table.DIRECTORY)))
    seen, out = set(), []
    for store, directory in found:
        key = os.path.realpath(directory)
        if key not in seen:
            seen.add(key)
            out.append((store, directory))
    return out



# --- review (no model) ------------------------------------------------------------

def _read_sidecar(root, reference):
    try:
        sidecar_path = archives.ordinary(root, reference + '.json')
        vectors_path = archives.ordinary(root, reference + '.safetensors')
    except archives.Refusal as exc:
        raise _refuse(f'vectorArtifact: {exc}') from None
    if not sidecar_path.is_file() or not vectors_path.is_file():
        raise _refuse(f'No vector artifact at {reference}: {Path(reference).name}.json and '
                      f'{Path(reference).name}.safetensors must both be there.',
                      'Name the artifact as runs/<run>/<name>, without an extension.')
    try:
        data = sidecar_path.read_bytes()
        sidecar = json.loads(data)
    except (OSError, ValueError, UnicodeError) as exc:
        raise _refuse(f'The vector record {reference}.json cannot be read: {exc}') from None
    if not isinstance(sidecar, dict) or 'modelID' not in sidecar or 'layerCount' not in sidecar:
        raise _refuse(f'{reference} is not a steering-vector artifact.')
    return sidecar, hashlib.sha256(data).hexdigest(), archives.file_hash(vectors_path)


def _read_corpus(root, corpus):
    try:
        path = archives.ordinary(root, corpus['path'])
    except archives.Refusal as exc:
        raise _refuse(f'neutralCorpus: {exc}') from None
    if not path.is_file():
        raise _refuse(f'The neutral corpus {corpus["path"]} is not in the workspace.')
    if archives.file_hash(path) != corpus['sha256']:
        raise _refuse(f'The neutral corpus {corpus["path"]} has changed since the request was authored: its '
                      'bytes no longer match the recorded SHA-256.',
                      'Author the request again with science draft, so it records the corpus as it is now.')
    from ..steering import stimulus_set
    loaded = stimulus_set.load_texts(str(path))
    if len(loaded.texts) < MINIMUM_CORPUS_TEXTS:
        raise _refuse(f'The neutral corpus has {len(loaded.texts)} texts; a norm denominator needs at least '
                      f'{MINIMUM_CORPUS_TEXTS}.')
    return path, loaded


def _identity(config, sidecar, corpus_hash):
    from ..steering import norm_table
    from ..steering.residual_norm_convention import PER_TEXT_MEAN
    return norm_table.identity(
        model_id=config.modelID, revision=config.revision, corpus_sha256=corpus_hash,
        reading_position=norm_table.reading_position_label(sidecar.get('readingPosition')),
        substrate='python-hf-transformers', convention=PER_TEXT_MEAN)


def _check(config, root):
    """Everything that can be refused before a model loads. Returns the
    record, its hashes, the corpus, and the table lookup."""
    from ..steering import norm_table
    root = Path(root).resolve()
    _require_free_name(output_name(config), inherited=config.outputName is None)
    sidecar, sidecar_sha, vectors_sha = _read_sidecar(root, config.vectorArtifact)
    if sidecar.get('modelID') != config.modelID:
        raise _refuse(f'The vector was made on {sidecar.get("modelID")!r}, not {config.modelID!r}: residual norms '
                      'are a measurement of the vector\'s own model.',
                      f'Set modelID to {sidecar.get("modelID")!r}, the model the record names.')
    recorded = str(sidecar.get('revision') or '').strip() or None
    if recorded is not None and not norm_table.same_revision(recorded, config.revision):
        raise _refuse(f'The request names revision {config.revision}, but the vector record was made on '
                      f'revision {recorded}. The norms must be measured on the weights the vector was read from.',
                      f'Set revision to {recorded}, the revision the record names, and prepare that revision '
                      'where the job runs.')
    if sidecar.get('residualNormPerLayer') and not config.redenominate:
        raise _refuse('The vector already has residual norms (source: '
                      f'{sidecar.get("residualNormSource") or "unrecorded"}); a measurement never overwrites them.',
                      'Use the vector as it is, or set redenominate to true to write a new artifact denominated '
                      'on the neutral corpus.')
    if config.redenominate and str(sidecar.get('residualNormSource') or '').startswith('neutral-corpus'):
        raise _refuse('The vector is already denominated on a neutral corpus; there is nothing to redenominate.')
    path, corpus = _read_corpus(root, config.neutralCorpus)
    ident = _identity(config, sidecar, corpus.hash)
    lookup = None if config.remeasure else norm_table.lookup(ident, table_directories(root))
    return {'sidecar': sidecar, 'sidecarSHA256': sidecar_sha, 'vectorsSHA256': vectors_sha,
            'corpusPath': path, 'corpus': corpus, 'identity': ident, 'lookup': lookup,
            'selection': _selection(lookup, sidecar)}


def _selection(lookup, sidecar):
    """How the norms will be obtained: ``(state, table, message)``. A hit
    whose table is shorter than the vector is ``tooShort``: it cannot give
    the vector its norms, so the job measures, and the plan says so."""
    if lookup is None:
        return 'remeasure', None, 'A fresh measurement was requested (remeasure), so no stored table is read.'
    if lookup.state != 'hit':
        return lookup.state, None, lookup.message
    candidate = lookup.candidate
    depth = len(candidate.table['residualNormPerLayer'])
    layers = sidecar.get('layerCount')
    if isinstance(layers, int) and depth < layers:
        return 'tooShort', candidate, (f'The stored residual-norm table {Path(candidate.path).name} has {depth} '
                                       f'layers but the vector has {layers}, so it cannot give the vector its norms '
                                       'and the job measures them.')
    return 'hit', candidate, lookup.message


def _describe_table(candidate):
    """A stored table as a plan names it: by file name, never by path."""
    measured_on = candidate.table.get('measuredOn') or {}
    return {'fileName': Path(candidate.path).name, 'fileSHA256': candidate.file_sha256,
            'layerCount': len(candidate.table['residualNormPerLayer']),
            'measuredOn': {key: measured_on.get(key) for key in ('dtype', 'device', 'attnImplementation')}}


def _numerics_note(config, measured_on):
    """One sentence when the request names a precision or device other than
    the one the selected table was measured at, else None."""
    differ = []
    if config.dtype not in (None, 'auto') and measured_on.get('dtype') != config.dtype:
        differ.append(('precision', config.dtype, measured_on.get('dtype')))
    if config.device is not None:
        theirs = measured_on.get('device')
        if str(theirs or '').split(':')[0] != config.device.strip().split(':')[0]:
            differ.append(('device', config.device, theirs))
    if not differ:
        return None
    asked = ' and '.join(f'{what} {mine}' for what, mine, _theirs in differ)
    used = ' and '.join(f'{what} {theirs}' if theirs else f'an unrecorded {what}'
                        for what, _mine, theirs in differ)
    kinds = ' and '.join(what for what, _m, _t in differ)
    return (f'The request names {asked}, but the norms will come from a stored table measured at {used}; set '
            f'remeasure to true to measure them at the requested {kinds}.')


def preflight(config, root):
    """The plan's review: what the job will read and whether it loads a model.
    Reads the record and the corpus; loads no model. On a hit it names the
    table the job will use: its file name, file SHA-256, depth, and the
    numerics it was measured under."""
    from ..steering import norm_table
    facts = _check(config, root)
    state, candidate, message = facts['selection']
    table = {'state': state, 'identitySHA256': norm_table.identity_sha256(facts['identity']),
             'message': message}
    hit = state == 'hit'
    note = None
    if hit:
        table['selectedTable'] = _describe_table(candidate)
        note = _numerics_note(config, table['selectedTable']['measuredOn'])
        if note:
            table['numericsNote'] = note
    if hit:
        selected = table['selectedTable']
        on = selected['measuredOn']
        numerics = ', '.join(f'{what} {on[key]}' if on.get(key) else f'an unrecorded {what}'
                             for key, what in (('dtype', 'precision'), ('device', 'device'),
                                               ('attnImplementation', 'attention implementation')))
        summary = (f'A residual-norm table of this identity is stored on this engine ({selected["fileName"]}, '
                   f'{selected["layerCount"]} layers, measured at {numerics}): the job stamps the new artifact '
                   'from it and loads no model. ' + (note + ' ' if note else '') + NO_GPU_JOB_NEEDED)
    elif state == 'tooShort':
        summary = message + ' The job loads the model once and measures the residual norms on the neutral corpus.'
    else:
        summary = 'The job loads the model once and measures the residual norms on the neutral corpus.'
    return {
        'vector': {'reference': config.vectorArtifact, 'modelID': facts['sidecar'].get('modelID'),
                   'recordRevision': facts['sidecar'].get('revision'),
                   'layerCount': facts['sidecar'].get('layerCount'),
                   'readingPosition': facts['identity']['readingPosition'],
                   'sidecarSHA256': facts['sidecarSHA256'], 'vectorsSHA256': facts['vectorsSHA256']},
        'neutralCorpus': {**config.neutralCorpus, 'texts': len(facts['corpus'].texts)},
        'outputName': output_name(config),
        'tableLookup': table,
        'modelLoad': 'notNeeded' if hit else 'required',
        'summary': summary,
        'modelLoaded': False,
    }


# --- the job ------------------------------------------------------------------------

def load(config, log):
    """The pinned model, never downloaded."""
    from ..steering import model_loader
    if model_loader.needs_hub_download(config.modelID, config.revision):
        raise _refuse('This exact model version is not prepared where the job runs, and this measurement never '
                      'downloads a model.', 'Prepare the model there first, then submit again.')
    log(f'[vector-norms] loading {config.modelID}@{config.revision} …')
    return model_loader.load(config.modelID, config.revision, dtype=config.dtype, device=config.device)


#: What a report says when a run was not started from a reviewed plan.
NOT_COMPARED = 'This run was not started from a reviewed plan, so there was nothing to compare with.'
NO_REVIEW = ('The plan this job was submitted under carries no review of how the norms would be obtained, so '
             'there was nothing to compare with.')
PLANNED_TABLE_MEASURED = ('The reviewed plan expected the norms from a stored table with no model load, but no '
                          'usable table was there when the job ran, so the job loaded the model and measured them; '
                          'the published norms are this job\'s own measurement.')
PLANNED_MEASUREMENT_TABLE = ('The reviewed plan expected a measurement, but a matching stored table was there when '
                             'the job ran, so the job took the norms from it and loaded no model.')
OTHER_TABLE = 'The job took the norms from another stored table than the one the reviewed plan named.'


def _plan_comparison(review, origin, used_table):
    """What the reviewed plan expected against what happened. A job whose
    execution differs is never stopped: it completes, and this block marks
    the difference."""
    if review is _NOT_SUBMITTED:
        return {'compared': False, 'reason': NOT_COMPARED}
    if not isinstance(review, dict) or review.get('modelLoad') not in ('notNeeded', 'required'):
        return {'compared': False, 'reason': NO_REVIEW}
    lookup = review.get('tableLookup') if isinstance(review.get('tableLookup'), dict) else {}
    planned = 'stored-table' if review['modelLoad'] == 'notNeeded' else 'measured'
    planned_table = lookup.get('selectedTable') if isinstance(lookup.get('selectedTable'), dict) else None
    block = {'compared': True, 'plannedOrigin': planned, 'plannedTableLookup': lookup.get('state'),
             'actualOrigin': origin, 'changedSincePlan': False}
    if planned_table:
        block['plannedTable'] = {k: planned_table.get(k) for k in ('fileName', 'fileSHA256')}
    if used_table:
        block['actualTable'] = used_table
    if planned != origin:
        block['changedSincePlan'] = True
        block['message'] = PLANNED_TABLE_MEASURED if planned == 'stored-table' else PLANNED_MEASUREMENT_TABLE
    elif (origin == 'stored-table' and planned_table and used_table
          and planned_table.get('fileSHA256') != used_table.get('fileSHA256')):
        block['changedSincePlan'] = True
        block['message'] = OTHER_TABLE
    return block


def measure(config, *, root, log=print, model=None):
    """Write one run folder: the new artifact, the table its norms came from,
    a report, and config.json. ``model`` is a loaded model (tests pass a
    fake); otherwise the pinned model is loaded, and only when no stored table
    of this identity can give the vector its norms (or ``remeasure`` asks for
    a measurement). Before the run is published, the new vector is opened
    with the normal loader and each run document is read back; a failure
    there fails the job with its reason, and nothing is published."""
    from ..steering import norm_backfill, norm_table
    from .run_config import write_run_config
    started = time.monotonic()
    root = Path(root).resolve()
    facts = _check(config, root)
    state, candidate, message = facts['selection']
    reference = config.vectorArtifact
    vector_dir = str((root / reference).parent)
    name = Path(reference).name
    out_name = output_name(config)
    runs = archives.ordinary(root, 'runs', missing=True)
    runs.mkdir(exist_ok=True)
    target = runs / f'{RUN_TYPE}-{out_name}-{uuid.uuid4().hex[:12]}'
    with tempfile.TemporaryDirectory(dir=runs, prefix='.vector-norms-') as staging:
        output = Path(staging) / target.name
        output.mkdir()
        scratch = Path(staging) / 'tables'
        loaded_model = False
        used_table = None
        if state == 'hit':
            log(f'[vector-norms] {message}; no model is loaded')
            result = norm_backfill.stamp_from_table(
                vector_dir, name, str(facts['corpusPath']), str(output), candidate,
                output_name=out_name, redenominate=config.redenominate, source_reference=reference,
                run_files=RUN_FILES)
            measured_on = candidate.table.get('measuredOn')
            used_table = {'fileName': Path(candidate.path).name, 'fileSHA256': candidate.file_sha256}
        else:
            log(f'[vector-norms] {message}')
            if model is None:
                model = load(config, log)
            loaded_model = True
            result = norm_backfill.backfill_norms(
                model, vector_dir, name, str(facts['corpusPath']), str(output),
                output_name=out_name, redenominate=config.redenominate,
                table_directory=str(scratch),
                table_directories=[d for _s, d in table_directories(root)],
                log=log, source_reference=reference, measurement_revision=config.revision,
                run_files=RUN_FILES)
            # Non-finite or short norms were refused above, with their reason.
            # Finite, complete norms are published even when the table could not
            # be written: the artifact is then measured for itself (no normTable
            # block), and the report says why no table came with it.
            measured_on = norm_table.measured_on(model)
        # The bytes the norms were read from, never the path again: a store's
        # file may be replaced while this job runs, and the vector, the
        # exported table, and every digest must name one table.
        table_bytes = result.table_data
        table = norm_table.parse(table_bytes) if table_bytes is not None else None
        if table_bytes is not None and table is None:
            raise _refuse(f'The residual-norm table this job used ({TABLE}) does not read as a usable table, so '
                          'nothing was published.', _VERIFY_REPAIR)
        if table is not None:
            (output / TABLE).write_bytes(table_bytes)
        write_run_config(str(output), RUN_TYPE, model_id=config.modelID, revision=config.revision,
                         dtype=str(measured_on.get('dtype')) if isinstance(measured_on, dict) else None,
                         notes={'vectorArtifact': reference, 'neutralCorpus': config.neutralCorpus,
                                'normsOrigin': result.norms_origin,
                                'normTable': {'fileName': TABLE,
                                              'identitySHA256': table['identitySHA256']} if table else None})
        comparison = _plan_comparison(_SUBMITTED_REVIEW.get(), result.norms_origin, used_table)
        if comparison.get('changedSincePlan'):
            log('[vector-norms] ' + comparison['message'])
        # Looked at again here, so a change after the stamp is reported too.
        retained_table = norm_table.changed_in_store(candidate) if state == 'hit' else result.retained_table
        if state == 'hit' and retained_table:
            log('[vector-norms] ' + retained_table['message'])
        report = {
            'schemaVersion': SCHEMA_VERSION, 'operation': OPERATION, 'runType': RUN_TYPE, 'status': 'completed',
            'config': config.to_dict(),
            'source': {'reference': reference, 'sidecarSHA256': facts['sidecarSHA256'],
                       'vectorsSHA256': facts['vectorsSHA256']},
            'artifact': {'name': out_name, 'reference': f'runs/{target.name}/{out_name}',
                         'layerCount': result.layer_count,
                         'residualNormPerLayer': result.residual_norm_per_layer,
                         'residualNormSource': result.residual_norm_source,
                         'residualNormConvention': result.residual_norm_convention,
                         'neutralCorpusHash': result.neutral_corpus_hash},
            'normsOrigin': result.norms_origin,
            'modelLoaded': loaded_model,
            'plan': comparison,
            'table': {'fileName': TABLE, 'fileSHA256': hashlib.sha256(table_bytes).hexdigest(),
                      'identity': table['identity'], 'identitySHA256': table['identitySHA256'],
                      'layerCount': len(table['residualNormPerLayer']), 'measuredOn': table.get('measuredOn'),
                      'measuredInRun': norm_table.run_name((table.get('provenance') or {}).get('runDirectory'))}
                     if table else {'kept': False, 'reason': TABLE_NOT_WRITTEN, 'repairAction': TABLE_REPAIR},
            'timings': {'totalSeconds': round(time.monotonic() - started, 3)},
        }
        if retained_table:
            # A stored table that is not the source of these norms: one this
            # measurement disagrees with, kept unchanged, or (changedDuringRun)
            # what the store holds now where this job's table was.
            report['retainedTable'] = retained_table
        (output / REPORT).write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n',
                                     encoding='utf-8')
        _verify_run(output, out_name, table is not None)
        (output / COMPLETED).write_text(OPERATION + '\n')
        archives.publish_directory(output, target)
    log(f'[vector-norms] {result.layer_count}-layer residual norms ({result.norms_origin}) → runs/{target.name}')
    return {'runDirectory': str(target), 'reportPath': str(target / REPORT),
            'artifact': f'runs/{target.name}/{out_name}', 'normsOrigin': result.norms_origin,
            'modelLoaded': loaded_model, 'tableIdentitySHA256': table['identitySHA256'] if table else None,
            'planComparison': comparison,
            **({'retainedTable': retained_table} if retained_table else {})}


_VERIFY_REPAIR = ('Nothing was published. Review a fresh plan and submit it again; if it fails the same way, keep '
                  'the job\'s log and report it.')


def _verify_run(output, out_name, with_table):
    """Before success is published: the new vector opens with the normal
    loader, and each run document reads back as what it is."""
    from ..steering import norm_backfill, norm_table
    try:
        norm_backfill.check_run_folder(str(output), out_name, (CONFIG, REPORT))
    except ValueError as exc:
        raise _refuse(str(exc)[0].upper() + str(exc)[1:] + '.', _VERIFY_REPAIR) from None
    config = json.loads((output / CONFIG).read_text(encoding='utf-8'))
    report = json.loads((output / REPORT).read_text(encoding='utf-8'))
    if config.get('runType') != RUN_TYPE or report.get('operation') != OPERATION:
        raise _refuse(f'The run documents {CONFIG} and {REPORT} do not read back as this job\'s, so nothing was '
                      'published.', _VERIFY_REPAIR)
    if with_table and norm_table.parse((output / TABLE).read_bytes()) is None:
        raise _refuse(f'The run document {TABLE} does not read back as a usable table, so nothing was published.',
                      _VERIFY_REPAIR)


# --- keeping the table ---------------------------------------------------------------

def _artifact_disagreements(config, report, sidecar, table):
    """Which facts of the new artifact disagree with the job's config, its
    report, and its table's identity, by name. The table may be longer than
    the artifact (a full-model table), never shorter."""
    from ..steering import norm_table
    ident = table['identity']
    out = []
    if sidecar.get('modelID') != config.modelID or ident.get('modelID') != config.modelID:
        out.append('modelID')
    recorded = sidecar.get('revision')
    measured = (sidecar.get('normBackfill') or {}).get('measurementRevision') \
        if isinstance(sidecar.get('normBackfill'), dict) else None
    if (recorded and not norm_table.same_revision(recorded, config.revision)) \
            or (measured is not None and not norm_table.same_revision(measured, config.revision)) \
            or not norm_table.same_revision(ident.get('revision'), config.revision):
        out.append('revision')
    layers = sidecar.get('layerCount')
    stamped = sidecar.get('residualNormPerLayer')
    if (type(layers) is not int or layers != (report.get('artifact') or {}).get('layerCount')
            or not isinstance(stamped, list) or len(stamped) != layers
            or len(table['residualNormPerLayer']) < layers):
        out.append('layerCount')
    if sidecar.get('residualNormConvention') != ident.get('residualNormConvention'):
        out.append('residualNormConvention')
    if sidecar.get('residualNormSource') != ident.get('residualNormSource'):
        out.append('residualNormSource')
    return out


def keep_table(run_directory, directory, store=None):
    """Keep the table a finished ``vector-norms`` run used in ``directory``,
    once, after checking that it belongs to this job: its bytes must be the
    ones the report names and read as a usable table (the strict reader
    :func:`norm_table.parse`), its identity must be the one the job's config
    and the new artifact give, the new artifact's model, revision, layer
    count, convention, and norm source must agree with the config and the
    table, and the new artifact must carry its norms (a prefix of them, as
    long as the artifact's own layer count), however they were obtained.
    Never raises: a table that cannot be kept loses no result, and the
    outcome says why, naming files by name only. ``store`` names the store
    ``directory`` is (``library``, ``runRoot``)."""
    from ..steering import norm_table
    try:
        run = Path(run_directory)
        report = json.loads((run / REPORT).read_text(encoding='utf-8'))
        if report['table'].get('kept') is False:
            return {'kept': False, 'reason': report['table'].get('reason') or TABLE_NOT_WRITTEN}
        data = (run / TABLE).read_bytes()
        if hashlib.sha256(data).hexdigest() != report['table']['fileSHA256']:
            return {'kept': False, 'reason': 'The table in the run folder is not the one its report names.'}
        raw = json.loads(data)
        if raw.get('identitySHA256') != report['table']['identitySHA256'] or \
                norm_table.identity_sha256(raw.get('identity') or {}) != raw.get('identitySHA256'):
            return {'kept': False, 'reason': 'The table\'s identity hash does not match its identity.'}
        table = norm_table.parse(data)
        if table is None:
            return {'kept': False, 'reason': 'The table in the run folder is not a usable residual-norm table '
                                             '(its schema, depth, norms, or metadata do not read).'}
        config = VectorNormsConfig.from_dict(report['config'])
        artifact = report['artifact']['name']
        sidecar = json.loads((run / (artifact + '.json')).read_text(encoding='utf-8'))
        expected = _identity(config, sidecar, config.neutralCorpus['sha256'])
        if table['identity'] != expected or report['table'].get('identity') != expected:
            different = sorted(k for k in set(expected) | set(table['identity'])
                               if expected.get(k) != table['identity'].get(k)) or ['identity']
            return {'kept': False, 'reason': 'The table describes another measurement than this job made '
                                             '(' + ', '.join(different) + ' differ from the job\'s config and '
                                             'its new artifact).'}
        different = _artifact_disagreements(config, report, sidecar, table)
        if different:
            return {'kept': False, 'reason': 'The new artifact does not agree with the job\'s config and its table ('
                                             + ', '.join(different) + ' differ).'}
        norms = table['residualNormPerLayer']
        stamped = sidecar.get('residualNormPerLayer') or []
        if not stamped or stamped != norms[:len(stamped)]:
            return {'kept': False, 'reason': 'The new artifact does not carry the table\'s norms.'}
        if sidecar.get('neutralCorpusHash') != expected['neutralCorpusSHA256']:
            return {'kept': False, 'reason': 'The new artifact names another neutral corpus than the table.'}
        block = sidecar.get(norm_table.STAMP_KEY)
        if block is not None and (not isinstance(block, dict)
                                  or block.get('identitySHA256') != table['identitySHA256']
                                  or block.get('identity') != expected
                                  or block.get('tableFileSHA256') != hashlib.sha256(data).hexdigest()):
            return {'kept': False, 'reason': 'The new artifact names another table than the one in its run folder.'}
        state, candidate = norm_table.keep(data, str(directory))
        if candidate is not None and store is not None:
            candidate.store = store
    except Exception as exc:  # noqa: BLE001 - keeping a table never fails the job
        return {'kept': False, 'reason': 'The run folder could not be read as a vector-norms run: '
                                         + norm_table.plain_error(exc) + '.'}
    if candidate is None:
        name = norm_table.file_name(table)
        reasons = {
            'unwritable': 'The table could not be written to the engine\'s store.',
            'damaged': _sentence(norm_table.damaged_message(name)),
            'inProgress': _sentence(norm_table.in_progress_message(name)),
            'newerSchema': _sentence(norm_table.newer_schema_message(name)),
        }
        return {'kept': False, 'state': state,
                'reason': reasons.get(state, 'The run folder\'s table is not a table of a pinned revision.')}
    return {'kept': state in ('kept', 'alreadyKept'), 'state': state,
            **norm_table.reference(candidate), 'identitySHA256': table['identitySHA256']}


def _sentence(text):
    return text[0].upper() + text[1:] + '.'
