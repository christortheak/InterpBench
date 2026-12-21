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


def _relative(value, key):
    try:
        archives.parts(value)
    except archives.Refusal as exc:
        raise _refuse(f'{key}: {exc}', 'Name a path inside the workspace, relative to its root.') from None


# --- where tables are read and kept ---------------------------------------------

_ENGINE_TABLES = contextvars.ContextVar('vector_norms_engine_tables', default=None)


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
    sidecar, sidecar_sha, vectors_sha = _read_sidecar(root, config.vectorArtifact)
    if sidecar.get('modelID') != config.modelID:
        raise _refuse(f'The vector was made on {sidecar.get("modelID")!r}, not {config.modelID!r}: residual norms '
                      'are a measurement of the vector\'s own model.',
                      f'Set modelID to {sidecar.get("modelID")!r}, the model the record names.')
    recorded = str(sidecar.get('revision') or '').strip() or None
    if recorded is not None and recorded.lower() != config.revision.lower():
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
            'corpusPath': path, 'corpus': corpus, 'identity': ident, 'lookup': lookup}


def preflight(config, root):
    """The plan's review: what the job will read and whether it loads a model.
    Reads the record and the corpus; loads no model."""
    from ..steering import norm_table
    facts = _check(config, root)
    lookup = facts['lookup']
    if lookup is None:
        table = {'state': 'remeasure', 'identitySHA256': norm_table.identity_sha256(facts['identity'])}
    else:
        table = {'state': lookup.state, 'identitySHA256': lookup.identity_sha256}
    hit = lookup is not None and lookup.state == 'hit'
    return {
        'vector': {'reference': config.vectorArtifact, 'modelID': facts['sidecar'].get('modelID'),
                   'recordRevision': facts['sidecar'].get('revision'),
                   'layerCount': facts['sidecar'].get('layerCount'),
                   'readingPosition': facts['identity']['readingPosition'],
                   'sidecarSHA256': facts['sidecarSHA256'], 'vectorsSHA256': facts['vectorsSHA256']},
        'neutralCorpus': {**config.neutralCorpus, 'texts': len(facts['corpus'].texts)},
        'tableLookup': table,
        'modelLoad': 'notNeeded' if hit else 'required',
        'summary': ('A residual-norm table of this identity is stored on this engine: the job stamps the new '
                    'artifact from it and loads no model. ' + NO_GPU_JOB_NEEDED if hit else
                    'The job loads the model once and measures the residual norms on the neutral corpus.'),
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


def measure(config, *, root, log=print, model=None):
    """Write one run folder: the new artifact, the table its norms came from,
    a report, and config.json. ``model`` is a loaded model (tests pass a
    fake); otherwise the pinned model is loaded, and only when no stored table
    of this identity exists (or ``remeasure`` asks for a measurement)."""
    from ..steering import norm_backfill, norm_table
    from .run_config import write_run_config
    started = time.monotonic()
    root = Path(root).resolve()
    facts = _check(config, root)
    lookup = facts['lookup']
    reference = config.vectorArtifact
    vector_dir = str((root / reference).parent)
    name = Path(reference).name
    output_name = config.outputName or name
    runs = archives.ordinary(root, 'runs', missing=True)
    runs.mkdir(exist_ok=True)
    target = runs / f'{RUN_TYPE}-{output_name}-{uuid.uuid4().hex[:12]}'
    with tempfile.TemporaryDirectory(dir=runs, prefix='.vector-norms-') as staging:
        output = Path(staging) / target.name
        output.mkdir()
        scratch = Path(staging) / 'tables'
        loaded_model = False
        if lookup is not None and lookup.state == 'hit':
            log(f'[vector-norms] {lookup.message}; no model is loaded')
            result = norm_backfill.stamp_from_table(
                vector_dir, name, str(facts['corpusPath']), str(output), lookup.candidate,
                output_name=output_name, redenominate=config.redenominate, source_reference=reference)
            table_bytes = Path(lookup.candidate.path).read_bytes()
            measured_on = lookup.candidate.table.get('measuredOn')
        else:
            if lookup is not None:
                log(f'[vector-norms] {lookup.message}')
            if model is None:
                model = load(config, log)
            loaded_model = True
            result = norm_backfill.backfill_norms(
                model, vector_dir, name, str(facts['corpusPath']), str(output),
                output_name=output_name, redenominate=config.redenominate,
                table_directory=str(scratch),
                table_directories=[d for _s, d in table_directories(root)],
                log=log, source_reference=reference)
            # Non-finite or short norms were refused above, with their reason.
            # Finite, complete norms are published even when the table could not
            # be written: the artifact is then measured for itself (no normTable
            # block), and the report says why no table came with it.
            table_bytes = Path(result.table_path).read_bytes() if result.table_path else None
            measured_on = norm_table.measured_on(model)
        table = json.loads(table_bytes) if table_bytes is not None else None
        if table is not None:
            (output / TABLE).write_bytes(table_bytes)
        write_run_config(str(output), RUN_TYPE, model_id=config.modelID, revision=config.revision,
                         dtype=str(measured_on.get('dtype')) if isinstance(measured_on, dict) else None,
                         notes={'vectorArtifact': reference, 'neutralCorpus': config.neutralCorpus,
                                'normsOrigin': result.norms_origin,
                                'normTable': {'fileName': TABLE,
                                              'identitySHA256': table['identitySHA256']} if table else None})
        report = {
            'schemaVersion': SCHEMA_VERSION, 'operation': OPERATION, 'runType': RUN_TYPE, 'status': 'completed',
            'config': config.to_dict(),
            'source': {'reference': reference, 'sidecarSHA256': facts['sidecarSHA256'],
                       'vectorsSHA256': facts['vectorsSHA256']},
            'artifact': {'name': output_name, 'reference': f'runs/{target.name}/{output_name}',
                         'layerCount': result.layer_count,
                         'residualNormPerLayer': result.residual_norm_per_layer,
                         'residualNormSource': result.residual_norm_source,
                         'residualNormConvention': result.residual_norm_convention,
                         'neutralCorpusHash': result.neutral_corpus_hash},
            'normsOrigin': result.norms_origin,
            'modelLoaded': loaded_model,
            'table': {'fileName': TABLE, 'fileSHA256': hashlib.sha256(table_bytes).hexdigest(),
                      'identity': table['identity'], 'identitySHA256': table['identitySHA256'],
                      'layerCount': table.get('layerCount'), 'measuredOn': table.get('measuredOn'),
                      'measuredInRun': norm_table.run_name((table.get('provenance') or {}).get('runDirectory'))}
                     if table else {'kept': False, 'reason': TABLE_NOT_WRITTEN, 'repairAction': TABLE_REPAIR},
            'timings': {'totalSeconds': round(time.monotonic() - started, 3)},
        }
        (output / REPORT).write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n',
                                     encoding='utf-8')
        (output / 'COMPLETED').write_text(OPERATION + '\n')
        archives.publish_directory(output, target)
    log(f'[vector-norms] {result.layer_count}-layer residual norms ({result.norms_origin}) → runs/{target.name}')
    return {'runDirectory': str(target), 'reportPath': str(target / REPORT),
            'artifact': f'runs/{target.name}/{output_name}', 'normsOrigin': result.norms_origin,
            'modelLoaded': loaded_model, 'tableIdentitySHA256': table['identitySHA256'] if table else None}


# --- keeping the table ---------------------------------------------------------------

def keep_table(run_directory, directory, store=None):
    """Keep the table a finished ``vector-norms`` run used in ``directory``,
    once, after checking that it belongs to this job: its bytes must be the
    ones the report names, its identity hash must recompute, its identity must
    be the one the job's config and the new artifact give, and the new
    artifact must carry its norms (a prefix of them), however they were
    obtained. Never raises: a table that cannot be kept loses no result, and
    the outcome says why, naming files by name only. ``store`` names the store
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
        table = json.loads(data)
        if table.get('identitySHA256') != report['table']['identitySHA256'] or \
                norm_table.identity_sha256(table.get('identity') or {}) != table.get('identitySHA256'):
            return {'kept': False, 'reason': 'The table\'s identity hash does not match its identity.'}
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
        norms = table.get('residualNormPerLayer') or []
        stamped = sidecar.get('residualNormPerLayer') or []
        if not stamped or stamped != norms[:len(stamped)]:
            return {'kept': False, 'reason': 'The new artifact does not carry the table\'s norms.'}
        if sidecar.get('neutralCorpusHash') != expected['neutralCorpusSHA256']:
            return {'kept': False, 'reason': 'The new artifact names another neutral corpus than the table.'}
        block = sidecar.get(norm_table.STAMP_KEY)
        if block is not None and (block.get('identitySHA256') != table['identitySHA256']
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
        reasons = {
            'unwritable': 'The table could not be written to the engine\'s store.',
            'damaged': 'The' + norm_table.damaged_message(norm_table.file_name(table))[3:] + '.',
        }
        return {'kept': False, 'state': state,
                'reason': reasons.get(state, 'The run folder\'s table is not a table of a pinned revision.')}
    return {'kept': state in ('kept', 'alreadyKept'), 'state': state,
            **norm_table.reference(candidate), 'identitySHA256': table['identitySHA256']}
