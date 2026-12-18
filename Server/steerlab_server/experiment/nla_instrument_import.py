"""Import a natural language autoencoder's description into a workspace.

Record only. ``science artifact-plan`` and ``science artifact-import`` reach
this module through ``artifact_imports`` when a description's ``kind`` is
``nla``. The import reads the description and the small adapter
configuration files it names, and publishes::

    runs/nla-instruments/<instrumentID>/
        instrument.json        the effective description (what a run reads)
        import-receipt.json    the reviewed plan, and where the sources went
        source/                the reviewed description and configuration files,
                               each named for its role (the receipt maps them)

**No tensor file is read, hashed, or moved.** A file an adapter names as its
configuration is refused by its size before a byte of it is read, so naming a
tensor file there reads nothing. The files live where the
instrument runs (``nla_instrument.library``); the authoring machine does not
need them. So an import cannot check tensor names or shapes: the engine that
runs the instrument does that, on bytes it has hashed.

**One instrument, one name.** The name comes from the effective description
(``nla_instrument.instrument_id``), so the same description gives the same
instrument on any machine and a repeated import finds it.

An adapter may be described by its numbers, or by naming the adapter
library's own ``adapter_config.json`` beside the description (``configFile``).
That file is read as data and reduced to the same numbers through the
whitelist in ``nla_instrument.adapter_from_peft_config``; the effective
description holds only the numbers.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile

from . import artifact_sources, diagnostic_archives as archives, nla_instrument
from .artifact_sources import ImportRefusal

#: Where a workspace keeps its imported instruments: a library folder under
#: ``runs/``, as lenses have.
FOLDER = 'runs/nla-instruments'
#: The effective description. An ``nla-describe`` request names this file as
#: its ``instrumentRecord``.
DESCRIPTION_NAME = 'instrument.json'
RECEIPT_NAME = 'import-receipt.json'
MAX_CONFIG_BYTES = 1024 * 1024

GUIDE = 'docs/NLA-INSTRUMENTS.md'


def _refusal(message, repair=None):
    refusal = ImportRefusal(message)
    if repair:
        refusal.repair_action = repair
    return refusal


def _as_import_refusal(exc):
    return _refusal(str(exc), exc.repair_action)


def _json_file(path, what):
    with path.open('rb') as stream:
        raw = stream.read(MAX_CONFIG_BYTES + 1)
    if len(raw) > MAX_CONFIG_BYTES:
        raise _refusal(f'{what} is larger than 1 MiB. Name the adapter\'s small configuration file, not a tensor file.')
    try:
        return json.loads(raw)
    except (ValueError, UnicodeError, RecursionError):
        raise _refusal(f'{what} is not valid UTF-8 JSON.') from None


def _config_references(spec):
    """``[(index, entry)]`` for the adapters that name a configuration file.
    A description whose shape is wrong anywhere on the way is left for the
    instrument's own parser to refuse by key."""
    try:
        adapters = spec['nla']['verbalizer']['adapters']
    except (KeyError, TypeError):
        return []
    if not isinstance(adapters, list):
        return []
    return [(index, entry) for index, entry in enumerate(adapters)
            if isinstance(entry, dict) and 'configFile' in entry]


def effective(spec, config_for):
    """The instrument a reviewed description describes. ``config_for(index,
    name)`` gives the path of the configuration file adapter ``index`` names.
    The description is not changed; a converted copy is parsed."""
    if not isinstance(spec, dict):
        raise _refusal('The instrument description must be a JSON object.')
    converted = json.loads(json.dumps(spec))
    for index, entry in _config_references(converted):
        what = f'nla.verbalizer.adapters[{index}]'
        if set(entry) != {'fileSHA256', 'configFile'}:
            raise _refusal(f'{what} names a configFile, so it carries exactly fileSHA256 and configFile. The '
                           'adapter\'s numbers come from that file; give the numbers or the file, not both.')
        if not isinstance(converted.get('modelID'), str):
            raise _refusal('Supply modelID: an adapter\'s configuration file is checked against it.')
        document = _json_file(config_for(index, entry['configFile']), f'{what}.configFile')
        try:
            converted['nla']['verbalizer']['adapters'][index] = nla_instrument.adapter_from_peft_config(
                document, model_id=converted['modelID'].strip(), file_sha256=entry['fileSHA256'], index=index)
        except nla_instrument.InstrumentRefusal as exc:
            raise _refusal(f'{what}.configFile ({entry["configFile"]}): {exc}', exc.repair_action) from None
    try:
        return nla_instrument.parse(converted)
    except nla_instrument.InstrumentRefusal as exc:
        raise _as_import_refusal(exc) from None


def _source_files(path, spec):
    """Role to path for everything the import reads: the description, and
    each configuration file an adapter names (``adapterConfig<index>``)."""
    files = {'description': path}
    for index, entry in _config_references(spec):
        field = f'nla.verbalizer.adapters[{index}].configFile'
        try:
            source = artifact_sources.relative_source(path, entry.get('configFile'), field)
        except FileNotFoundError:
            raise _refusal(f'{field} names {entry.get("configFile")}, and no such file is beside the description.',
                           'Put the adapter\'s configuration file at that path relative to the description, or '
                           'write the adapter\'s numbers in the description instead.') from None
        if source in files.values():
            raise _refusal(f'{field} names a file the description already uses. Each adapter has its own '
                           'configuration file.')
        # Before any hash: a description must not be able to make the
        # import read a tensor file by naming it here.
        status = source.lstat()
        if not stat.S_ISREG(status.st_mode):
            raise _refusal(f'{field} ({entry.get("configFile")}) is not a file.',
                           'Name the adapter\'s configuration file, usually adapter_config.json.')
        if status.st_size > MAX_CONFIG_BYTES:
            raise _refusal(f'{field} ({entry.get("configFile")}) is larger than 1 MiB, so it was not read.',
                           'Name the adapter\'s small configuration file (usually adapter_config.json), not a '
                           'tensor file.')
        files[f'adapterConfig{index}'] = source
    return files


def stored_bytes(instrument):
    """The bytes of the published ``instrument.json``, or a refusal when the
    effective description cannot be written as a file a run will read. A
    plan makes these bytes, so a description that reviews cleanly can always
    be imported."""
    too_deep = _refusal('The description nests its free-form notes too deeply to be written as a record.',
                        'Flatten the notes under source, nla.reconstructor, nla.trainingCorpus, or '
                        'nla.reportedScores.')
    try:
        text = json.dumps(instrument.to_dict(), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        data = (text + '\n').encode('utf-8')
    except UnicodeEncodeError:
        raise _refusal('The description holds text that is not valid Unicode (an unpaired surrogate), so it '
                       'cannot be written as a UTF-8 record.',
                       'Remove or replace that character in the description.') from None
    except RecursionError:
        raise too_deep from None
    if len(data) > nla_instrument.MAX_RECORD_BYTES:
        raise _refusal('The effective description would be a record larger than 4 MiB, which no run reads.',
                       'Shorten the free-form notes under source, nla.reconstructor, nla.trainingCorpus, or '
                       'nla.reportedScores; long tables belong in the source repository.')
    try:
        again = nla_instrument.parse(json.loads(data))
    except RecursionError:
        raise too_deep from None
    if again.to_dict() != instrument.to_dict():
        raise _refusal('The effective description does not read back as itself. Nothing was imported.',
                       'Report this description; it is a defect in the reader.')
    return data


def _details(instrument, spec):
    converted = {index for index, _ in _config_references(spec)}
    name = nla_instrument.instrument_id(instrument)
    adapters = [{'fileSHA256': adapter.fileSHA256, 'rank': adapter.rank, 'alpha': adapter.alpha,
                 'rankStabilized': adapter.rankStabilized, 'scale': adapter.scale,
                 'targetModules': list(adapter.targetModules),
                 'layers': None if adapter.layers is None else list(adapter.layers),
                 'numbersFrom': 'configFile' if index in converted else 'description'}
                for index, adapter in enumerate(instrument.adapters)]
    return {
        'instrumentID': name,
        'instrumentRecord': f'{FOLDER}/{name}/{DESCRIPTION_NAME}',
        'effectiveDescriptionSHA256': archives.digest(instrument.to_dict()),
        'effectiveDescription': instrument.to_dict(),
        'hiddenSize': instrument.hiddenSize, 'layerCount': instrument.layerCount,
        'convention': instrument.convention,
        'readSite': {'block': instrument.readBlock, 'site': nla_instrument.SITE_RESID_POST},
        'injectionSite': {'block': instrument.injectionBlock, 'site': nla_instrument.SITE_RESID_POST},
        'promptTokens': len(instrument.promptTokenIDs), 'injectionPosition': instrument.injectionPosition,
        'adapters': adapters,
        'reconstructor': 'recorded, not checked or run' if instrument.hasReconstructor else 'none described',
        'tensorFiles': [{**entry.to_dict(),
                         'libraryPath': f'{nla_instrument.LIBRARY_FOLDER}/{entry.sha256}/{nla_instrument.STORED_NAME}'}
                        for entry in instrument.files],
        'tensorFilesRead': False,
    }


def _warnings(instrument):
    warnings = ['Import does not establish that this instrument\'s descriptions are accurate, and it does not '
                'qualify the instrument.',
                'No tensor file is read or moved by this import, and this machine does not need to hold any. '
                'Tensor names and shapes are checked on the engine that runs the instrument.',
                'Place each tensor file on that engine before a run. In this version that is done by hand: '
                f'<lens library>/{nla_instrument.LIBRARY_FOLDER}/<sha256>/{nla_instrument.STORED_NAME} '
                f'({GUIDE}).']
    if instrument.modelRevision is None:
        warnings.append('The description does not say which revision of the model the instrument was trained '
                        'on; it will remain unknown.')
    if instrument.hasReconstructor:
        warnings.append('The description carries a reconstructor. This version records it and does not check '
                        'or run it.')
    return warnings


def inspect(path, root):
    """Read-only plan for an ``nla`` description. The plan's hash covers the
    description, each configuration file, and every declared tensor file's
    repository, revision, path, size, and SHA-256 (they are in the effective
    description)."""
    root = Path(root)
    path, spec = artifact_sources.read_description(path)
    files = _source_files(path, spec)
    before = {name: artifact_sources.digest(source) for name, source in files.items()}
    instrument = effective(spec, lambda index, _name: files[f'adapterConfig{index}'])
    stored_bytes(instrument)
    entries = {name: {'path': str(source), 'sha256': artifact_sources.digest(source), 'bytes': source.stat().st_size}
               for name, source in files.items()}
    if {name: entry['sha256'] for name, entry in entries.items()} != before:
        raise ImportRefusal('An input changed during inspection; review again.')
    if json.loads(path.read_bytes()) != spec:
        raise ImportRefusal('The description changed during inspection; review it again.')
    plan = {'schemaVersion': 1, 'kind': nla_instrument.KIND, 'workspaceRoot': str(root),
            'modelID': instrument.modelID, 'modelRevision': instrument.modelRevision,
            'description': spec, 'files': entries, 'details': _details(instrument, spec),
            'warnings': _warnings(instrument), 'changed': False}
    plan['planSHA256'] = archives.digest(plan)
    return plan


def _library(root):
    """The workspace's instrument folder, which may not exist yet. A link, or
    a file where a folder belongs, on the way to it is refused."""
    try:
        return archives.ordinary(root, FOLDER, missing=True)
    except archives.Refusal:
        raise _refusal(f'{FOLDER} is reached through a symbolic link, or a file is where a folder belongs. '
                       'Instruments are kept in an ordinary folder inside the workspace, so nothing was imported.',
                       f'Make runs and {FOLDER} ordinary folders in this workspace, then import again.') from None


def _move_aside(folder):
    return f'Move {folder} aside, then import again.'


def held(plan, root):
    """True when this workspace already holds the reviewed instrument, False
    when nothing is at its name, and a refusal for anything else there. The
    name follows the description, so a folder at that name which does not
    hold that description is in the way of every import of it."""
    name = plan['details']['instrumentID']
    folder = f'{FOLDER}/{name}'
    target = _library(root) / name
    if not os.path.lexists(target):
        return False
    if target.is_symlink():
        raise _refusal(f'{folder} is a symbolic link, and an instrument is read only from an ordinary folder '
                       'inside the workspace, so nothing was imported.',
                       'Move that link aside, or put the instrument folder itself there in place of the link; '
                       'then import again.')
    if not target.is_dir():
        raise _refusal(f'{folder} already exists and is not a folder, so nothing was imported.',
                       'Move it aside, then import again.')
    try:
        empty = not any(target.iterdir())
    except OSError:
        empty = False
    if empty:
        # Where a file system has no create-only rename, an import claims
        # its name with an empty folder for a moment before it publishes.
        raise _refusal(f'An empty folder named {folder} already exists. It may be another import of this '
                       'description that is publishing now, or one that was interrupted. Nothing was imported.',
                       'Import again in a moment. If the folder is still empty and no import is running, '
                       'remove that empty folder and import again.')
    wrong = _refusal(f'A folder named {folder} already exists and does not hold the instrument this '
                     f'description makes (an ordinary {DESCRIPTION_NAME} with this effective description), so '
                     'nothing was imported.', _move_aside(folder))
    try:
        stored = archives.ordinary(root, f'{folder}/{DESCRIPTION_NAME}', missing=True)
        if not stored.is_file() or stored.stat().st_size > nla_instrument.MAX_RECORD_BYTES:
            raise wrong
        instrument = nla_instrument.parse(json.loads(stored.read_bytes()))
    except ImportRefusal:
        raise
    except (ValueError, OSError, RecursionError):
        raise wrong from None
    if archives.digest(instrument.to_dict()) != plan['details']['effectiveDescriptionSHA256']:
        raise wrong
    return True


def _message(name, record, *, existing):
    if existing:
        return f'This workspace already holds this instrument as {name}, so nothing was imported.'
    return (f'Imported instrument {name}. Name {record} as instrumentRecord in an nla-describe request. '
            'Its tensor files are not in this workspace: place them on the engine that runs it.')


def _result(plan, root, *, existing):
    details = plan['details']
    name = details['instrumentID']
    return {'kind': nla_instrument.KIND, 'instrumentID': name, 'instrumentRecord': details['instrumentRecord'],
            'modelID': plan['modelID'], 'tensorFiles': details['tensorFiles'],
            'changed': not existing, 'existing': existing,
            'outputDirectory': str(Path(root) / FOLDER / name), 'warnings': plan['warnings'],
            'message': _message(name, details['instrumentRecord'], existing=existing)}


def publish(plan):
    """Publish a reviewed plan, create-only. The sources are copied first and
    the instrument is derived again from those copies, so what is published
    is what was reviewed."""
    root = Path(plan['workspaceRoot'])
    if held(plan, root):
        return _result(plan, root, existing=True)
    details = plan['details']
    parent = _library(root)
    target = parent / details['instrumentID']
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.nla-import-', dir=parent) as temporary:
        staged = Path(temporary) / 'result'
        sources = staged / 'source'
        sources.mkdir(parents=True)
        captured = {}
        for name, item in plan['files'].items():
            copied = sources / (name + '.json')
            shutil.copyfile(artifact_sources.ordinary(item['path']), copied)
            if artifact_sources.digest(copied) != item['sha256']:
                raise ImportRefusal('A source changed while being copied. Nothing was published; review again.')
            captured[name] = copied
        spec = json.loads(captured['description'].read_bytes())
        if spec != plan['description']:
            raise ImportRefusal('Captured description differs from its review.')
        instrument = effective(spec, lambda index, _name: captured[f'adapterConfig{index}'])
        if _details(instrument, spec) != details:
            raise ImportRefusal('The captured instrument differs from the review. Review these source files again.')
        (staged / DESCRIPTION_NAME).write_bytes(stored_bytes(instrument))
        receipt = {**plan, 'changed': True, 'instrumentID': details['instrumentID'],
                   'importedAt': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                   'outputRelative': target.relative_to(root).as_posix(),
                   'retainedSources': {name: str(copied.relative_to(staged)) for name, copied in captured.items()}}
        (staged / RECEIPT_NAME).write_bytes(archives.encoded(receipt))
        try:
            archives.publish_directory(staged, target)
        except FileExistsError:
            # The name follows the description, so only another import of
            # the same description can have taken it meanwhile.
            if held(plan, root):
                return _result(plan, root, existing=True)
            raise
    return _result(plan, root, existing=False)
