"""Importing a natural language autoencoder's description: a record in the
workspace, and never a tensor file."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from steerlab_server.experiment import (artifact_imports as imports, artifact_sources, managed_inputs,
                                        nla_describe as describing, nla_instrument as instruments,
                                        nla_instrument_import as importing)
from steerlab_server.experiment.artifact_sources import ImportRefusal
import nla_fixtures as fx

SHA_A, SHA_B = 'a' * 64, 'b' * 64
PINNED_NAME = 'nla-33df62988e13b4f0aa1d2c775bade17d'


def document(**changes):
    """A description of two stacked adapters whose tensor files exist nowhere
    on this machine."""
    files = [fx.declared(SHA_A, 1000, 'adapter_0/adapter_model.safetensors'),
             fx.declared(SHA_B, 2000, 'adapter_1/adapter_model.safetensors')]
    adapters = [fx.adapter_entry(SHA_A, **fx.FIRST), fx.adapter_entry(SHA_B, **fx.SECOND)]
    return fx.description(files, adapters, **changes)


def library_config(spec, **changes):
    """What an adapter library writes beside an adapter with these numbers."""
    config = {'peft_type': 'LORA', 'r': spec['rank'], 'lora_alpha': spec['alpha'], 'use_rslora': spec['stabilized'],
              'target_modules': list(spec['targets']), 'bias': 'none', 'base_model_name_or_path': fx.MODEL,
              'lora_dropout': 0.05, 'inference_mode': True, 'task_type': 'CAUSAL_LM', 'modules_to_save': None}
    config.update(changes)
    return config


def with_config_files(folder, **config_changes):
    """The same instrument, each adapter described by a configuration file."""
    spec = document()
    for index, numbers in enumerate((fx.FIRST, fx.SECOND)):
        name = f'adapter_{index}/adapter_config.json'
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(json.dumps(library_config(numbers, **config_changes)))
        entry = spec['nla']['verbalizer']['adapters'][index]
        spec['nla']['verbalizer']['adapters'][index] = {'fileSHA256': entry['fileSHA256'], 'configFile': name}
    return spec


@pytest.fixture
def source(tmp_path, monkeypatch):
    """A workspace, and a description beside it. No lens library is declared:
    an authoring machine has none."""
    monkeypatch.delenv('STEERLAB_LENS_LIBRARY_ROOT', raising=False)
    root = tmp_path / 'workspace'
    root.mkdir()
    folder = tmp_path / 'download'
    folder.mkdir()
    path = folder / 'description.json'
    path.write_text(json.dumps(document()))
    return path, root


def write(path, spec):
    path.write_text(json.dumps(spec))
    return path


def snapshot(root):
    return {item.relative_to(root).as_posix(): item.read_bytes() for item in sorted(Path(root).rglob('*'))
            if item.is_file()}


def published(root):
    folder = root / importing.FOLDER
    return sorted(item.name for item in folder.iterdir()) if folder.exists() else []


# --- the plan --------------------------------------------------------------------

def test_the_plan_names_the_instrument_and_reads_no_tensor_file(source):
    path, root = source
    plan = imports.inspect_source(path, root)
    details = plan['details']
    assert plan['kind'] == 'nla' and plan['changed'] is False
    assert plan['modelID'] == fx.MODEL and plan['modelRevision'] == fx.REVISION
    assert list(plan['files']) == ['description']
    assert plan['files']['description']['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    name = details['instrumentID']
    assert name.startswith('nla-') and len(name) == 36 and set(name[4:]) <= set('0123456789abcdef')
    assert details['instrumentRecord'] == f'runs/nla-instruments/{name}/instrument.json'
    assert details['tensorFilesRead'] is False
    assert [entry['libraryPath'] for entry in details['tensorFiles']] == [
        f'nla/{SHA_A}/tensors.safetensors', f'nla/{SHA_B}/tensors.safetensors']
    assert [entry['sha256'] for entry in details['tensorFiles']] == [SHA_A, SHA_B]
    assert details['readSite'] == {'block': fx.READ_BLOCK, 'site': 'resid_post'}
    assert details['injectionSite'] == {'block': fx.INJECTION_BLOCK, 'site': 'resid_post'}
    assert details['promptTokens'] == len(fx.PROMPT_IDS)
    assert [adapter['numbersFrom'] for adapter in details['adapters']] == ['description', 'description']
    assert [adapter['scale'] for adapter in details['adapters']] == [16 / 2, 8 / 2]
    assert details['reconstructor'] == 'none described'
    assert any('No tensor file is read or moved' in line for line in plan['warnings'])
    assert any('does not qualify' in line for line in plan['warnings'])
    # A plan publishes nothing.
    assert snapshot(root) == {}


def test_the_plan_hash_covers_every_declared_tensor_file(source):
    path, root = source
    before = imports.inspect_source(path, root)
    for key, value in (('repository', 'example/another'), ('revision', '9' * 40), ('path', 'x/y.safetensors'),
                       ('bytes', 1001), ('sha256', 'c' * 64)):
        spec = document()
        spec['nla']['files'][0][key] = value
        if key == 'sha256':
            spec['nla']['verbalizer']['adapters'][0]['fileSHA256'] = value
        write(path, spec)
        changed = imports.inspect_source(path, root)
        assert changed['planSHA256'] != before['planSHA256'], key
        assert changed['details']['instrumentID'] != before['details']['instrumentID'], key


def test_the_name_of_a_fixed_description_is_pinned():
    """The name is a digest of the effective description, so any change to
    what ``parse`` keeps or how ``to_dict`` writes it renames every
    instrument, and every imported one would then be refused as edited. A
    change here is a migration, not a refactor: say so in the release notes,
    and make the reader accept the old names."""
    instrument = instruments.parse(document())
    assert instruments.instrument_id(instrument) == PINNED_NAME


def test_an_unknown_revision_and_a_reconstructor_are_said(source):
    path, root = source
    write(path, document(**{'modelRevision': None, 'nla.reconstructor': {'path': 'critic.safetensors'}}))
    plan = imports.inspect_source(path, root)
    assert plan['modelRevision'] is None
    assert any('will remain unknown' in line for line in plan['warnings'])
    assert plan['details']['reconstructor'] == 'recorded, not checked or run'
    assert any('reconstructor' in line for line in plan['warnings'])


# --- the import ------------------------------------------------------------------

def test_an_import_publishes_the_effective_description_a_receipt_and_the_sources(source):
    path, root = source
    plan = imports.inspect_source(path, root)
    result = imports.publish(path, root, plan['planSHA256'])
    name = plan['details']['instrumentID']
    assert result['kind'] == 'nla' and result['instrumentID'] == name
    assert result['changed'] is True and result['existing'] is False
    assert result['instrumentRecord'] == f'runs/nla-instruments/{name}/instrument.json'
    assert result['outputDirectory'] == str(root / 'runs/nla-instruments' / name)
    assert result['message'] == (f'Imported instrument {name}. Name runs/nla-instruments/{name}/instrument.json as '
                                 'instrumentRecord in an nla-describe request. Its tensor files are not in this '
                                 'workspace: place them on the engine that runs it.')
    folder = root / 'runs/nla-instruments' / name
    assert sorted(item.relative_to(folder).as_posix() for item in folder.rglob('*') if item.is_file()) == [
        'import-receipt.json', 'instrument.json', 'source/description.json']
    # The published description is the effective one, and it reads back as
    # the same instrument under the same name.
    instrument, _, description_sha = instruments.read_record(root, result['instrumentRecord'])
    assert instrument.to_dict() == instruments.parse(document()).to_dict()
    assert description_sha == plan['details']['effectiveDescriptionSHA256']
    assert instruments.instrument_id(instrument) == name
    assert (folder / 'source/description.json').read_bytes() == path.read_bytes()
    receipt = json.loads((folder / 'import-receipt.json').read_bytes())
    assert receipt['planSHA256'] == plan['planSHA256'] and receipt['instrumentID'] == name
    assert receipt['outputRelative'] == f'runs/nla-instruments/{name}'
    assert receipt['retainedSources'] == {'description': 'source/description.json'}
    assert receipt['changed'] is True and receipt['importedAt'].endswith('Z')
    # Nothing is left beside the instrument.
    assert published(root) == [name]


def test_the_effective_description_parses_to_itself():
    """The name is taken from the effective description, and a run reads the
    published copy of it: parsing that copy must change nothing."""
    first = instruments.parse(document())
    again = instruments.parse(json.loads(json.dumps(first.to_dict())))
    assert again.to_dict() == first.to_dict()
    assert instruments.instrument_id(again) == instruments.instrument_id(first)


def test_a_repeated_import_finds_the_instrument_and_writes_nothing(source):
    path, root = source
    plan = imports.inspect_source(path, root)
    first = imports.publish(path, root, plan['planSHA256'])
    before = snapshot(root)
    again = imports.publish(path, root, imports.inspect_source(path, root)['planSHA256'])
    assert again['existing'] is True and again['changed'] is False
    assert again['instrumentID'] == first['instrumentID']
    assert again['message'] == (f"This workspace already holds this instrument as {first['instrumentID']}, so "
                                'nothing was imported.')
    assert snapshot(root) == before


def test_the_same_instrument_is_one_name_however_its_source_is_laid_out(source):
    """Whitespace, key order, and whether an adapter's numbers are written in
    the description or read from its configuration file do not change the
    instrument."""
    path, root = source
    inline = imports.inspect_source(path, root)
    path.write_text(json.dumps(dict(reversed(list(document().items()))), indent=4))
    reordered = imports.inspect_source(path, root)
    write(path, with_config_files(path.parent))
    from_files = imports.inspect_source(path, root)
    names = {plan['details']['instrumentID'] for plan in (inline, reordered, from_files)}
    assert len(names) == 1
    assert from_files['details']['effectiveDescription'] == inline['details']['effectiveDescription']
    assert len({plan['planSHA256'] for plan in (inline, reordered, from_files)}) == 3


# --- an adapter described by its configuration file ----------------------------------

def test_an_adapters_numbers_can_come_from_its_configuration_file(source):
    path, root = source
    write(path, with_config_files(path.parent))
    plan = imports.inspect_source(path, root)
    assert sorted(plan['files']) == ['adapterConfig0', 'adapterConfig1', 'description']
    assert [adapter['numbersFrom'] for adapter in plan['details']['adapters']] == ['configFile', 'configFile']
    assert [adapter['rank'] for adapter in plan['details']['adapters']] == [fx.FIRST['rank'], fx.SECOND['rank']]
    result = imports.publish(path, root, plan['planSHA256'])
    folder = Path(result['outputDirectory'])
    assert sorted(item.name for item in (folder / 'source').iterdir()) == [
        'adapterConfig0.json', 'adapterConfig1.json', 'description.json']
    stored = json.loads((folder / 'instrument.json').read_text())
    # The effective description holds the numbers, and no file name.
    assert stored['nla']['verbalizer']['adapters'] == instruments.parse(document()).to_dict()['nla']['verbalizer']['adapters']
    assert 'configFile' not in json.dumps(stored)


def test_a_changed_configuration_file_is_another_plan(source):
    path, root = source
    write(path, with_config_files(path.parent))
    plan = imports.inspect_source(path, root)
    config = path.parent / 'adapter_1/adapter_config.json'
    config.write_text(json.dumps(library_config({**fx.SECOND, 'rank': 8})))
    with pytest.raises(ImportRefusal, match='changed. Review a fresh plan'):
        imports.publish(path, root, plan['planSHA256'])
    assert published(root) == []
    assert imports.inspect_source(path, root)['details']['instrumentID'] != plan['details']['instrumentID']


@pytest.mark.parametrize('change, said', [
    ({'use_dora': True}, 'weight-decomposed'),
    ({'modules_to_save': ['lm_head']}, 'saved extra modules'),
    ({'auto_mapping': {'base_model_class': 'X'}}, 'automatic class mapping'),
    ({'target_modules': 'q_proj|v_proj'}, 'pattern'),
    ({'base_model_name_or_path': 'example/another-base'}, 'trained on'),
    ({'peft_type': 'IA3'}, 'only plain low-rank adapters'),
    ({'a_field_from_a_newer_release': 1}, 'does not know'),
    ({'use_rslora': None}, 'never guessed'),
])
def test_a_configuration_file_outside_the_whitelist_is_refused_by_its_adapter(source, change, said):
    path, root = source
    write(path, with_config_files(path.parent, **change))
    with pytest.raises(ImportRefusal, match=said) as refusal:
        imports.inspect_source(path, root)
    assert 'nla.verbalizer.adapters[0].configFile (adapter_0/adapter_config.json)' in str(refusal.value)
    assert refusal.value.repair_action


@pytest.mark.parametrize('entry, said', [
    ({'fileSHA256': SHA_A, 'configFile': 'adapter_0/adapter_config.json', 'rank': 4}, 'exactly fileSHA256 and configFile'),
    ({'fileSHA256': SHA_A, 'configFile': '../adapter_config.json'}, 'without parent traversal'),
    ({'fileSHA256': SHA_A, 'configFile': '/etc/hosts'}, 'without parent traversal'),
    ({'fileSHA256': SHA_A, 'configFile': 7}, 'Supply nla.verbalizer.adapters'),
    ({'fileSHA256': SHA_A, 'configFile': 'description.json'}, 'already uses'),
    ({'fileSHA256': 'short', 'configFile': 'adapter_0/adapter_config.json'}, 'fileSHA256'),
])
def test_a_configuration_file_reference_that_is_not_one_file_beside_the_description_is_refused(source, entry, said):
    path, root = source
    spec = with_config_files(path.parent)
    spec['nla']['verbalizer']['adapters'][0] = entry
    write(path, spec)
    with pytest.raises(ImportRefusal, match=said):
        imports.inspect_source(path, root)


def test_a_configuration_file_that_is_a_link_is_missing_is_not_json_or_is_large_is_refused(source):
    path, root = source
    write(path, with_config_files(path.parent))
    config = path.parent / 'adapter_0/adapter_config.json'
    original = config.read_bytes()
    config.write_bytes(b'{not json')
    with pytest.raises(ImportRefusal, match='not valid UTF-8 JSON'):
        imports.inspect_source(path, root)
    config.write_bytes(b' ' * (1024 * 1024 + 1))
    with pytest.raises(ImportRefusal, match='larger than 1 MiB, so it was not read'):
        imports.inspect_source(path, root)
    config.unlink()
    config.mkdir()
    with pytest.raises(ImportRefusal, match='is not a file') as refusal:
        imports.inspect_source(path, root)
    assert 'adapter_config.json' in refusal.value.repair_action
    config.rmdir()
    with pytest.raises(ImportRefusal, match='no such file is beside the description') as refusal:
        imports.inspect_source(path, root)
    assert 'numbers in the description' in refusal.value.repair_action
    elsewhere = path.parent.parent / 'elsewhere.json'
    elsewhere.write_bytes(original)
    config.symlink_to(elsewhere)
    with pytest.raises(ImportRefusal, match='without symbolic links'):
        imports.inspect_source(path, root)


def test_a_tensor_file_named_as_a_configuration_file_is_refused_before_a_byte_is_read(source, monkeypatch):
    """A description must not be able to make the import read a large file."""
    path, root = source
    spec = with_config_files(path.parent)
    tensor = path.parent / 'adapter_0/adapter_model.safetensors'
    with tensor.open('wb') as stream:
        stream.truncate(8 * 1024 * 1024)
    spec['nla']['verbalizer']['adapters'][0]['configFile'] = 'adapter_0/adapter_model.safetensors'
    write(path, spec)
    read = []
    original = artifact_sources.digest
    monkeypatch.setattr(artifact_sources, 'digest', lambda item: read.append(Path(item).name) or original(item))
    with pytest.raises(ImportRefusal, match='larger than 1 MiB, so it was not read') as refusal:
        imports.inspect_source(path, root)
    assert 'not a tensor file' in refusal.value.repair_action
    assert read == []


@pytest.mark.parametrize('initialization, accepted', [
    (True, True), (False, True), ('gaussian', True), ('orthogonal', True),
    ('pissa', False), ('pissa_niter_4', False), ('olora', False), ('corda', False), ('eva', False),
    ('loftq', False), ('mica', False), (1, False), (None, False),
])
def test_an_initialization_that_rewrites_the_base_weights_is_refused(source, initialization, accepted):
    path, root = source
    write(path, with_config_files(path.parent, init_lora_weights=initialization))
    if accepted:
        assert imports.inspect_source(path, root)['details']['instrumentID'] == PINNED_NAME
        return
    with pytest.raises(ImportRefusal, match='init_lora_weights') as refusal:
        imports.inspect_source(path, root)
    assert 'unmodified base model' in str(refusal.value)
    assert 'converted to plain low-rank adaptation' in refusal.value.repair_action


@pytest.mark.parametrize('alpha', [10 ** 400, 10 ** 7, 0, -1, float('inf'), True, '16'])
def test_an_alpha_out_of_range_is_a_refusal_wherever_it_is_written(source, alpha):
    path, root = source
    spec = document()
    spec['nla']['verbalizer']['adapters'][0]['alpha'] = alpha
    path.write_text(json.dumps(spec))
    with pytest.raises(ImportRefusal, match='alpha must be a positive number'):
        imports.inspect_source(path, root)
    if isinstance(alpha, (int, float)):
        write(path, with_config_files(path.parent, lora_alpha=alpha))
        with pytest.raises(ImportRefusal, match='alpha must be a positive number'):
            imports.inspect_source(path, root)


# --- a description that reviews cleanly can be imported -------------------------------

def _nested(depth):
    value = 1
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize('notes, said', [
    ({'perItem': {'a': {'b': [1] * 480000}}}, 'larger than 4 MiB'),
    ({'note': 'x\ud800y'}, 'not valid Unicode'),
    ({'deep': 'NESTED'}, 'too deeply'),
])
def test_a_description_that_cannot_be_written_as_a_record_is_refused_at_the_plan(source, notes, said):
    """Each of these is under the description's size limit and parses. Each
    used to review cleanly and then fail, or publish a record no run reads."""
    path, root = source
    if notes.get('deep') == 'NESTED':
        notes = {'deep': _nested(3000)}
    try:
        text = json.dumps(document(**{'nla.reportedScores': notes}), separators=(',', ':'))
    except RecursionError:
        pytest.skip('this interpreter cannot write the nested fixture')
    assert len(text) < 1024 * 1024
    path.write_text(text)
    with pytest.raises(ImportRefusal, match=said) as refusal:
        imports.inspect_source(path, root)
    assert refusal.value.repair_action != ImportRefusal.repair_action
    assert published(root) == []


def test_the_published_record_is_the_reviewed_bytes_and_reads_back(source):
    path, root = source
    write(path, document(**{'source': {'note': 'prompt text \u2014 with an em dash, and \u00e9'},
                            'nla.reportedScores': {'deep': _nested(200), 'table': list(range(5000))}}))
    plan = imports.inspect_source(path, root)
    result = imports.publish(path, root, plan['planSHA256'])
    stored = (root / result['instrumentRecord']).read_bytes()
    assert stored == importing.stored_bytes(instruments.parse(json.loads(path.read_text())))
    assert len(stored) <= instruments.MAX_RECORD_BYTES and '\u2014'.encode() in stored
    instrument, _, digest = instruments.read_record(root, result['instrumentRecord'])
    assert digest == plan['details']['effectiveDescriptionSHA256']
    assert instruments.instrument_id(instrument) == result['instrumentID']


# --- what an import refuses -------------------------------------------------------

@pytest.mark.parametrize('changes, said', [
    ({'nla.weights': 'fullModel'}, 'whole fine-tuned models'),
    ({'nla.convention': 'embedding-replace-fixed-scale-v1'}, 'embedding-replace-fixed-scale-v1'),
    ({'nla.readSite': {'block': fx.LAYERS, 'site': 'resid_post'}}, 'readSite'),
    ({'nla.surprise': 1}, 'surprise'),
    ({'schemaVersion': 2}, 'schemaVersion'),
    ({'hiddenSize': 0}, 'hiddenSize'),
])
def test_a_description_the_instrument_reader_refuses_is_an_import_refusal_with_a_repair(source, changes, said):
    path, root = source
    write(path, document(**changes))
    with pytest.raises(ImportRefusal, match=said) as refusal:
        imports.inspect_source(path, root)
    assert isinstance(refusal.value.repair_action, str) and refusal.value.repair_action
    assert published(root) == []


def test_a_tensor_file_that_can_carry_code_is_refused_in_the_description(source):
    path, root = source
    spec = document()
    spec['nla']['files'][0]['path'] = 'adapter_0/adapter_model.bin'
    write(path, spec)
    with pytest.raises(ImportRefusal, match='can carry code') as refusal:
        imports.inspect_source(path, root)
    assert 'safetensors' in refusal.value.repair_action


def test_the_other_kinds_are_read_as_before_and_an_unknown_kind_lists_all_three(source):
    path, root = source
    write(path, {'schemaVersion': 1, 'kind': 'probe', 'modelID': fx.MODEL, 'hiddenSize': 4, 'layerCount': 2,
                 'tensorFile': 'x.safetensors'})
    with pytest.raises(ImportRefusal, match='Choose jlens, sae-decoder, or nla'):
        imports.inspect_source(path, root)
    # A lens description that carries an instrument's block is still refused
    # as a lens description: the kind chooses the reader.
    write(path, {**document(), 'kind': 'jlens'})
    with pytest.raises(ImportRefusal, match='documented fields'):
        imports.inspect_source(path, root)


def test_a_stale_review_publishes_nothing(source):
    path, root = source
    plan = imports.inspect_source(path, root)
    write(path, document(**{'nla.readSite': {'block': fx.READ_BLOCK - 1, 'site': 'resid_post'}}))
    with pytest.raises(ImportRefusal, match='Review a fresh plan'):
        imports.publish(path, root, plan['planSHA256'])
    assert published(root) == []


def test_a_source_that_changes_while_it_is_copied_publishes_nothing(source, monkeypatch):
    path, root = source
    plan = imports.inspect_source(path, root)
    original = importing.shutil.copyfile
    def changed_copy(origin, target):
        value = original(origin, target)
        Path(target).write_text(json.dumps(document(**{'hiddenSize': fx.HIDDEN + 1})))
        return value
    monkeypatch.setattr(importing.shutil, 'copyfile', changed_copy)
    with pytest.raises(ImportRefusal, match='while being copied'):
        imports.publish(path, root, plan['planSHA256'])
    assert published(root) == []


# --- a name that is taken ----------------------------------------------------------

def _name(path, root):
    return imports.inspect_source(path, root)['details']['instrumentID']


@pytest.mark.parametrize('there', ['link', 'file', 'empty folder', 'another description', 'unreadable description',
                                   'description is a link'])
def test_something_else_at_the_instruments_name_is_refused_and_left_alone(source, there):
    path, root = source
    plan = imports.inspect_source(path, root)
    target = root / 'runs/nla-instruments' / plan['details']['instrumentID']
    target.parent.mkdir(parents=True)
    elsewhere = root.parent / 'elsewhere'
    if there == 'link':
        elsewhere.mkdir()
        target.symlink_to(elsewhere)
        said = 'is a symbolic link'
    elif there == 'file':
        target.write_text('x')
        said = 'is not a folder'
    else:
        target.mkdir()
        said = 'does not hold the instrument this description makes'
        if there == 'empty folder':
            said = 'An empty folder named'
        elif there == 'another description':
            (target / 'instrument.json').write_text(json.dumps(document(**{'hiddenSize': fx.HIDDEN + 1})))
        elif there == 'unreadable description':
            (target / 'instrument.json').write_text('{')
        elif there == 'description is a link':
            elsewhere.write_text(json.dumps(instruments.parse(document()).to_dict()))
            (target / 'instrument.json').symlink_to(elsewhere)
    before = snapshot(root)
    with pytest.raises(ImportRefusal, match=said) as refusal:
        imports.publish(path, root, plan['planSHA256'])
    assert ('aside' in refusal.value.repair_action) is (there != 'empty folder')
    assert snapshot(root) == before
    assert published(root) == [target.name]


@pytest.mark.parametrize('linked', ['runs', 'runs/nla-instruments'])
def test_a_library_folder_reached_through_a_link_is_refused_and_nothing_is_written_through_it(source, linked):
    path, root = source
    plan = imports.inspect_source(path, root)
    elsewhere = root.parent / 'elsewhere'
    elsewhere.mkdir()
    (root / linked).parent.mkdir(parents=True, exist_ok=True)
    (root / linked).symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(ImportRefusal, match='reached through a symbolic link') as refusal:
        imports.publish(path, root, plan['planSHA256'])
    assert 'ordinary folders' in refusal.value.repair_action
    assert list(elsewhere.rglob('*')) == []


def test_two_imports_of_one_description_at_once_give_one_instrument(source, monkeypatch):
    path, root = source
    plan = imports.inspect_source(path, root)
    original = importing.archives.publish_directory
    calls = []
    def racing(staged, target):
        if not calls:
            calls.append(1)
            # Another import of the same description lands first.
            other = imports.publish(path, root, plan['planSHA256'])
            assert other['existing'] is False
        return original(staged, target)
    monkeypatch.setattr(importing.archives, 'publish_directory', racing)
    result = imports.publish(path, root, plan['planSHA256'])
    assert result['existing'] is True and result['changed'] is False
    assert published(root) == [plan['details']['instrumentID']]


def test_an_empty_claim_that_appears_mid_import_is_said_to_be_one(source, monkeypatch):
    """Where a file system has no create-only rename, another import of the
    same description holds the name as an empty folder for a moment."""
    path, root = source
    plan = imports.inspect_source(path, root)
    target = root / 'runs/nla-instruments' / plan['details']['instrumentID']
    def claimed(staged, destination):
        target.mkdir(parents=True)
        raise FileExistsError(str(destination))
    monkeypatch.setattr(importing.archives, 'publish_directory', claimed)
    with pytest.raises(ImportRefusal, match='may be another import') as refusal:
        imports.publish(path, root, plan['planSHA256'])
    assert 'Import again in a moment' in refusal.value.repair_action
    assert list(target.iterdir()) == []
    assert sorted(item.name for item in target.parent.iterdir()) == [target.name]


def test_a_folder_that_appears_mid_import_and_is_not_the_instrument_is_refused(source, monkeypatch):
    path, root = source
    plan = imports.inspect_source(path, root)
    target = root / 'runs/nla-instruments' / plan['details']['instrumentID']
    original = importing.archives.publish_directory
    def racing(staged, destination):
        target.mkdir(parents=True, exist_ok=True)
        (target / 'note.txt').write_text('mine')
        return original(staged, destination)
    monkeypatch.setattr(importing.archives, 'publish_directory', racing)
    with pytest.raises(ImportRefusal, match='does not hold the instrument'):
        imports.publish(path, root, plan['planSHA256'])
    assert sorted(item.name for item in target.iterdir()) == ['note.txt']


# --- using the imported instrument ---------------------------------------------------

@pytest.fixture
def imported(tmp_path, monkeypatch):
    """A real tiny instrument, imported, with its tensor files in a library
    and a vector to describe."""
    root = tmp_path / 'ws'
    root.mkdir()
    library = tmp_path / 'lens-library'
    library.mkdir()
    monkeypatch.setenv('STEERLAB_ROOT', str(root))
    monkeypatch.setenv('STEERLAB_LENS_LIBRARY_ROOT', str(library))
    model = fx.tiny_model()
    spec = fx.instrument_files(library, model)
    path = tmp_path / 'download' / 'description.json'
    path.parent.mkdir()
    path.write_text(json.dumps(spec))
    result = imports.publish(path, root, imports.inspect_source(path, root)['planSHA256'])
    return root, model, result, fx.write_vector(root)


def _config(record, vector):
    return describing.DescribeConfig.from_dict({
        'modelID': fx.MODEL, 'revision': fx.REVISION, 'instrumentRecord': record, 'directions': [vector],
        'randomDirections': 1, 'sampledDescriptions': 1, 'maxNewTokens': 4, 'dtype': 'float32'})


def test_a_request_names_the_imported_description_and_a_run_reports_the_instrument(imported):
    root, model, result, vector = imported
    config = _config(result['instrumentRecord'], vector)
    review = describing.preflight(config, root)
    assert review['instrument']['instrumentID'] == result['instrumentID']
    assert review['instrument']['imported'] is True and review['filesHeld'] is True
    # Only the description travels with a request: the receipt and the
    # retained sources stay in the workspace, and the tensor files were never
    # there.
    request = {'operation': describing.OPERATION, 'parameters': {'config': config.to_dict()}}
    listed = sorted(entry['path'] for entry in managed_inputs.plan(request, root)['files'])
    assert listed == sorted([result['instrumentRecord'], vector + '.json', vector + '.safetensors'])
    done = describing.describe(config, root=root, model=model, log=lambda *_: None)
    report = json.loads(Path(done['reportPath']).read_text())
    assert report['instrument']['instrumentID'] == result['instrumentID']
    assert report['instrument']['imported'] is True


def test_a_description_written_by_hand_is_used_and_reported_as_not_imported(imported):
    root, _model, result, vector = imported
    stored = json.loads((root / result['instrumentRecord']).read_text())
    record = fx.write_record(root, stored, 'instruments/mine/instrument.json')
    review = describing.preflight(_config(record, vector), root)
    assert review['instrument']['imported'] is False
    assert review['instrument']['instrumentID'] == result['instrumentID']


def test_an_imported_description_that_was_edited_in_place_is_refused(imported):
    root, _model, result, vector = imported
    path = root / result['instrumentRecord']
    stored = json.loads(path.read_text())
    stored['nla']['readSite']['block'] = fx.READ_BLOCK - 1
    path.write_text(json.dumps(stored))
    with pytest.raises(describing.DescribeError, match='does not describe instrument') as refusal:
        describing.preflight(_config(result['instrumentRecord'], vector), root)
    assert result['instrumentID'] in str(refusal.value)
    assert 'science artifact-plan' in refusal.value.repair_action
    # An unedited description copied into another instrument's folder is
    # refused the same way: the folder's name is a claim about its contents.
    original = instruments.parse(json.loads((root / result['instrumentRecord']).parent.joinpath(
        'source/description.json').read_text())).to_dict()
    copied = fx.write_record(root, original, f"runs/nla-instruments/nla-{'0' * 32}/instrument.json")
    with pytest.raises(describing.DescribeError, match='does not describe instrument') as refusal:
        describing.preflight(_config(copied, vector), root)
    assert 'written by hand' in str(refusal.value) and 'another folder' in refusal.value.repair_action


@pytest.mark.parametrize('spelling', ['Runs/nla-instruments/{name}/instrument.json',
                                      'runs/NLA-Instruments/{name}/instrument.json',
                                      'runs/nla-instruments/{name}/Instrument.JSON'])
def test_another_spelling_of_the_imports_place_is_the_same_place(imported, spelling):
    """On a disk that ignores case these name the imported file itself, so
    an edit there must not pass as a description kept elsewhere."""
    root, _model, result, vector = imported
    stored = json.loads((root / result['instrumentRecord']).read_text())
    stored['nla']['readSite']['block'] = fx.READ_BLOCK - 1
    reference = spelling.format(name=result['instrumentID'])
    try:
        fx.write_record(root, stored, reference)
    except OSError:
        pytest.skip('this disk does not allow that spelling beside the imported folder')
    with pytest.raises(describing.DescribeError, match='does not describe instrument'):
        describing.preflight(_config(reference, vector), root)


# --- the command line and the workbench route ------------------------------------------

def test_the_command_line_plans_imports_and_says_where_the_files_go(source):
    path, root = source
    def call(verb, *args):
        done = subprocess.run([sys.executable, '-m', 'steerlab_server.client_cli', 'science', verb, str(path),
                               '--root', str(root), '--json', *args], capture_output=True, text=True)
        return done.returncode, json.loads(done.stdout)
    code, review = call('artifact-plan')
    assert code == 0 and review['result']['kind'] == 'nla', review
    name = review['result']['details']['instrumentID']
    code, first = call('artifact-import', '--plan-sha256', review['result']['planSHA256'])
    assert code == 0 and first['changed'] is True, first
    assert first['message'].startswith(f'Imported instrument {name}. Name runs/nla-instruments/{name}/instrument.json')
    code, again = call('artifact-import', '--plan-sha256', review['result']['planSHA256'])
    assert code == 0 and again['changed'] is False and again['result']['existing'] is True, again
    assert again['message'] == f'This workspace already holds this instrument as {name}, so nothing was imported.'
    code, rejected = call('artifact-import', '--plan-sha256', '0' * 64)
    assert code == 65 and rejected['error']['code'] == 'artifactImportRefused', rejected
    path.write_text(json.dumps(document(**{'nla.weights': 'fullModel'})))
    code, refused = call('artifact-plan')
    assert code == 65 and refused['error']['code'] == 'artifactImportRefused', refused
    assert 'whole fine-tuned models' in refused['error']['reason']
    assert refused['error']['repairAction'] != ImportRefusal.repair_action


def test_the_workbench_route_stages_plans_and_imports_a_description(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from steerlab_server.api.artifact_import_routes import build_router
    monkeypatch.setenv('STEERLAB_ROOT', str(tmp_path))
    monkeypatch.delenv('STEERLAB_LENS_LIBRARY_ROOT', raising=False)
    jobs = []
    def submit(kind, work):
        jobs.append(work)
        return SimpleNamespace(id='import-job')
    app = FastAPI()
    app.include_router(build_router(SimpleNamespace(jobs=SimpleNamespace(submit=submit))))
    client = TestClient(app)
    staging = tmp_path / 'local'
    staging.mkdir()
    spec = with_config_files(staging)
    uploads = [('description.json', json.dumps(spec).encode())] + [
        (f'adapter_{index}/adapter_config.json', (staging / f'adapter_{index}/adapter_config.json').read_bytes())
        for index in range(2)]
    source = 'c' * 32
    for name, data in uploads:
        response = client.post(f'/api/artifact-imports/stage/{source}/{name}', content=data,
                               headers={'X-Content-SHA256': hashlib.sha256(data).hexdigest()})
        assert response.status_code == 200, response.text
    reference = f'.steerlab/artifact-inputs/{source}/description.json'
    review = client.post('/api/artifact-imports/plan', json={'descriptionFile': reference})
    assert review.status_code == 200, review.text
    assert review.json()['kind'] == 'nla'
    response = client.post('/api/artifact-imports/import',
                           json={'descriptionFile': reference, 'planSHA256': review.json()['planSHA256']})
    assert response.json() == {'jobId': 'import-job'}
    result = jobs[0](SimpleNamespace(log=lambda _: None))
    assert (tmp_path / result['instrumentRecord']).is_file()
    assert result['instrumentID'] == review.json()['details']['instrumentID']
    # A refused description answers with its own repair, as both command
    # lines do, and not with the general one for lens files.
    refused = 'd' * 32
    data = json.dumps(document(**{'nla.weights': 'fullModel'})).encode()
    assert client.post(f'/api/artifact-imports/stage/{refused}/description.json', content=data,
                       headers={'X-Content-SHA256': hashlib.sha256(data).hexdigest()}).status_code == 200
    answer = client.post('/api/artifact-imports/plan',
                         json={'descriptionFile': f'.steerlab/artifact-inputs/{refused}/description.json'})
    assert answer.status_code == 400
    detail = answer.json()['detail']
    assert detail['code'] == 'artifactImportRefused' and 'whole fine-tuned models' in detail['reason']
    assert 'published as adapters' in detail['repairAction']
    # A refusal with no repair of its own still gets the general one.
    answer = client.post('/api/artifact-imports/plan', json={'descriptionFile': '/outside/description.json'})
    assert answer.json()['detail']['repairAction'] == ImportRefusal.repair_action


# --- one base model revision across the description and each adapter (NLA-2) -----------

def _configs(path, revisions, **spec_changes):
    """Each adapter described by a configuration file naming its own base revision."""
    spec = document(**spec_changes)
    for index, numbers in enumerate((fx.FIRST, fx.SECOND)):
        name = f'adapter_{index}/adapter_config.json'
        (path.parent / name).parent.mkdir(parents=True, exist_ok=True)
        (path.parent / name).write_text(json.dumps(library_config(numbers, revision=revisions[index])))
        entry = spec['nla']['verbalizer']['adapters'][index]
        spec['nla']['verbalizer']['adapters'][index] = {'fileSHA256': entry['fileSHA256'], 'configFile': name}
    return write(path, spec)


def test_adapters_that_name_the_descriptions_revision_import_as_before(source):
    path, root = source
    plain = imports.inspect_source(path, root)
    _configs(path, [fx.REVISION, fx.REVISION.upper()])               # the same commit, in either case
    plan = imports.inspect_source(path, root)
    assert plan['details']['instrumentID'] == plain['details']['instrumentID']
    assert plan['details']['baseRevision'] == {
        'description': fx.REVISION, 'effective': fx.REVISION, 'effectiveFrom': 'description',
        'adapterConfigurations': [{'adapter': 0, 'revision': fx.REVISION, 'kind': 'commit'},
                                  {'adapter': 1, 'revision': fx.REVISION.upper(), 'kind': 'commit'}]}
    assert not any('revision' in line for line in plan['warnings'])
    assert plain['details']['baseRevision'] == {'description': fx.REVISION, 'effective': fx.REVISION,
                                                'effectiveFrom': 'description', 'adapterConfigurations': []}


def test_an_adapter_trained_on_another_revision_than_the_description_names_is_refused(source):
    """The review's case: the description names one commit and the adapter
    configuration files name another. That imported without a word."""
    path, root = source
    _configs(path, ['c' * 40, 'c' * 40])
    with pytest.raises(ImportRefusal, match=f"names revision {fx.REVISION} of the base model, and adapter 1's "
                                            'configuration file names ' + 'c' * 40) as refusal:
        imports.inspect_source(path, root)
    assert 'Set modelRevision' in refusal.value.repair_action
    assert published(root) == []


def test_two_adapters_trained_on_different_revisions_are_refused(source):
    path, root = source
    _configs(path, ['c' * 40, 'd' * 40], modelRevision=fx.DELETE)
    with pytest.raises(ImportRefusal, match='name different revisions of the base model') as refusal:
        imports.inspect_source(path, root)
    assert 'adapter 1: ' + 'c' * 40 in str(refusal.value) and 'adapter 2: ' + 'd' * 40 in str(refusal.value)


def test_a_silent_description_takes_the_revision_its_adapters_name(source):
    path, root = source
    _configs(path, [None, 'C' * 40], modelRevision=fx.DELETE)
    plan = imports.inspect_source(path, root)
    assert plan['modelRevision'] == 'c' * 40
    assert plan['details']['baseRevision']['effectiveFrom'] == 'adapterConfiguration'
    assert plan['details']['baseRevision']['description'] is None
    assert any('records that revision' in line and 'must pin that revision' in line for line in plan['warnings'])
    assert not any('it will remain unknown' in line for line in plan['warnings'])
    result = imports.publish(path, root, plan['planSHA256'])
    stored = json.loads((Path(result['outputDirectory']) / 'instrument.json').read_text())
    assert stored['modelRevision'] == 'c' * 40
    # It is the instrument a description that states the revision makes.
    stated = imports.inspect_source(write(path, document(modelRevision='c' * 40)), root)
    assert stated['details']['instrumentID'] == plan['details']['instrumentID']


@pytest.mark.parametrize('declared', [fx.REVISION, None])
def test_a_branch_name_is_reported_and_neither_compared_nor_recorded(source, declared):
    path, root = source
    changes = {} if declared else {'modelRevision': fx.DELETE}
    _configs(path, ['main', None], **changes)
    plan = imports.inspect_source(path, root)
    assert plan['modelRevision'] == declared
    assert plan['details']['baseRevision']['adapterConfigurations'] == [
        {'adapter': 0, 'revision': 'main', 'kind': 'name'}]
    assert any("Adapter 1's configuration file names the base model revision 'main'" in line
               and 'a name that can move' in line for line in plan['warnings'])
    assert any('it will remain unknown' in line for line in plan['warnings']) is (declared is None)


def test_a_revision_that_is_not_text_is_refused(source):
    path, root = source
    _configs(path, [7, None])
    with pytest.raises(ImportRefusal, match='`revision` is not text'):
        imports.inspect_source(path, root)


# --- an instrument already held, and the record of its import (NLA-6) ------------------

def _import_twice(source, damage):
    path, root = source
    first = imports.publish(path, root, imports.inspect_source(path, root)['planSHA256'])
    folder = Path(first['outputDirectory'])
    damage(folder)
    before = snapshot(root)
    again = imports.publish(path, root, imports.inspect_source(path, root)['planSHA256'])
    assert snapshot(root) == before                      # nothing is rewritten or restored
    assert again['existing'] is True and again['changed'] is False
    return first, again


def test_a_fresh_import_and_an_intact_one_have_a_verified_history(source):
    first, again = _import_twice(source, lambda folder: None)
    assert first['importHistory'] == again['importHistory'] == {
        'status': 'verified', 'problems': [], 'covers': list(importing.HISTORY_COVERS)}
    assert first['warnings'] == again['warnings']
    assert 'incomplete' not in again['message']


@pytest.mark.parametrize('damage, said', [
    (lambda folder: (folder / 'import-receipt.json').unlink(), 'the import receipt (import-receipt.json) is missing'),
    (lambda folder: (folder / 'import-receipt.json').write_text('{'), 'cannot be read'),
    (lambda folder: (folder / 'import-receipt.json').write_text(json.dumps({'instrumentID': folder.name, 'files': {}})),
     'does not list the source files'),
    # A receipt copied from another instrument's folder is not this one's.
    (lambda folder: (folder / 'import-receipt.json').write_text(json.dumps(
        {**json.loads((folder / 'import-receipt.json').read_text()), 'instrumentID': 'nla-' + '0' * 32})),
     "is not this instrument's"),
    (lambda folder: (folder / 'import-receipt.json').write_text('{"files": {}}'), "is not this instrument's"),
    (lambda folder: (folder / 'source' / 'description.json').unlink(), 'the kept source source/description.json is missing'),
    (lambda folder: (folder / 'source' / 'description.json').write_text('{"kind": "nla"}'),
     'the kept source source/description.json is not the file the receipt names'),
])
def test_an_instrument_whose_import_record_is_damaged_is_used_and_said_to_be_incomplete(source, damage, said):
    """The review's case: the receipt and the kept description were removed,
    and the repeated import answered `existing` with no warning."""
    _first, again = _import_twice(source, damage)
    assert again['importHistory']['status'] == 'incomplete'
    assert any(said in problem for problem in again['importHistory']['problems'])
    assert 'Its import record is incomplete' in again['message'] and said in again['message']
    assert any('is intact and can be used' in line and 'Nothing was rewritten' in line for line in again['warnings'])


def _edit_receipt(change, *, rehash=False):
    def damage(folder):
        path = folder / 'import-receipt.json'
        receipt = json.loads(path.read_text())
        change(receipt)
        if rehash:
            receipt['planSHA256'] = importing._reviewed_plan_digest(receipt)
        path.write_text(json.dumps(receipt, indent=2, sort_keys=True))
    return damage


@pytest.mark.parametrize('change', [
    # The review's case (R8): only the revision, the kept sources untouched.
    lambda receipt: receipt.update(modelRevision='f' * 40),
    lambda receipt: receipt.update(modelID='another/model'),
    lambda receipt: receipt['details'].update(tensorFiles=[]),
    lambda receipt: receipt.update(warnings=['added afterwards']),
    lambda receipt: receipt.update(planSHA256='0' * 64),
    lambda receipt: receipt.pop('planSHA256'),
])
def test_a_receipt_changed_after_the_import_is_not_a_verified_history(source, change):
    """`verified` said only that the kept files matched the receipt, so a
    receipt with its model revision edited still read as verified. The plan
    hash a receipt carries is now computed again from the receipt's own
    fields."""
    _first, again = _import_twice(source, _edit_receipt(change))
    assert again['importHistory']['status'] == 'incomplete'
    assert any('is not the plan it records' in problem for problem in again['importHistory']['problems'])
    assert again['importHistory']['covers'] == list(importing.HISTORY_COVERS)
    assert 'is intact and can be used' in ' '.join(again['warnings'])


def test_a_receipt_with_no_hash_and_a_plan_that_cannot_be_hashed_is_not_verified(source):
    """Python reads `NaN` in JSON, and the plan's hash refuses one. With the
    hash removed too, "no hash" equalled "no hash" and the receipt passed."""
    def damage(folder):
        path = folder / 'import-receipt.json'
        receipt = json.loads(path.read_text())
        del receipt['planSHA256']
        receipt['warnings'] = ['added afterwards']
        text = json.dumps(receipt, indent=2, sort_keys=True)
        path.write_text(text[:text.rindex('}')] + ', "junk": NaN}')

    _first, again = _import_twice(source, damage)
    assert again['importHistory']['status'] == 'incomplete'
    assert any('is not the plan it records' in problem for problem in again['importHistory']['problems'])


@pytest.mark.parametrize('key, value, called', [
    ('modelRevision', 'f' * 40, 'model revision'), ('modelID', 'another/model', 'model')])
def test_a_receipt_rewritten_with_its_hash_still_has_to_name_the_instruments_model(source, key, value, called):
    """A receipt edited and hashed again is a consistent record of some other
    import. It is held to the instrument, whose own record is its name."""
    _first, again = _import_twice(source, _edit_receipt(lambda receipt: receipt.update({key: value}), rehash=True))
    assert again['importHistory']['status'] == 'incomplete'
    assert any(f'names another {called} than the instrument does' in problem
               for problem in again['importHistory']['problems'])


def test_the_plan_hash_of_a_receipt_is_the_hash_the_review_showed(source):
    path, root = source
    reviewed = imports.inspect_source(path, root)['planSHA256']
    first = imports.publish(path, root, reviewed)
    receipt = json.loads((Path(first['outputDirectory']) / 'import-receipt.json').read_text())
    assert receipt['planSHA256'] == reviewed == importing._reviewed_plan_digest(receipt)
    assert receipt['changed'] is True and set(importing._RECEIPT_ADDS) <= set(receipt)


def test_the_same_instrument_from_sources_laid_out_differently_is_not_a_damaged_history(source):
    path, root = source
    first = imports.publish(path, root, imports.inspect_source(path, root)['planSHA256'])
    path.write_text(json.dumps(dict(reversed(list(document().items()))), indent=4))
    again = imports.publish(path, root, imports.inspect_source(path, root)['planSHA256'])
    assert again['existing'] is True and again['instrumentID'] == first['instrumentID']
    assert again['importHistory']['status'] == 'verified'
