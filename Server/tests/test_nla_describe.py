"""`nla-describe`: directions described in words by an imported instrument,
on a tiny random model, with every description beside its controls."""
from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from steerlab_server.experiment import (diagnostic_archives as archives, managed_inputs, managed_methods,
                                        method_authoring, nla_describe as describing,
                                        nla_instrument as instruments)
from steerlab_server.steering import vector_store
import nla_fixtures as fx


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    root = tmp_path / 'ws'
    root.mkdir()
    library = tmp_path / 'lens-library'
    library.mkdir()
    monkeypatch.setenv('STEERLAB_ROOT', str(root))
    monkeypatch.setenv('STEERLAB_LENS_LIBRARY_ROOT', str(library))
    return root, library


@pytest.fixture
def ready(workspace):
    """A workspace with a record and a vector, a library with the files, and
    the tiny model they fit."""
    root, library = workspace
    model = fx.tiny_model()
    document = fx.instrument_files(library, model)
    record = fx.write_record(root, document)
    vector = fx.write_vector(root)
    return root, library, model, document, record, vector


def config_for(record, directions, **overrides):
    values = {'modelID': fx.MODEL, 'revision': fx.REVISION, 'instrumentRecord': record,
              'directions': [directions] if isinstance(directions, str) else list(directions),
              'randomDirections': 2, 'sampledDescriptions': 2, 'maxNewTokens': 6, 'dtype': 'float32'}
    values.update(overrides)
    return describing.DescribeConfig.from_dict(values)


def rows_of(result):
    run = Path(result['runDirectory'])
    return [json.loads(line) for line in (run / describing.ROWS).read_text().splitlines()]


def report_of(result):
    return json.loads(Path(result['reportPath']).read_text())


# --- the request ---------------------------------------------------------------------

def test_the_defaults_are_five_descriptions_a_negation_and_three_random_directions():
    config = describing.DescribeConfig.from_dict({
        'modelID': fx.MODEL, 'revision': fx.REVISION, 'instrumentRecord': 'runs/nla/i.json',
        'directions': ['runs/x/a', 'runs/x/b']})
    assert (config.negation, config.randomDirections, config.sampledDescriptions, config.temperature) == (
        True, 3, 4, 0.7)
    assert config.rows_per_direction == 5 and config.descriptions_per_row == 5 and config.generations == 50
    assert describing.DescribeConfig.from_dict(config.to_dict()) == config


@pytest.mark.parametrize('change, message', [
    ({'directions': []}, 'between 1 and'),
    ({'directions': ['a', 'a']}, 'once'),
    ({'directions': ['../outside']}, 'relative ordinary'),
    ({'instrumentRecord': '/etc/instrument.json'}, 'relative ordinary|Invalid portable'),
    ({'sampledDescriptions': 0}, 'from 1 to'),
    ({'randomDirections': 17}, 'from 0 to'),
    ({'temperature': 0}, 'above 0'),
    ({'temperature': True}, 'above 0'),
    ({'maxNewTokens': 0}, 'from 1 to'),
    ({'negation': 'yes'}, 'true or false'),
    ({'dtype': 'float64'}, 'dtype'),
    ({'strength': 0.6}, 'Unknown describe config'),
    ({'revision': ''}, 'nonempty'),
])
def test_a_request_that_cannot_be_read_is_refused(change, message):
    values = {'modelID': fx.MODEL, 'revision': fx.REVISION, 'instrumentRecord': 'runs/nla/i.json',
              'directions': ['runs/x/a'], **change}
    with pytest.raises(archives.Refusal, match=message):
        describing.DescribeConfig.from_dict(values)


def test_the_native_substrate_is_the_vector_stores():
    assert describing.NATIVE_SUBSTRATE == vector_store.SUBSTRATE


def test_the_random_control_is_a_measured_studys_rule():
    from steerlab_server.experiment import condition_execution
    assert describing.RANDOM_VECTOR_ALGORITHM == condition_execution.RANDOM_VECTOR_ALGORITHM
    for seed_text, dimension, norm in (('a|b|random|0', 32, 3.5), ('other', 5120, 41.25)):
        ours = describing._random_direction(seed_text, dimension, norm)
        theirs = condition_execution._matched_norm_random(seed_text, dimension, norm)
        assert ours == theirs
        assert sum(value * value for value in ours) ** 0.5 == pytest.approx(norm, rel=1e-6)


# --- review, before anything runs ----------------------------------------------------

def test_the_review_states_the_work_and_what_is_held(ready):
    root, library, _model, _document, record, vector = ready
    review = describing.preflight(config_for(record, vector), root)
    assert review['mode'] == 'direct' and review['filesHeld'] is True
    assert review['counts'] == {'directions': 1, 'rowsPerDirection': 4, 'descriptionsPerRow': 3, 'generations': 12}
    assert review['instrument']['readBlock'] == fx.READ_BLOCK
    assert review['instrument']['injectionPosition'] == 3
    assert review['directions'][0]['recordedNormAtReadLayer'] > 0
    assert review['promptTokenCheck'] == 'unavailable'            # no cached tokenizer in a test
    assert any('checked against the base model' in line for line in review['summary'])
    assert review['memoryEstimate']['status'] == 'partial'
    describing.require_files(review)


def test_an_authoring_machine_is_told_the_files_are_elsewhere_and_is_not_refused(ready, monkeypatch):
    root, _library, _model, _document, record, vector = ready
    monkeypatch.setenv('STEERLAB_LENS_LIBRARY_ROOT', '')
    review = describing.preflight(config_for(record, vector), root)
    assert review['filesHeld'] is False and review['files']['library'] is None
    assert any('kept where the instrument runs' in line for line in review['advisories'])
    with pytest.raises(instruments.InstrumentRefusal, match='no lens library'):
        describing.require_files(review)


def test_a_file_that_is_held_but_is_not_the_declared_layout_is_refused_at_review(ready):
    root, library, model, document, _record, vector = ready
    tensors = fx.adapter_tensors(model, rank=4, targets=fx.FIRST['targets'])
    tensors['base_model.model.lm_head.weight'] = tensors[next(iter(tensors))]
    sha, size = fx.place(library, tensors)
    document = json.loads(json.dumps(document))
    document['nla']['files'][0].update(sha256=sha, bytes=size)
    document['nla']['verbalizer']['adapters'][0]['fileSHA256'] = sha
    record = fx.write_record(root, document, 'instruments/extra/instrument.json')
    with pytest.raises(instruments.InstrumentRefusal, match='not a plain low-rank pair'):
        describing.preflight(config_for(record, vector), root)


@pytest.mark.parametrize('changes, message', [
    ({'modelID': 'example/another-base'}, 'trained on example/another-base'),
    ({'modelRevision': 'c' * 40}, 'trained on revision'),
])
def test_an_instrument_for_another_model_or_revision_is_refused(ready, changes, message):
    root, _library, _model, document, _record, vector = ready
    record = fx.write_record(root, {**document, **changes}, 'instruments/other/instrument.json')
    with pytest.raises(describing.DescribeError, match=message):
        describing.preflight(config_for(record, vector), root)


def test_an_unknown_trained_on_revision_proceeds_and_is_said(ready):
    root, _library, _model, document, _record, vector = ready
    record = fx.write_record(root, {**document, 'modelRevision': None}, 'instruments/unknown/instrument.json')
    review = describing.preflight(config_for(record, vector), root)
    assert any('trained-on revision is unknown' in line for line in review['advisories'])


def test_directions_of_another_model_engine_or_layer_are_refused(ready):
    root, _library, _model, _document, record, _vector = ready
    other_model = fx.write_vector(root, 'othermodel', model='example/another-base')
    with pytest.raises(describing.DescribeError, match='extracted on example/another-base'):
        describing.preflight(config_for(record, other_model), root)
    foreign = fx.write_vector(root, 'foreign', substrate='swift-mlx')
    with pytest.raises(describing.DescribeError, match="'swift-mlx' engine") as refusal:
        describing.preflight(config_for(record, foreign), root)
    assert 'Python engine' in refusal.value.repair_action
    zero = fx.write_vector(root, 'feature', zero_layers=(0, 1, fx.READ_BLOCK))
    with pytest.raises(describing.DescribeError, match=f'is zero at block {fx.READ_BLOCK}') as refusal:
        describing.preflight(config_for(record, zero), root)
    assert 'propagated mode' in refusal.value.repair_action
    shallow = fx.write_vector(root, 'shallow', layers=fx.READ_BLOCK)
    with pytest.raises(describing.DescribeError, match='none at the instrument'):
        describing.preflight(config_for(record, shallow), root)
    with pytest.raises(describing.DescribeError, match='missing'):
        describing.preflight(config_for(record, 'runs/none/absent'), root)


def test_a_zero_row_is_refused_at_execution_even_when_the_sidecar_hides_it(ready):
    """The sidecar's norms are a claim; the tensor is the fact."""
    root, _library, model, _document, record, _vector = ready
    zero = fx.write_vector(root, 'feature', zero_layers=(fx.READ_BLOCK,))
    sidecar = root / (zero + '.json')
    document = json.loads(sidecar.read_text())
    document['normsPerLayer'][fx.READ_BLOCK] = 1.0
    sidecar.write_text(json.dumps(document))
    with pytest.raises(describing.DescribeError, match='is zero at block'):
        describing.describe(config_for(record, zero), root=root, model=model, log=lambda *_: None)
    assert not list((root / 'runs').glob('nla-describe-*'))
    # And before the queue, wherever the tensor can be read.
    with pytest.raises(describing.DescribeError, match='is zero at block'):
        describing.preflight(config_for(record, zero), root)


def test_a_held_file_with_other_bytes_is_named_as_that_not_as_a_bad_layout(ready):
    """A plan reads a held file's header on bytes it has only sized. When
    the header is not the declared layout, the file is hashed before the
    refusal is chosen: other bytes have another repair."""
    root, library, model, document, record, vector = ready
    stored = instruments.stored_path(library, document['nla']['files'][0]['sha256'])
    data = stored.read_bytes()
    assert data.count(b'layers.0.self_attn.q_proj.lora_A') == 1
    stored.write_bytes(data.replace(b'layers.0.self_attn.q_proj.lora_A', b'layers.0.self_attn.q_proj.lora_C'))
    for call in (lambda: describing.preflight(config_for(record, vector), root),
                 lambda: describing.describe(config_for(record, vector), root=root, model=model,
                                             log=lambda *_: None)):
        with pytest.raises(instruments.InstrumentRefusal, match='not the declared') as refusal:
            call()
        assert refusal.value.code == 'nlaFileBytesDiffer' and 'Remove that file' in refusal.value.repair_action


def _descriptions(result):
    return [json.loads(line) for line in
            (Path(result['runDirectory']) / 'descriptions.jsonl').read_text().splitlines()]


def test_the_job_reads_each_file_once_before_the_model_loads_and_opens_it_nowhere_else(ready, monkeypatch):
    import safetensors
    import safetensors.torch
    root, _library, model, document, record, vector = ready
    order = []
    real_read, real_load = instruments._read_file, instruments.load_adapter
    monkeypatch.setattr(instruments, '_read_file', lambda *a, **k: order.append('read') or real_read(*a, **k))
    monkeypatch.setattr(instruments, 'load_adapter', lambda *a, **k: order.append('place') or real_load(*a, **k))
    # No path is opened by the tensor library: the tensors come from the bytes.
    monkeypatch.setattr(safetensors, 'safe_open', lambda *a, **k: pytest.fail('a file was opened by path'))
    monkeypatch.setattr(safetensors.torch, 'load_file', lambda *a, **k: pytest.fail('a file was opened by path'))
    report = report_of(describing.describe(config_for(record, vector), root=root, model=model, log=lambda *_: None))
    assert order == ['read', 'read', 'place', 'place']
    assert report['instrument']['filesVerifiedBy'] == 'sha256OfTheBytesTheTensorsWereBuiltFrom'
    assert [row['sha256'] for row in report['instrument']['filesVerified']] == [
        entry['sha256'] for entry in document['nla']['files']]


def test_what_happens_to_a_file_after_it_is_read_cannot_change_what_is_described(ready, monkeypatch):
    """The independent review's case: after the hash, the file's folder is
    moved aside and another valid file is put in its place while the adapter
    is placed on the model, then moved back. No fingerprint of the file sees
    that. The tensors were built from the bytes that were hashed, so the
    descriptions are those of the declared file, and the report is true."""
    import os
    root, library, model, document, record, vector = ready
    config = config_for(record, vector)
    baseline = _descriptions(describing.describe(config, root=root, model=model, log=lambda *_: None))
    for run in (root / 'runs').glob('nla-describe-*'):
        __import__('shutil').rmtree(run)
    import numpy as np
    from safetensors.numpy import load_file, save_file
    stored = instruments.stored_path(library, document['nla']['files'][0]['sha256'])
    declared = load_file(str(stored))
    real = instruments.load_adapter
    swapped = []

    def folder_swapped_meanwhile(source, *args, **kwargs):
        if not swapped:
            aside = stored.parent.with_name('aside')
            os.rename(stored.parent, aside)
            stored.parent.mkdir()
            # Another valid adapter file: every tensor negated.
            save_file({name: -value for name, value in declared.items()}, str(stored))
            swapped.append(aside)
            # What is placed on the model is the declared file's tensors.
            assert sorted(source) == sorted(declared)
            assert all(np.array_equal(source[name].numpy(), declared[name]) for name in declared)
        return real(source, *args, **kwargs)

    monkeypatch.setattr(instruments, 'load_adapter', folder_swapped_meanwhile)
    result = describing.describe(config, root=root, model=model, log=lambda *_: None)
    assert swapped
    rows = _descriptions(result)
    assert [row['raw'] for row in rows] == [row['raw'] for row in baseline]
    assert report_of(result)['instrument']['filesVerified'][0]['sha256'] == document['nla']['files'][0]['sha256']


def test_a_revision_differing_only_in_case_is_the_same_commit(ready):
    root, _library, _model, document, _record, _vector = ready
    record = fx.write_record(root, {**document, 'modelRevision': 'ab' * 20}, 'runs/nla-instruments/case/i.json')
    # All three pins name one commit: the instrument's, the request's, and the vector's.
    vector = fx.write_vector(root, 'cased', revision='aB' * 20)
    review = describing.preflight(config_for(record, vector, revision='AB' * 20), root)
    assert not any('unknown' in line for line in review['advisories'])
    assert review['revisions']['instrumentCheck'] == 'matches'
    assert review['revisions']['directions'] == [{'reference': vector, 'modelID': fx.MODEL,
                                                  'extractionRevision': 'aB' * 20, 'check': 'matches'}]


def test_a_bad_path_in_the_request_has_this_operations_repair():
    with pytest.raises(describing.DescribeError) as refusal:
        describing.DescribeConfig.from_dict({'modelID': fx.MODEL, 'revision': fx.REVISION,
                                             'instrumentRecord': '../i.json', 'directions': ['runs/x/a']})
    assert refusal.value.code == 'nlaDescribeRefused' and 'inside the workspace' in refusal.value.repair_action


def test_the_prompt_is_checked_against_the_base_models_own_tokenizer(ready, monkeypatch):
    root, _library, _model, _document, record, vector = ready
    config = config_for(record, vector)
    monkeypatch.setattr(describing, 'cached_tokenizer', lambda _config: (fx.FakeTokenizer(), None))
    assert describing.preflight(config, root)['promptTokenCheck'] == 'matches'
    drifted = fx.FakeTokenizer(prompt_ids=fx.PROMPT_IDS[:3] + [7] + fx.PROMPT_IDS[4:])
    monkeypatch.setattr(describing, 'cached_tokenizer', lambda _config: (drifted, None))
    with pytest.raises(describing.DescribeError, match='first difference at position 3'):
        describing.preflight(config, root)


def test_the_model_cache_geometry_must_agree_with_the_description(ready, monkeypatch):
    from steerlab_server.experiment import jlens_probe_batch
    root, _library, _model, _document, record, vector = ready
    config = config_for(record, vector)
    monkeypatch.setattr(jlens_probe_batch, 'cached_geometry', lambda *_: {
        'hiddenSize': fx.HIDDEN, 'layers': fx.LAYERS, 'checkpointBytes': 8 * 1024**3, 'storedDtype': 'bfloat16'})
    memory = describing.preflight(config, root)['memoryEstimate']
    on_disk = sum(entry['bytes'] for entry in _document['nla']['files'])
    # bfloat16 weights read as float32. The adapters count by their tensors'
    # elements at the run precision, not by their files' length.
    assert memory['weightBytes'] == 16 * 1024**3 and memory['adapterFileBytes'] == on_disk
    assert memory['certainBytes'] == 16 * 1024**3 + memory['adapterDeviceBytes']
    assert 0 < memory['adapterDeviceBytes'] < on_disk            # float32 tensors, and no header
    assert 'adapters' in memory['certainName']
    monkeypatch.setattr(jlens_probe_batch, 'cached_geometry', lambda *_: {'hiddenSize': 64, 'layers': fx.LAYERS})
    with pytest.raises(describing.DescribeError, match='hidden size 64'):
        describing.preflight(config, root)
    monkeypatch.setattr(jlens_probe_batch, 'cached_geometry', lambda *_: {'hiddenSize': fx.HIDDEN, 'layers': 6})
    with pytest.raises(describing.DescribeError, match='has 6'):
        describing.preflight(config, root)


# --- the run -------------------------------------------------------------------------

def test_a_run_writes_every_description_beside_its_controls(ready):
    root, _library, model, document, record, vector = ready
    second = fx.write_vector(root, 'candor', seed=9)
    config = config_for(record, [vector, second])
    result = describing.describe(config, root=root, model=model, log=lambda *_: None)
    rows, report = rows_of(result), report_of(result)
    run = Path(result['runDirectory'])
    assert run.parent == root / 'runs' and run.name.startswith('nla-describe-example-tiny-base-')
    assert (run / 'COMPLETED').read_text() == 'nla-describe\n'
    assert sorted(p.name for p in run.iterdir()) == ['COMPLETED', 'config.json', 'descriptions.jsonl',
                                                     'report.json']
    stamp = json.loads((run / 'config.json').read_text())
    assert stamp['runId'] == run.name and stamp['runType'] == 'nla-describe' and stamp['appVersion']
    assert stamp['modelID'] == fx.MODEL and stamp['seedPolicy'] == 'derivedSHA256' and stamp['pythonEnvironment']
    assert not [p for p in (root / 'runs').iterdir() if p.name.startswith('.nla-describe-')]   # no staging left

    # 2 directions x (direction, negation, 2 random) x (1 greedy + 2 sampled)
    assert len(rows) == result['descriptions'] == config.generations == 24
    per_direction = [row for row in rows if row['direction'] == vector]
    assert [(row['role'], row['randomIndex'], row['sample'], row['sampling']) for row in per_direction] == [
        (role, index, sample, 'greedy' if sample == 0 else 'sampled')
        for role, index in (('direction', None), ('negation', None), ('random', 0), ('random', 1))
        for sample in range(3)]
    greedy = [row for row in rows if row['sampling'] == 'greedy']
    assert all(row['seed'] is None and row['temperature'] == 0.0 for row in greedy)
    sampled = [row for row in rows if row['sampling'] == 'sampled']
    assert all(isinstance(row['seed'], int) and row['temperature'] == 0.7 for row in sampled)
    assert len({row['seed'] for row in sampled}) == len(sampled)       # every sampled description has its own seed
    # No marks are declared, so the description is the text; an output that
    # stopped at once is empty, and is kept and counted as unparsed.
    assert all(row['description'] == (row['raw'].strip() or None) for row in rows)
    assert any(row['raw'] for row in rows)
    assert all(row['tokenCount'] <= 6 for row in rows)

    assert report['mode'] == 'direct' and report['evidenceTier'] == 'exploratory'
    assert report['config'] == config.to_dict()
    assert report['instrument']['description'] == instruments.parse(document).to_dict()
    assert report['instrument']['adaptedLinearLayers'] == 16
    assert [entry['sha256'] for entry in report['instrument']['filesVerified']] == [
        entry['sha256'] for entry in document['nla']['files']]
    assert [entry['reference'] for entry in report['directions']] == [vector, second]
    assert all(len(entry['tensorSHA256']) == 64 and entry['normAtReadLayer'] > 0 for entry in report['directions'])
    assert report['controls'] == {**report['controls'], 'negation': True, 'randomDirections': 2,
                                  'randomAlgorithm': 'gaussian-isotropic-v1'}
    assert report['sampling']['topP'] == 1.0 and report['sampling']['topK'] == 0
    assert report['sampling']['generationSettings'] == 'libraryDefaults'
    assert report['sampling']['stopTokenIDs'] == [fx.EOS]
    # A random row names the text its direction was drawn from; the others have none.
    assert all((row['randomSeedText'] is not None) == (row['role'] == 'random') for row in rows)
    assert rows[6]['randomSeedText'] == f"{report['identitySHA256']}|{vector}|random|0"
    assert report['interventionScope']['path'] == 'normMatchedTokenAddition'
    assert report['interventionScope']['layers'] == [fx.INJECTION_BLOCK]
    assert report['interventionScope']['detail']['position'] == 3
    assert report['reconstruction']['status'] == 'notComputed'
    assert report['counts'] == {'descriptions': 24, 'unparsed': sum(row['description'] is None for row in rows),
                                'truncated': result['truncated']}
    assert report['limitations'] == describing.limitations(True, 2)
    assert report['reviewedInputs']['status'] == 'notCompared'      # a direct call has no reviewed plan


def test_the_same_request_writes_the_same_descriptions_and_a_new_seed_draws_new_samples(ready):
    root, _library, model, _document, record, vector = ready
    quiet = dict(root=root, model=model, log=lambda *_: None)
    first = rows_of(describing.describe(config_for(record, vector), **quiet))
    again = rows_of(describing.describe(config_for(record, vector), **quiet))
    assert first == again
    other = rows_of(describing.describe(config_for(record, vector, seed=1), **quiet))
    assert [row['seed'] for row in other if row['seed'] is not None] != [
        row['seed'] for row in first if row['seed'] is not None]
    # Greedy descriptions of the direction itself do not depend on the seed.
    pick = lambda rows: [row['raw'] for row in rows if row['role'] in ('direction', 'negation') and row['sample'] == 0]
    assert pick(other) == pick(first)


def test_what_the_verbalizer_reads_is_the_vectors_row_at_the_read_site(ready, monkeypatch):
    """The direction is the artifact's row at the instrument's read block,
    added at the injection block; the negation is its opposite; a random
    direction is drawn by the stamped rule at the same norm."""
    from steerlab_server.experiment.condition_execution import _matched_norm_random
    root, _library, model, _document, record, vector = ready
    seen = []

    def spy(_model, instrument, described, **kwargs):
        seen.append((instrument.injectionBlock, instrument.injectionPosition, torch.as_tensor(described).clone(),
                     kwargs['temperature'], kwargs['seed']))
        return [5, 6], None

    monkeypatch.setattr(describing, '_generate', spy)
    config = config_for(record, vector, sampledDescriptions=1, randomDirections=1)
    describing.describe(config, root=root, model=model, log=lambda *_: None)
    vectors, _sidecar = vector_store.load(str((root / vector).parent), Path(vector).name)
    row = torch.tensor(vectors.per_layer[fx.READ_BLOCK])
    assert len(seen) == 6 and {(block, position) for block, position, *_ in seen} == {(fx.INJECTION_BLOCK, 3)}
    assert torch.equal(seen[0][2], row) and torch.equal(seen[2][2], -row)
    assert not torch.equal(row, torch.tensor(vectors.per_layer[fx.INJECTION_BLOCK]))    # not the injection block's row
    _instrument, _record_sha, description_sha = instruments.read_record(root, record)
    identity = describing._identity(config, description_sha)
    expected = torch.tensor(_matched_norm_random(f'{identity}|{vector}|random|0', fx.HIDDEN, float(row.norm())))
    assert torch.allclose(seen[4][2], expected)
    assert torch.linalg.vector_norm(seen[4][2]).item() == pytest.approx(row.norm().item(), rel=1e-5)
    assert [temperature for *_, temperature, _seed in seen] == [0.0, 0.7] * 3
    assert [seed is None for *_, seed in seen] == [True, False] * 3


def test_the_run_leaves_the_base_model_as_it_was(ready):
    root, _library, model, _document, record, vector = ready
    ids = torch.tensor([fx.PROMPT_IDS])
    with torch.no_grad():
        before = model.model(input_ids=ids).logits
    describing.describe(config_for(record, vector), root=root, model=model, log=lambda *_: None)
    with torch.no_grad():
        assert torch.equal(model.model(input_ids=ids).logits, before)
    assert model.hooked.interventions == []


def test_the_adapters_and_the_direction_both_reach_what_is_written(ready):
    """Scores, not tokens: a tiny random model can choose the same tokens
    whatever it read."""
    from steerlab_server.steering.token_addition import NormMatchedTokenAddition
    root, library, model, _document, record, vector = ready
    instrument, *_ = instruments.read_record(root, record)
    blocks = list(model.hooked.layers)
    adapters = [instruments.load_adapter(instruments.stored_path(library, adapter.fileSHA256), adapter, blocks,
                                         layer_count=fx.LAYERS) for adapter in instrument.adapters]
    vectors, _ = vector_store.load(str((root / vector).parent), Path(vector).name)
    row = torch.tensor(vectors.per_layer[fx.READ_BLOCK])
    ids = torch.tensor([fx.PROMPT_IDS])

    def last_logits(direction, with_adapters):
        edits = [] if direction is None else [NormMatchedTokenAddition(
            direction, layer=instrument.injectionBlock, position=instrument.injectionPosition,
            prompt_length=len(fx.PROMPT_IDS))]
        with model.hooked.session(edits), torch.no_grad():
            if with_adapters:
                with instruments.attached(adapters):
                    return model.model(input_ids=ids).logits[0, -1]
            return model.model(input_ids=ids).logits[0, -1]

    verbalized = last_logits(row, True)
    assert not torch.allclose(verbalized, last_logits(row, False), atol=1e-4)     # the adapters matter
    assert not torch.allclose(verbalized, last_logits(-row, True), atol=1e-4)     # the direction's sign matters
    assert not torch.allclose(verbalized, last_logits(None, True), atol=1e-4)     # the addition matters


def test_the_base_models_own_generation_settings_do_not_reach_a_description(ready, monkeypatch):
    """A checkpoint can ship a repetition penalty or a probability cut.
    `generate` applies whatever it is not told to override, to greedy and
    sampled decoding alike."""
    root, _library, model, _document, record, vector = ready
    quiet = dict(root=root, model=model, log=lambda *_: None)
    plain = rows_of(describing.describe(config_for(record, vector), **quiet))
    settings = model.model.generation_config
    settings.repetition_penalty, settings.no_repeat_ngram_size, settings.min_p = 5.0, 1, 0.9
    result = describing.describe(config_for(record, vector), **quiet)
    assert rows_of(result) == plain
    # The settings are the model's again afterwards, and the report says what was set aside.
    assert model.model.generation_config is settings and settings.repetition_penalty == 5.0
    aside = report_of(result)['sampling']['baseModelGenerationSettingsNotApplied']
    assert aside['repetition_penalty'] == 5.0 and aside['min_p'] == 0.9
    # The control for this test: applied, those settings do change what is written.
    from contextlib import nullcontext
    monkeypatch.setattr(describing, '_library_default_generation', lambda _model: nullcontext())
    inherited = rows_of(describing.describe(config_for(record, vector), **quiet))
    assert [row['raw'] for row in inherited] != [row['raw'] for row in plain]


@pytest.mark.parametrize('source', ['instrument', 'baseModel'])
def test_a_declared_stop_token_and_the_base_models_own_end_tokens_end_a_description(ready, source):
    root, _library, model, document, record, vector = ready
    quiet = dict(root=root, model=model, log=lambda *_: None)
    first = rows_of(describing.describe(config_for(record, vector), **quiet))[0]
    assert first['tokenCount'] == 6 and first['truncated']
    stop = int(first['raw'].split()[2][1:])                    # the third token the greedy description wrote
    if source == 'instrument':
        document = json.loads(json.dumps(document))
        document['nla']['verbalizer']['stopTokenIDs'] = [stop]
        record = fx.write_record(root, document, 'instruments/stops/instrument.json')
    else:
        model.model.generation_config.eos_token_id = [fx.EOS, stop]
    result = describing.describe(config_for(record, vector), **quiet)
    stopped = rows_of(result)[0]
    assert stopped['raw'].split() == first['raw'].split()[:3] and not stopped['truncated']
    assert report_of(result)['sampling']['stopTokenIDs'] == [fx.EOS, stop]


def test_a_description_between_the_declared_marks_is_parsed(ready):
    root, _library, model, document, record, vector = ready
    quiet = dict(root=root, model=model, log=lambda *_: None)
    words = rows_of(describing.describe(config_for(record, vector), **quiet))[0]['raw'].split()
    assert len(set(words[:3])) == 3
    document = json.loads(json.dumps(document))
    document['nla']['verbalizer']['explanation'] = {'open': words[0], 'close': words[2]}
    record = fx.write_record(root, document, 'instruments/parsed/instrument.json')
    row = rows_of(describing.describe(config_for(record, vector), **quiet))[0]
    assert row['description'] == words[1] and row['raw'].split() == words


def test_a_prompt_that_does_not_fit_the_context_window_is_this_operations_refusal(ready):
    root, _library, model, _document, record, vector = ready
    model.context_window = 8
    with pytest.raises(describing.DescribeError, match='context window') as refusal:
        describing.describe(config_for(record, vector), root=root, model=model, log=lambda *_: None)
    assert refusal.value.repair_action == 'Lower maxNewTokens.'


def test_outputs_without_the_declared_marks_are_kept_and_counted(ready):
    root, _library, model, document, _record, vector = ready
    document = json.loads(json.dumps(document))
    document['nla']['verbalizer']['explanation'] = {'open': '<explanation>', 'close': '</explanation>'}
    record = fx.write_record(root, document, 'instruments/marked/instrument.json')
    result = describing.describe(config_for(record, vector), root=root, model=model, log=lambda *_: None)
    rows = rows_of(result)
    assert result['unparsed'] == len(rows) == 12
    assert all(row['description'] is None for row in rows) and any(row['raw'] for row in rows)
    assert report_of(result)['counts']['unparsed'] == 12


def test_a_description_that_reaches_the_limit_is_marked_truncated(ready):
    root, _library, model, _document, record, vector = ready
    result = describing.describe(config_for(record, vector, maxNewTokens=2), root=root, model=model,
                                 log=lambda *_: None)
    rows = rows_of(result)
    assert all(row['tokenCount'] <= 2 for row in rows)
    assert result['truncated'] == sum(row['truncated'] for row in rows) > 0
    assert all(row['tokenCount'] == 2 for row in rows if row['truncated'])


def test_an_interrupted_run_publishes_nothing(ready, monkeypatch):
    root, _library, model, _document, record, vector = ready
    real, calls = describing._generate, []

    def failing(*args, **kwargs):
        calls.append(1)
        if len(calls) == 4:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(describing, '_generate', failing)
    with pytest.raises(KeyboardInterrupt):
        describing.describe(config_for(record, vector), root=root, model=model, log=lambda *_: None)
    assert not [p for p in (root / 'runs').iterdir() if 'nla-describe' in p.name]
    assert model.hooked.interventions == []
    ids = torch.tensor([fx.PROMPT_IDS])
    fresh = fx.tiny_model()
    with torch.no_grad():
        assert torch.equal(model.model(input_ids=ids).logits, fresh.model(input_ids=ids).logits)   # adapters removed


def test_an_interruption_while_publishing_leaves_no_run_and_no_staging(ready, monkeypatch):
    root, _library, model, _document, record, vector = ready

    def interrupted(source, target):
        assert (source / 'report.json').is_file() and source.name == target.name
        raise KeyboardInterrupt

    monkeypatch.setattr(archives, 'publish_directory', interrupted)
    with pytest.raises(KeyboardInterrupt):
        describing.describe(config_for(record, vector), root=root, model=model, log=lambda *_: None)
    assert [p.name for p in (root / 'runs').iterdir() if 'nla-describe' in p.name] == []


def test_a_drifted_tokenizer_at_load_stops_before_any_description(ready, monkeypatch):
    root, _library, _model, _document, record, vector = ready
    drifted = fx.tiny_model(tokenizer=fx.FakeTokenizer(prompt_ids=[9] + fx.PROMPT_IDS))
    called = []
    monkeypatch.setattr(describing, '_generate', lambda *a, **k: called.append(1))
    with pytest.raises(describing.DescribeError, match='does not render the verbalizer prompt'):
        describing.describe(config_for(record, vector), root=root, model=drifted, log=lambda *_: None)
    assert not called and not list((root / 'runs').glob('nla-describe-*'))


def test_a_model_of_another_shape_is_refused_after_loading(ready):
    root, _library, model, _document, record, vector = ready
    model.hidden_size = 48
    with pytest.raises(describing.DescribeError, match='of width 48'):
        describing.describe(config_for(record, vector), root=root, model=model, log=lambda *_: None)


def test_changed_file_bytes_stop_the_run_before_the_model_loads(ready, monkeypatch):
    from steerlab_server.steering import model_loader
    root, library, _model, document, record, vector = ready
    stored = instruments.stored_path(library, document['nla']['files'][1]['sha256'])
    data = bytearray(stored.read_bytes())
    data[-1] ^= 0xFF
    stored.write_bytes(bytes(data))
    monkeypatch.setattr(model_loader, 'load', lambda *a, **k: pytest.fail('the model must not load'))
    with pytest.raises(instruments.InstrumentRefusal, match='not the declared'):
        describing.describe(config_for(record, vector), root=root, log=lambda *_: None)


def test_a_generation_whose_hook_never_fired_is_an_error_not_a_description(ready, monkeypatch):
    from steerlab_server.steering import token_addition
    root, _library, model, _document, record, vector = ready
    monkeypatch.setattr(token_addition.NormMatchedTokenAddition, 'apply', lambda self, h, layer, offset: h)
    with pytest.raises(RuntimeError, match='added in 0 passes'):
        describing.describe(config_for(record, vector), root=root, model=model, log=lambda *_: None)
    assert not list((root / 'runs').glob('nla-describe-*'))


def test_the_pinned_model_is_loaded_when_none_is_given(ready, monkeypatch):
    from steerlab_server.steering import model_loader
    root, _library, model, _document, record, vector = ready
    asked = []
    monkeypatch.setattr(model_loader, 'load', lambda *a, **k: asked.append((a, k)) or model)
    describing.describe(config_for(record, vector), root=root, log=lambda *_: None)
    assert asked == [((fx.MODEL, fx.REVISION), {'dtype': 'float32', 'device': None})]


# --- as a managed operation -----------------------------------------------------------

def _request(record, vector, **overrides):
    return {'operation': describing.OPERATION,
            'parameters': {'config': config_for(record, vector, **overrides).to_dict()}}


def test_the_request_carries_the_record_and_the_vector_and_never_the_tensor_files(ready):
    root, library, _model, document, record, vector = ready
    request = _request(record, vector)
    assert managed_methods.validate(describing.OPERATION, request['parameters']['config'], root) is not None
    plan = managed_inputs.plan(request, root)
    listed = sorted(entry['path'] for entry in plan['files'])
    assert listed == sorted([record, vector + '.json', vector + '.safetensors'])
    # The description is bound into the plan: changing it changes the plan.
    before = plan['planSHA256']
    changed = json.loads(json.dumps(document))
    changed['nla']['readSite']['block'] = fx.READ_BLOCK + 1
    fx.write_record(root, changed, record)
    assert managed_inputs.plan(request, root)['planSHA256'] != before


def test_interview_draft_and_publish(ready):
    root, _library, _model, _document, record, vector = ready
    interview = method_authoring.interview(describing.OPERATION)
    assert {field['id'] for field in interview['fields']} == set(describing.DescribeConfig.__dataclass_fields__)
    answers = dict(purpose='What is this direction about?', claim='A lead for a later intervention study',
                   controls='Negation and random directions', selection='Chosen before reading descriptions',
                   fields={'modelID': fx.MODEL, 'revision': fx.REVISION, 'instrumentRecord': record,
                           'directions': vector, 'dtype': 'float32'}, advanced={})
    draft = method_authoring.draft(describing.OPERATION, answers, root)
    config = draft['request']['parameters']['config']
    assert config['randomDirections'] == 3 and config['sampledDescriptions'] == 4 and config['negation'] is True
    assert config['temperature'] == 0.7 and config['maxNewTokens'] == 384 and config['seed'] == 0
    assert draft['operationReview']['counts']['generations'] == 25
    # The app and both command lines show these owner sentences as written.
    shown = draft['operationReview']['summary']
    assert any(line.startswith('Model checks:') for line in shown) and any(line.startswith('Files:') for line in shown)
    assert draft['operationReview']['controlsGuidance'] == describing.limitations(True, 3)[1]
    published = method_authoring.publish(describing.OPERATION, answers, root, 'requests/describe-1',
                                         draft['planSHA256'])
    assert json.loads(Path(published['requestFile']).read_text()) == draft['request']


@pytest.fixture
def engine(ready, monkeypatch):
    root = ready[0]
    monkeypatch.setenv('STEERLAB_METADATA_ROOT', str(root / '.steerlab'))
    monkeypatch.setenv('STEERLAB_SERVER_ROLE', 'workstation')
    monkeypatch.setenv('STEERLAB_EXECUTOR', 'local')
    from steerlab_server.api.profile import ServerProfile
    return ready, ServerProfile.from_env()


def test_the_engines_plan_refuses_files_it_does_not_hold_and_says_where_to_put_them(engine):
    from steerlab_server.api import scientific_execution
    (root, library, _model, document, record, vector), profile = engine
    plan = scientific_execution.plan(_request(record, vector), profile)
    assert plan['compute'] == 'gpu' and plan['operationReview']['filesHeld'] is True
    sha = document['nla']['files'][0]['sha256']
    instruments.stored_path(library, sha).unlink()
    with pytest.raises(instruments.InstrumentRefusal, match='does not hold 1 of') as refusal:
        scientific_execution.plan(_request(record, vector), profile)
    assert refusal.value.code == 'nlaFilesNotHeld'
    assert f'nla/{sha}/tensors.safetensors' in refusal.value.repair_action


def test_the_plan_names_its_own_certain_memory_when_a_gpu_cannot_hold_it(engine, monkeypatch):
    from steerlab_server.api import scientific_execution
    from steerlab_server.experiment import jlens_probe_batch
    (root, _library, _model, _document, record, vector), profile = engine
    monkeypatch.setenv('STEERLAB_SERVER_ROLE', 'controller')
    monkeypatch.setenv('STEERLAB_EXECUTOR', 'slurm')
    monkeypatch.setenv('STEERLAB_SLURM_GRES', 'gpu:L4:1')
    monkeypatch.setenv('STEERLAB_SLURM_GPU_TYPES', 'A100,L4')
    monkeypatch.setenv('STEERLAB_SLURM_GPU_VRAM', 'A100:80,L4:24')
    monkeypatch.setenv('STEERLAB_SLURM_WALLTIME', '24:00:00')
    profile = replace(profile, executor='slurm')
    monkeypatch.setattr(jlens_probe_batch, 'cached_geometry', lambda *_: {
        'hiddenSize': fx.HIDDEN, 'layers': fx.LAYERS, 'checkpointBytes': 30 * 1024**3, 'storedDtype': 'bfloat16'})
    with pytest.raises(scientific_execution.ScientificRefusal,
                       match="less than the weights and the instrument's adapters alone") as refusal:
        scientific_execution.plan(_request(record, vector), profile)
    assert 'gpuType A100' in refusal.value.repair_action and 'Jacobians' not in refusal.value.repair_action
    assert 'arm fewer layers' not in refusal.value.repair_action
    fits = scientific_execution.plan(_request(record, vector, dtype='bfloat16'), profile, gpu_type='A100')
    assert fits['memoryFit'] == 'certainPartFits'


def test_a_refusal_on_the_job_keeps_its_repair_in_the_job_record(engine, monkeypatch):
    """A file's bytes can only be checked on the job, so that refusal is
    always read from the job record."""
    from steerlab_server.api import scientific_execution
    from steerlab_server.steering import model_loader
    (root, library, _model, document, record, vector), profile = engine
    monkeypatch.setattr(model_loader, 'load', lambda *a, **k: pytest.fail('the model must not load'))
    plan = scientific_execution.plan(_request(record, vector), profile)
    stored = instruments.stored_path(library, document['nla']['files'][0]['sha256'])
    data = bytearray(stored.read_bytes())
    data[-1] ^= 0xFF
    stored.write_bytes(bytes(data))
    packet = root / 'packet.json'
    packet.write_text(json.dumps(plan))
    result_file = root / 'result.json'
    assert scientific_execution.execute_packet(packet, 'describe-job', result_file) != 0
    error = json.loads(result_file.read_text())['error']
    assert 'not the declared' in error and 'Remove that file from the engine' in error


def test_the_queued_job_runs_the_real_owner(engine, monkeypatch):
    from steerlab_server.api import scientific_execution
    from steerlab_server.steering import model_loader
    (root, _library, model, _document, record, vector), profile = engine
    monkeypatch.setattr(model_loader, 'load', lambda *a, **k: model)
    plan = scientific_execution.plan(_request(record, vector), profile)
    packet = root / 'packet.json'
    packet.write_text(json.dumps(plan))
    result_file = root / 'result.json'
    assert scientific_execution.execute_packet(packet, 'describe-job', result_file) == 0
    result = json.loads(result_file.read_text())['result']
    assert result['descriptions'] == 12 and Path(result['runDirectory']).is_dir()


# --- the inputs a job used are the inputs its plan reviewed (review finding NLA-1) ----

def _after_the_hash(monkeypatch, change):
    """Run ``change(path)`` on an adapter file the moment its hash is done."""
    import hashlib
    real = hashlib.file_digest
    seen = []

    def hashed_then_changed(stream, name):
        value = real(stream, name)
        if not seen:
            seen.append(stream.name)
            change(Path(stream.name))
        return value

    monkeypatch.setattr(instruments.hashlib, 'file_digest', hashed_then_changed)
    return seen


def _replaced(path):
    import os
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01
    other = path.with_name('other')
    other.write_bytes(bytes(data))
    os.replace(other, path)


def _rewritten(path):
    with open(path, 'r+b') as stream:
        stream.seek(-1, 2)
        last = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([last[0] ^ 0x01]))


@pytest.mark.parametrize('change', [_replaced, _rewritten])
def test_the_plans_hash_of_a_file_is_of_the_file_it_fingerprinted(ready, monkeypatch, change):
    """Where a plan hashes a held file, the fingerprint is taken before the
    hash, so a file put in its place, or written in place, as the hash ends
    is not checked against itself."""
    _root, _library, _model, document, _record, _vector = ready
    instrument = instruments.parse(document)
    seen = _after_the_hash(monkeypatch, change)
    with pytest.raises(instruments.InstrumentRefusal, match='changed on the engine') as refusal:
        instruments.verified(instrument, document['nla']['files'][0]['sha256'])
    assert seen and refusal.value.code == 'nlaFileBytesDiffer'


def test_a_job_refuses_a_held_file_with_other_bytes_or_another_length(ready):
    root, library, model, document, record, vector = ready
    stored = instruments.stored_path(library, document['nla']['files'][0]['sha256'])
    original = stored.read_bytes()
    _rewritten(stored)
    with pytest.raises(instruments.InstrumentRefusal, match='has SHA-256 .* not the declared') as refusal:
        describing.describe(config_for(record, vector), root=root, model=model, log=lambda *_: None)
    assert refusal.value.code == 'nlaFileBytesDiffer'
    # A file that grew after the plan sized it is not read through.
    stored.write_bytes(original)
    instrument = instruments.parse(document)
    real = instruments.holdings
    instruments_holdings = lambda *a, **k: real(*a, **k)       # noqa: E731 - sized before the file grows
    held = instruments_holdings(instrument, roles=instruments.ROLES)
    stored.write_bytes(original + b'more')
    import unittest.mock
    with unittest.mock.patch.object(instruments, 'holdings', lambda *a, **k: held):
        with pytest.raises(instruments.InstrumentRefusal, match='is not the declared .* bytes long') as refusal:
            instruments.read_verified(instrument, document['nla']['files'][0]['sha256'])
    assert refusal.value.code == 'nlaFileBytesDiffer'
    assert not list((root / 'runs').glob('nla-describe-*'))
    # One byte more than was asked for is the most that is read of it.
    assert len(instruments._read_file(stored, 10)) == 11


def test_a_file_the_engine_cannot_read_is_said_to_be_unreadable_not_changed(ready, monkeypatch):
    """The independent review's case: a file another account placed, which
    the engine can see and cannot open. Being told it changed, with a repair
    of trying again, could never work."""
    import os
    root, library, model, document, record, vector = ready
    stored = instruments.stored_path(library, document['nla']['files'][0]['sha256'])
    instrument = instruments.parse(document)
    real_open = os.open

    def denied(path, *args, **kwargs):
        if str(path) == str(stored):
            raise PermissionError(13, 'Permission denied')
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(instruments.os, 'open', denied)
        with pytest.raises(instruments.InstrumentRefusal, match='cannot read it .Permission denied.') as refusal:
            describing.describe(config_for(record, vector), root=root, model=model, log=lambda *_: None)
    assert refusal.value.code == 'nlaFileUnreadable' and 'account can read' in refusal.value.repair_action
    assert not list((root / 'runs').glob('nla-describe-*'))
    # The same answer where a plan hashes the file.
    real_builtin = open

    def denied_too(path, *args, **kwargs):
        if str(path) == str(stored):
            raise PermissionError(13, 'Permission denied')
        return real_builtin(path, *args, **kwargs)

    monkeypatch.setattr('builtins.open', denied_too)
    with pytest.raises(instruments.InstrumentRefusal, match='cannot read it') as refusal:
        instruments.verified(instrument, document['nla']['files'][0]['sha256'])
    assert refusal.value.code == 'nlaFileUnreadable'


def test_the_read_follows_no_link_and_reads_only_an_ordinary_file(ready, monkeypatch):
    _root, library, _model, document, _record, _vector = ready
    sha = document['nla']['files'][0]['sha256']
    instrument = instruments.parse(document)
    stored = instruments.stored_path(library, sha)
    kept = stored.with_name('kept')
    stored.rename(kept)
    stored.symlink_to(kept)
    # The library's own path check refuses a link first. Past it, the read
    # still follows none: the file is opened without following links.
    monkeypatch.setattr(instruments, 'stored_path', lambda *_: stored)
    monkeypatch.setattr(instruments, 'holdings', lambda *a, **k: {
        'library': str(library), 'files': [{'sha256': sha, 'held': True, 'bytes': kept.stat().st_size,
                                            'path': 'adapter_0/adapter_model.safetensors'}]})
    with pytest.raises(instruments.InstrumentRefusal, match='cannot read it') as refusal:
        instruments.read_verified(instrument, sha)
    assert refusal.value.code == 'nlaFileUnreadable'
    import os
    open_before = len(os.listdir('/dev/fd'))
    with pytest.raises(OSError, match='not an ordinary file'):
        instruments._read_file(stored.parent, 10)                    # a folder is not read
    pipe = stored.with_name('pipe')
    os.mkfifo(pipe)
    with pytest.raises(OSError, match='not an ordinary file'):
        instruments._read_file(pipe, 10)                             # a pipe is not waited on
    assert len(os.listdir('/dev/fd')) == open_before                 # and nothing is left open


def test_the_tensors_a_job_places_are_the_files_own(ready):
    import numpy as np
    from safetensors.numpy import load_file
    _root, library, _model, document, _record, _vector = ready
    sha = document['nla']['files'][0]['sha256']
    tensors = instruments.read_verified(instruments.parse(document), sha)
    on_disk = load_file(str(instruments.stored_path(library, sha)))
    assert sorted(tensors) == sorted(on_disk)
    assert all(np.array_equal(tensors[name].numpy(), on_disk[name]) for name in on_disk)


def test_each_workspace_input_is_read_once_and_its_reported_hash_is_of_those_bytes(ready, monkeypatch):
    """Each vector file is removed the moment it has been read. The run
    still completes, so nothing is read a second time, and the hashes it
    reports are of the bytes that one read returned."""
    import hashlib
    root, _library, model, _document, record, vector = ready
    expected = {suffix: hashlib.sha256((root / (vector + suffix)).read_bytes()).hexdigest()
                for suffix in ('.json', '.safetensors')}
    reads = []
    real = describing._read_once

    def read_then_removed(root_, relative, reference):
        value = real(root_, relative, reference)
        reads.append(relative)
        (Path(root_) / relative).unlink()
        return value

    monkeypatch.setattr(describing, '_read_once', read_then_removed)
    report = report_of(describing.describe(config_for(record, vector), root=root, model=model, log=lambda *_: None))
    assert sorted(reads) == [vector + '.json', vector + '.safetensors']
    facts = report['directions'][0]
    assert facts['tensorSHA256'] == expected['.safetensors'] and facts['sidecarSHA256'] == expected['.json']


def test_a_vector_loaded_from_its_bytes_is_the_vector_loaded_from_its_files(ready):
    from steerlab_server.steering import vector_store
    root, _library, _model, _document, _record, vector = ready
    path = root / vector
    from_files, sidecar_a = vector_store.load(str(path.parent), path.name)
    from_bytes, sidecar_b = vector_store.load_bytes((root / (vector + '.safetensors')).read_bytes(),
                                                    (root / (vector + '.json')).read_bytes(), artifact=vector)
    assert from_bytes.per_layer == from_files.per_layer and sidecar_a == sidecar_b
    with pytest.raises((ValueError, FileNotFoundError), match='missing layer_'):
        vector_store.load_bytes((root / (vector + '.safetensors')).read_bytes(),
                                json.dumps({**json.loads((root / (vector + '.json')).read_text()),
                                            'layerCount': fx.LAYERS + 1}).encode(), artifact=vector)


def _negate_read_row(root, vector):
    from safetensors.numpy import load_file, save_file
    path = root / (vector + '.safetensors')
    tensors = load_file(str(path))
    key = f'layer_{fx.READ_BLOCK}'
    tensors[key] = -tensors[key]
    save_file(tensors, str(path))


def _rename_concept(root, vector):
    path = root / (vector + '.json')
    document = json.loads(path.read_text())
    document['concept'] = 'another name'
    path.write_text(json.dumps(document))


def _respace_record(root, record):
    path = root / record
    path.write_text(json.dumps(json.loads(path.read_text()), indent=4))


@pytest.mark.parametrize('change, named', [
    (lambda root, record, vector: _negate_read_row(root, vector), '.safetensors'),
    (lambda root, record, vector: _rename_concept(root, vector), '.json'),
    (lambda root, record, vector: _respace_record(root, record), 'the instrument description file'),
])
def test_an_input_changed_after_the_queue_checked_it_is_refused_before_anything_is_described(
        engine, monkeypatch, change, named):
    """The second forced change of the review. The worker has compared the
    queued inputs with the plan, and a file changes before the owner opens
    it. The owner is handed the plan's own review, so it refuses: nothing is
    described and no run is published under a plan that named other bytes."""
    from steerlab_server.api import scientific_execution
    from steerlab_server.steering import model_loader
    (root, _library, _model, _document, record, vector), profile = engine
    monkeypatch.setattr(model_loader, 'load', lambda *a, **k: pytest.fail('the model must not load'))
    plan = scientific_execution.plan(_request(record, vector), profile)
    packet = root / 'packet.json'
    packet.write_text(json.dumps(plan))
    real = managed_methods.execute

    def changed_just_before(*args, **kwargs):
        change(root, record, vector)
        return real(*args, **kwargs)

    monkeypatch.setattr(managed_methods, 'execute', changed_just_before)
    result_file = root / 'result.json'
    assert scientific_execution.execute_packet(packet, 'describe-job', result_file) != 0
    error = json.loads(result_file.read_text())['error']
    assert 'not the ones the reviewed plan named' in error and named in error
    assert 'Review a fresh plan' in error
    assert not list((root / 'runs').glob('nla-describe-*'))


def test_a_queued_job_reports_that_its_inputs_are_the_reviewed_ones(engine, monkeypatch):
    from steerlab_server.api import scientific_execution
    from steerlab_server.steering import model_loader
    (root, _library, model, _document, record, vector), profile = engine
    monkeypatch.setattr(model_loader, 'load', lambda *a, **k: model)
    plan = scientific_execution.plan(_request(record, vector), profile)
    planned = plan['operationReview']['directions'][0]
    assert len(planned['tensorSHA256']) == 64 and len(planned['sidecarSHA256']) == 64
    packet = root / 'packet.json'
    packet.write_text(json.dumps(plan))
    result_file = root / 'result.json'
    assert scientific_execution.execute_packet(packet, 'describe-job', result_file) == 0
    report = json.loads(Path(json.loads(result_file.read_text())['result']['reportPath']).read_text())
    assert report['reviewedInputs']['status'] == 'matchReviewedPlan'
    assert vector + '.safetensors' in report['reviewedInputs']['compared']
    assert report['directions'][0]['tensorSHA256'] == planned['tensorSHA256']
    assert report['directions'][0]['sidecarSHA256'] == planned['sidecarSHA256']


def test_a_queued_job_with_no_review_to_compare_with_is_refused_not_left_uncompared(engine, monkeypatch):
    """A packet whose plan carries no operation review, with a plan hash
    that is consistent with that. The worker hands the owner an empty review
    in its place, and the owner refuses: a queued job is never described
    with its inputs uncompared."""
    from steerlab_server.api import scientific_execution
    from steerlab_server.steering import model_loader
    (root, _library, model, _document, record, vector), profile = engine
    monkeypatch.setattr(model_loader, 'load', lambda *a, **k: pytest.fail('the model must not load'))
    plan = scientific_execution.plan(_request(record, vector), profile)
    plan.pop('operationReview')
    plan['planSHA256'] = scientific_execution.digest({key: value for key, value in plan.items()
                                                      if key != 'planSHA256'})
    packet = root / 'packet.json'
    packet.write_text(json.dumps(plan))
    result_file = root / 'result.json'
    assert scientific_execution.execute_packet(packet, 'describe-job', result_file) != 0
    error = json.loads(result_file.read_text())['error']
    assert 'carries no review of its inputs' in error and 'Review a fresh plan' in error
    assert not list((root / 'runs').glob('nla-describe-*'))
    for empty in ({}, {'instrument': {}}, {'directions': []}):
        with pytest.raises(describing.DescribeError, match='carries no review of its inputs') as refusal:
            describing.describe(config_for(record, vector), root=root, model=model, log=lambda *_: None,
                                reviewed=empty)
        assert refusal.value.code == 'nlaInputsChanged'


def test_an_engine_that_cannot_open_the_vectors_refuses_the_plan_not_the_job(engine, monkeypatch):
    import builtins
    from steerlab_server.api import scientific_execution
    (root, _library, _model, _document, record, vector), profile = engine
    real = builtins.__import__

    def without_tensors(name, *args, **kwargs):
        if name in ('numpy', 'safetensors'):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', without_tensors)
    with pytest.raises(describing.DescribeError, match='could not open the vector files') as refusal:
        scientific_execution.plan(_request(record, vector), profile)
    assert 'review a fresh plan' in refusal.value.repair_action


def test_a_plan_that_never_opened_a_file_cannot_vouch_for_it(ready):
    root, _library, model, _document, record, vector = ready
    config = config_for(record, vector)
    reviewed = describing.preflight(config, root)
    describing.describe(config, root=root, model=model, log=lambda *_: None, reviewed=reviewed)
    reviewed['directions'][0].pop('tensorSHA256')
    with pytest.raises(describing.DescribeError, match='does not state its hash') as refusal:
        describing.describe(config, root=root, model=model, log=lambda *_: None, reviewed=reviewed)
    assert refusal.value.code == 'nlaInputsChanged'


# --- one model revision across the request, the instrument, and each vector (NLA-2) ---

@pytest.mark.parametrize('revision, check, said', [
    (fx.REVISION, 'matches', None),
    (fx.REVISION.upper(), 'matches', None),
    (None, 'unknown', 'does not record which revision'),
    ('', 'unknown', 'does not record which revision'),
    ('main', 'notComparable', 'a name that can move'),
])
def test_a_vectors_extraction_revision_is_compared_and_reported(ready, revision, check, said):
    root, _library, model, _document, record, _vector = ready
    vector = fx.write_vector(root, 'pinned', revision=revision)
    config = config_for(record, vector)
    review = describing.preflight(config, root)
    expected = {'reference': vector, 'modelID': fx.MODEL, 'extractionRevision': revision or None, 'check': check}
    assert review['revisions'] == {'request': fx.REVISION, 'instrumentTrainedOn': fx.REVISION,
                                   'instrumentCheck': 'matches', 'directions': [expected]}
    assert review['directions'][0]['revisionCheck'] == check
    told = [line for line in review['advisories'] if vector in line]
    assert (said in told[0]) if said else not told
    assert all(line in review['summary'] for line in review['advisories'])     # one statement, in one place
    # The run reports the same facts the review stated.
    report = report_of(describing.describe(config, root=root, model=model, log=lambda *_: None))
    assert report['revisions'] == review['revisions']
    assert report['directions'][0]['extractionRevision'] == (revision or None)
    assert report['directions'][0]['revisionCheck'] == check


@pytest.mark.parametrize('pinned, extracted', [('main', 'main'), ('main', 'Main'), (fx.REVISION, fx.REVISION[:7]),
                                               ('v1.0', fx.REVISION)])
def test_only_two_commits_can_match(pinned, extracted):
    """A branch name equal to a branch name names no version twice over."""
    from types import SimpleNamespace
    check, advisory = describing._revision_check(SimpleNamespace(revision=pinned, modelID=fx.MODEL), 'v', extracted)
    assert check == 'notComparable' and 'not a full 40-character commit' in advisory


def test_a_vector_extracted_on_another_commit_is_refused_before_submission(ready):
    root, _library, _model, _document, record, _vector = ready
    vector = fx.write_vector(root, 'other', revision='c' * 40)
    with pytest.raises(describing.DescribeError, match='was extracted at revision ' + 'c' * 40) as refusal:
        describing.preflight(config_for(record, vector), root)
    assert 'extracted on the pinned revision' in refusal.value.repair_action


def test_the_authoring_client_checks_the_revision_from_the_sidecar_alone(ready, monkeypatch):
    """Without the tensor libraries the sidecar is all a client reads, and it
    still compares the revision and says that the tensor was not opened."""
    import builtins
    root, _library, _model, _document, record, _vector = ready
    other = fx.write_vector(root, 'other', revision='c' * 40)
    unknown = fx.write_vector(root, 'unknown', revision=None)
    real = builtins.__import__

    def without_tensors(name, *args, **kwargs):
        if name in ('numpy', 'safetensors'):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', without_tensors)
    with pytest.raises(describing.DescribeError, match='was extracted at revision'):
        describing.preflight(config_for(record, other), root)
    review = describing.preflight(config_for(record, unknown), root)
    assert review['directionTensorCheck'] == 'unavailable'
    assert review['directions'][0]['revisionCheck'] == 'unknown' and 'tensorSHA256' not in review['directions'][0]
    assert len(review['directions'][0]['sidecarSHA256']) == 64
    assert any('were not opened on this machine' in line for line in review['advisories'])


@pytest.mark.parametrize('model_id', ['', '   ', None, 7])
def test_a_vector_that_names_no_model_is_refused(ready, model_id):
    root, _library, _model, _document, record, vector = ready
    path = root / (vector + '.json')
    document = json.loads(path.read_text())
    document['modelID'] = model_id
    path.write_text(json.dumps(document))
    with pytest.raises(describing.DescribeError, match='does not name the model it was extracted on'):
        describing.preflight(config_for(record, vector), root)


@pytest.mark.parametrize('shape, said', [((fx.HIDDEN - 1,), r'shape \[31\]'), ((1, fx.HIDDEN), r'shape \[1, 32\]')])
def test_the_row_that_is_read_must_be_one_row_of_the_models_width(ready, shape, said):
    """The first row can have the right width while the row at the read
    block does not. That is refused where a plan is made, not on the node."""
    import numpy as np
    from safetensors.numpy import load_file, save_file
    root, _library, _model, _document, record, vector = ready
    path = root / (vector + '.safetensors')
    tensors = load_file(str(path))
    assert tensors['layer_0'].shape == (fx.HIDDEN,)
    tensors[f'layer_{fx.READ_BLOCK}'] = np.ones(shape, dtype=np.float32)
    save_file(tensors, str(path))
    with pytest.raises(describing.DescribeError, match=said) as refusal:
        describing.preflight(config_for(record, vector), root)
    assert f'block {fx.READ_BLOCK}' in str(refusal.value)


def test_a_file_too_large_to_be_a_vector_is_not_read(ready, monkeypatch):
    root, _library, _model, _document, record, vector = ready
    monkeypatch.setattr(describing, 'MAX_VECTOR_BYTES', 16)
    with pytest.raises(describing.DescribeError, match='larger than 1 GiB'):
        describing.preflight(config_for(record, vector), root)


# --- memory that is certain, and memory that is only a file's length (NLA-3) -----------

def _sites(elements):
    return [[instruments.TensorSite(0, 'self_attn.q_proj', 'a', 'b', (elements // 2, 1), (elements // 2, 1))]]


def _held(file_bytes):
    return {'library': '/library', 'files': [{'bytes': file_bytes, 'held': True}]}


def test_adapters_count_by_their_elements_at_the_run_precision_not_by_file_length(ready):
    """The review's case: 78 GiB of bfloat16 weights and 3 GiB of adapter
    files. Stored as float32, those adapters are 1.5 GiB on a bfloat16
    model, so one 80 GB card is not shown to be too small."""
    root, _library, _model, _document, record, vector = ready
    geometry = {'checkpointBytes': 78 * 1024**3, 'storedDtype': 'bfloat16'}
    elements = 3 * 1024**3 // 4                       # 3 GiB of float32 tensors
    half = describing.memory_estimate(config_for(record, vector, dtype='bfloat16'), None, geometry,
                                      _held(3 * 1024**3 + 4096), _sites(elements))
    assert half['adapterDeviceBytes'] == elements * 2 and half['adapterFileBytes'] == 3 * 1024**3 + 4096
    assert half['certainBytes'] == 78 * 1024**3 + elements * 2 < 80 * 1024**3
    assert 'their files are 3.00 GiB on disk' in half['summary']
    # The other way: float16 tensors loaded into a float32 model double.
    doubled = describing.memory_estimate(config_for(record, vector, dtype='float32'), None,
                                         {'checkpointBytes': 8 * 1024**3, 'storedDtype': 'float16'},
                                         _held(1024), _sites(1000))
    assert doubled['weightBytes'] == 16 * 1024**3 and doubled['adapterDeviceBytes'] == 4000
    # A qualified name is the same stored precision.
    named = describing.memory_estimate(config_for(record, vector, dtype='float32'), None,
                                       {'checkpointBytes': 8 * 1024**3, 'storedDtype': 'torch.float32'},
                                       _held(1024), _sites(1000))
    assert named['weightBytes'] == 8 * 1024**3 and named['adapterDeviceBytes'] == 4000


def test_two_stored_precisions_count_the_weights_at_the_least_they_can_be(ready):
    """The base model's parts name two stored precisions: the weights are
    counted at the least they can be, and the estimate says so (external
    review 2026-12-19, D7)."""
    root, _library, _model, _document, record, vector = ready
    estimate = describing.memory_estimate(
        config_for(record, vector, dtype='bfloat16'), None,
        {'checkpointBytes': 40 * 1024**3, 'storedDtype': 'float32', 'storedDtypes': ['bfloat16', 'float32']},
        _held(1024), _sites(1000))
    assert estimate['weightBytes'] == 20 * 1024**3
    assert estimate['weightBytesAre'] == 'lowerBound'
    assert 'bfloat16 and float32' in estimate['summary'] and 'at the least' in estimate['summary']
    plain = describing.memory_estimate(
        config_for(record, vector, dtype='bfloat16'), None,
        {'checkpointBytes': 40 * 1024**3, 'storedDtype': 'float32'}, _held(1024), _sites(1000))
    assert 'weightBytesAre' not in plain and 'at the least' not in plain['summary']


# --- the precision `auto` runs at (review 2026-12-18, R5) ------------------------------

_FLOAT32_96 = {'checkpointBytes': 96 * 1024**3, 'storedDtype': 'float32'}


@pytest.mark.parametrize('device, precision, weights_gib', [
    ('cuda', 'bfloat16', 48), ('cuda:1', 'bfloat16', 48), ('cpu', 'float32', 96), ('mps', 'float16', 48)])
def test_automatic_precision_is_the_devices_choice_and_never_the_checkpoints(ready, device, precision, weights_gib):
    """`auto` is what the loader picks on the device. Read as the precision
    the checkpoint is stored in, a float32 checkpoint was counted at twice
    what it loads at on a GPU."""
    root, _library, _model, _document, record, vector = ready
    estimate = describing.memory_estimate(config_for(record, vector, dtype='auto', device=device), None,
                                          dict(_FLOAT32_96), _held(1024), _sites(1000))
    assert estimate['runDtype'] == precision
    assert estimate['weightBytes'] == weights_gib * 1024**3
    assert estimate['adapterDeviceBytes'] == 1000 * (2 if weights_gib == 48 else 4)


def test_automatic_precision_with_no_device_has_no_certain_part(ready):
    """The engine chooses the device where the job runs, so nothing here can
    refuse a GPU type. What it would be on a CUDA GPU is carried beside it."""
    root, _library, _model, _document, record, vector = ready
    estimate = describing.memory_estimate(config_for(record, vector, dtype='auto'), None,
                                          dict(_FLOAT32_96), _held(1024), _sites(1000))
    assert estimate['status'] == 'partial' and estimate['missing'] == ['runDtype']
    assert 'certainBytes' not in estimate and 'weightBytes' not in estimate
    assert 'names no device' in estimate['summary'] and 'On a CUDA GPU: At least 48.0 GiB' in estimate['summary']
    assert estimate['onCUDA']['certainBytes'] == 48 * 1024**3 + 2000
    assert estimate['onCUDA']['runDtype'] == 'bfloat16'
    # Host memory is the files', whatever the precision.
    assert estimate['hostBytesAtPeak'] == 2048


def _a100_site(monkeypatch, profile, memory=None):
    monkeypatch.setenv('STEERLAB_SERVER_ROLE', 'controller')
    monkeypatch.setenv('STEERLAB_EXECUTOR', 'slurm')
    monkeypatch.setenv('STEERLAB_SLURM_GRES', 'gpu:A100:1')
    monkeypatch.setenv('STEERLAB_SLURM_GPU_TYPES', 'A100,L4')
    monkeypatch.setenv('STEERLAB_SLURM_GPU_VRAM', 'A100:80,L4:24')
    monkeypatch.setenv('STEERLAB_SLURM_WALLTIME', '24:00:00')
    if memory is not None:
        monkeypatch.setenv('STEERLAB_SLURM_MEMORY', memory)
    return replace(profile, executor='slurm')


def test_a_float32_checkpoint_with_automatic_precision_is_not_refused_an_80_gib_gpu(engine, monkeypatch):
    """The reviewer's case, through the planner: 96 GiB stored in float32
    loads at 48 GiB on CUDA. `auto` was refused as 96 GiB; an explicit
    bfloat16 was not, and the loader resolves both to the same thing."""
    from steerlab_server.api import scientific_execution
    from steerlab_server.experiment import jlens_probe_batch
    (root, _library, _model, _document, record, vector), profile = engine
    profile = _a100_site(monkeypatch, profile)
    monkeypatch.setattr(jlens_probe_batch, 'cached_geometry', lambda *_: {
        'hiddenSize': fx.HIDDEN, 'layers': fx.LAYERS, **_FLOAT32_96})
    explicit = scientific_execution.plan(_request(record, vector, dtype='bfloat16'), profile)
    on_cuda = scientific_execution.plan(_request(record, vector, dtype='auto', device='cuda'), profile)
    assert explicit['memoryFit'] == on_cuda['memoryFit'] == 'certainPartFits'
    assert (on_cuda['operationReview']['memoryEstimate']['certainBytes']
            == explicit['operationReview']['memoryEstimate']['certainBytes'])
    # No device named: a job this controller places on a GPU type runs on
    # CUDA, so that figure is the one compared, and the plan says so.
    open_device = scientific_execution.plan(_request(record, vector, dtype='auto'), profile)
    assert open_device['memoryFit'] == 'certainPartFits'
    assert 'counted at bfloat16' in open_device['memoryReview']['summary']
    assert open_device['operationReview']['memoryEstimate']['status'] == 'partial'
    # The control: float32 asked for by name is 96 GiB, and is refused.
    with pytest.raises(scientific_execution.ScientificRefusal, match='less than the weights'):
        scientific_execution.plan(_request(record, vector, dtype='float32'), profile)
    # A refusal of the open request names what an NLA job holds, as a named
    # precision's does, and never a lens's Jacobians.
    monkeypatch.setenv('STEERLAB_SLURM_GRES', 'gpu:L4:1')
    with pytest.raises(scientific_execution.ScientificRefusal, match="the instrument's adapters") as refusal:
        scientific_execution.plan(_request(record, vector, dtype='auto'), profile)
    assert "the weights and the instrument's adapters" in refusal.value.repair_action
    assert 'Jacobians' not in refusal.value.repair_action and 'gpuType A100' in refusal.value.repair_action


@pytest.mark.parametrize('memory, fit', [('4G', 'exceeds'), ('10G', 'mayExceed'), ('64G', 'fits')])
def test_adapter_files_held_on_the_host_are_compared_with_the_memory_request(engine, monkeypatch, memory, fit):
    """A job reads its adapter files whole: both of them held (6 GiB), and
    for a moment the bytes of the one being read too (9 GiB). That is host memory, compared
    with the Slurm memory request as an advisory, with the one lever that
    applies: nothing here is a capture, so nothing says to shorten a prompt."""
    from steerlab_server.api import scientific_execution
    from steerlab_server.experiment import jlens_probe_batch
    (root, _library, _model, _document, record, vector), profile = engine
    profile = _a100_site(monkeypatch, profile, memory=memory)
    monkeypatch.setattr(jlens_probe_batch, 'cached_geometry', lambda *_: {
        'hiddenSize': fx.HIDDEN, 'layers': fx.LAYERS, 'checkpointBytes': 23 * 1024**3, 'storedDtype': 'bfloat16'})
    real = instruments.holdings

    def three_gib_files(*args, **kwargs):
        held = real(*args, **kwargs)
        return {**held, 'files': [{**row, 'bytes': 3 * 1024**3} for row in held['files']]}

    monkeypatch.setattr(instruments, 'holdings', three_gib_files)
    plan = scientific_execution.plan(_request(record, vector), profile)
    host = plan['memoryReview']['host']
    assert plan['memoryFit'] == 'certainPartFits'          # never a refusal
    assert host['hostFit'] == fit and host['itemized'] == 'hostBytesAtPeak'
    assert host['hostBytesAtPeak'] == plan['operationReview']['memoryEstimate']['hostBytesAtPeak'] == 9 * 1024**3
    assert 'adapter files' in host['summary'] and 'capture' not in host['summary']
    if fit == 'fits':
        assert 'advisory' not in host
    else:
        assert 'STEERLAB_SLURM_MEMORY' in host['advisory']
        assert 'maxTokens' not in host['advisory'] and 'fewer layers' not in host['advisory']


def test_what_is_not_known_is_reported_and_never_made_certain(ready):
    root, _library, _model, _document, record, vector = ready
    config = config_for(record, vector, dtype='bfloat16')
    held = _held(3 * 1024**3)
    # Headers not read (an authoring machine): only the weights are certain.
    unread = describing.memory_estimate(config, None, {'checkpointBytes': 78 * 1024**3, 'storedDtype': 'bfloat16'},
                                        held, None)
    assert unread['certainBytes'] == 78 * 1024**3 and unread['certainName'] == 'the weights'
    assert unread['adapterDeviceBytes'] is None and unread['adapterFileBytes'] == 3 * 1024**3
    # Host memory is said, and is never part of what can refuse a GPU type.
    two = {'library': '/library', 'files': [{'bytes': 2 * 1024**3, 'held': True}, {'bytes': 1024**3, 'held': True}]}
    host = describing.memory_estimate(config, None, {'checkpointBytes': 78 * 1024**3, 'storedDtype': 'bfloat16'},
                                      two, None)
    assert host['hostBytesHeldWhileTheModelLoads'] == 3 * 1024**3 and host['hostBytesAtPeak'] == 5 * 1024**3
    assert host['certainBytes'] == 78 * 1024**3
    assert 'In host memory, the job holds the adapter files (3.00 GiB on disk)' in host['summary']
    assert 'about 5.00 GiB' in host['summary']
    assert 'depends on the precision they are stored in' in unread['summary']
    # The stored precision unknown: nothing is certain, so nothing can refuse.
    for geometry in ({'checkpointBytes': 78 * 1024**3}, {'checkpointBytes': 78 * 1024**3, 'storedDtype': 'int8'}):
        unknown = describing.memory_estimate(config, None, geometry, held, _sites(1000))
        assert unknown['status'] == 'partial' and 'certainBytes' not in unknown
        assert unknown['missing'] == ['storedDtype'] and 'is not compared with a GPU' in unknown['summary']
    missing = describing.memory_estimate(config, None, None, held, _sites(1000))
    assert missing['status'] == 'partial' and 'certainBytes' not in missing


def test_a_file_length_alone_does_not_refuse_a_gpu_type(engine, monkeypatch):
    """With weights that fit, adapter files whose length would tip the sum
    over the card are not a refusal: their tensors are counted instead."""
    from steerlab_server.api import scientific_execution
    from steerlab_server.experiment import jlens_probe_batch
    (root, library, _model, document, record, vector), profile = engine
    monkeypatch.setenv('STEERLAB_SERVER_ROLE', 'controller')
    monkeypatch.setenv('STEERLAB_EXECUTOR', 'slurm')
    monkeypatch.setenv('STEERLAB_SLURM_GRES', 'gpu:L4:1')
    monkeypatch.setenv('STEERLAB_SLURM_GPU_TYPES', 'A100,L4')
    monkeypatch.setenv('STEERLAB_SLURM_GPU_VRAM', 'A100:80,L4:24')
    monkeypatch.setenv('STEERLAB_SLURM_WALLTIME', '24:00:00')
    profile = replace(profile, executor='slurm')
    monkeypatch.setattr(jlens_probe_batch, 'cached_geometry', lambda *_: {
        'hiddenSize': fx.HIDDEN, 'layers': fx.LAYERS, 'checkpointBytes': 23 * 1024**3, 'storedDtype': 'bfloat16'})
    real = instruments.holdings

    def long_files(*args, **kwargs):
        held = real(*args, **kwargs)
        return {**held, 'files': [{**row, 'bytes': 2 * 1024**3} for row in held['files']]}

    monkeypatch.setattr(instruments, 'holdings', long_files)
    plan = scientific_execution.plan(_request(record, vector, dtype='bfloat16'), profile)
    estimate = plan['operationReview']['memoryEstimate']
    assert estimate['adapterFileBytes'] == 4 * 1024**3 and estimate['certainBytes'] < 24 * 1024**3
    assert plan['memoryFit'] == 'certainPartFits'


# --- what the controls of this run can show (NLA-5) ------------------------------------

@pytest.mark.parametrize('negation, random_directions, said, not_said', [
    (True, 3, 'may be less specific to your chosen vector', 'offers no comparison'),
    (False, 2, 'does not describe the negation', 'offers no comparison'),
    (True, 0, 'describes no random direction', 'small comparison'),
    (False, 0, 'offers no comparison', 'small comparison'),
])
def test_the_guidance_is_written_for_the_controls_the_run_has(ready, negation, random_directions, said, not_said):
    root, _library, model, _document, record, vector = ready
    config = config_for(record, vector, negation=negation, randomDirections=random_directions)
    review = describing.preflight(config, root)
    text = ' '.join(review['limitations'])
    assert said in text and not_said not in text and "verbalizer's habit" not in text
    assert 'fluent text does not show' in text
    report = report_of(describing.describe(config, root=root, model=model, log=lambda *_: None))
    assert report['limitations'] == review['limitations']


def test_the_review_says_which_machine_has_what_and_what_to_do_next(ready):
    root, library, _model, document, record, vector = ready
    held = describing.preflight(config_for(record, vector), root)['summary']
    assert any(line.startswith('Model checks: the instrument was trained on the pinned revision; 1 of 1') for line in held)
    assert any('this engine holds' in line and 'Next: submit this plan' in line for line in held)
    instruments.stored_path(library, document['nla']['files'][0]['sha256']).unlink()
    away = describing.preflight(config_for(record, vector), root)['summary']
    assert any('this machine has the instrument\'s description and 1 of its 2' in line
               and 'Next: review this request on the engine' in line for line in away)
