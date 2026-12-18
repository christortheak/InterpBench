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
    record = fx.write_record(root, document, 'runs/nla-instruments/extra/instrument.json')
    with pytest.raises(instruments.InstrumentRefusal, match='not a plain low-rank pair'):
        describing.preflight(config_for(record, vector), root)


@pytest.mark.parametrize('changes, message', [
    ({'modelID': 'example/another-base'}, 'trained on example/another-base'),
    ({'modelRevision': 'c' * 40}, 'trained on revision'),
])
def test_an_instrument_for_another_model_or_revision_is_refused(ready, changes, message):
    root, _library, _model, document, _record, vector = ready
    record = fx.write_record(root, {**document, **changes}, 'runs/nla-instruments/other/instrument.json')
    with pytest.raises(describing.DescribeError, match=message):
        describing.preflight(config_for(record, vector), root)


def test_an_unknown_trained_on_revision_proceeds_and_is_said(ready):
    root, _library, _model, document, _record, vector = ready
    record = fx.write_record(root, {**document, 'modelRevision': None}, 'runs/nla-instruments/unknown/instrument.json')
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


def test_the_job_hashes_a_file_before_it_reads_anything_from_it(ready, monkeypatch):
    root, _library, model, _document, record, vector = ready
    order = []
    real_verified, real_layout = instruments.verified, instruments.adapter_layout
    monkeypatch.setattr(instruments, 'verified',
                        lambda *a, **k: order.append('hash') or real_verified(*a, **k))
    monkeypatch.setattr(instruments, 'adapter_layout',
                        lambda *a, **k: order.append('read') or real_layout(*a, **k))
    describing.describe(config_for(record, vector), root=root, model=model, log=lambda *_: None)
    assert order == ['hash', 'hash', 'read', 'read']


def test_a_file_replaced_while_the_job_reads_it_stops_the_run(ready, monkeypatch):
    import os
    root, _library, model, _document, record, vector = ready
    real = instruments.load_adapter

    def replaced_meanwhile(path, *args, **kwargs):
        loaded = real(path, *args, **kwargs)
        os.utime(path, ns=(1, 1))
        return loaded

    monkeypatch.setattr(instruments, 'load_adapter', replaced_meanwhile)
    with pytest.raises(instruments.InstrumentRefusal, match='changed on the engine'):
        describing.describe(config_for(record, vector), root=root, model=model, log=lambda *_: None)
    assert not list((root / 'runs').glob('nla-describe-*'))


def test_a_revision_differing_only_in_case_is_the_same_commit(ready):
    root, _library, _model, document, _record, vector = ready
    record = fx.write_record(root, {**document, 'modelRevision': 'ab' * 20}, 'runs/nla-instruments/case/i.json')
    review = describing.preflight(config_for(record, vector, revision='AB' * 20), root)
    assert not any('unknown' in line for line in review['advisories'])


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
    adapters = sum(entry['bytes'] for entry in _document['nla']['files'])
    assert memory['certainBytes'] == 16 * 1024**3 + adapters     # bfloat16 weights read as float32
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
    assert report['limitations'] == list(describing.LIMITATIONS)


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
        record = fx.write_record(root, document, 'runs/nla-instruments/stops/instrument.json')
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
    record = fx.write_record(root, document, 'runs/nla-instruments/parsed/instrument.json')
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
    record = fx.write_record(root, document, 'runs/nla-instruments/marked/instrument.json')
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
