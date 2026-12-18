"""An imported natural language autoencoder: its description, where its files
are kept, and its adapters applied by this engine's own arithmetic."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from steerlab_server.experiment import diagnostic_archives as archives, nla_instrument as instruments
import nla_fixtures as fx


@pytest.fixture
def library(tmp_path, monkeypatch):
    path = tmp_path / 'lens-library'
    path.mkdir()
    monkeypatch.setenv('STEERLAB_LENS_LIBRARY_ROOT', str(path))
    return path


@pytest.fixture
def model():
    return fx.tiny_model()


def _document():
    sha_a, sha_b = 'a' * 64, 'c' * 64
    return fx.description(
        [fx.declared(sha_a, 100, 'first/adapter_model.safetensors'),
         fx.declared(sha_b, 200, 'second/adapter_model.safetensors')],
        [fx.adapter_entry(sha_a, **fx.FIRST), fx.adapter_entry(sha_b, **fx.SECOND)])


# --- the description -------------------------------------------------------------

def test_a_description_parses_to_named_sites_ordered_adapters_and_one_position():
    instrument = instruments.parse(_document())
    assert (instrument.readBlock, instrument.injectionBlock) == (fx.READ_BLOCK, fx.INJECTION_BLOCK)
    assert instrument.injectionPosition == 3
    assert [adapter.rank for adapter in instrument.adapters] == [4, 2]
    assert instrument.adapters[0].scale == 16 / 2          # rank-stabilized: alpha / sqrt(rank)
    assert instrument.adapters[1].scale == 8 / 2           # otherwise: alpha / rank
    assert [entry.path for entry in instrument.verbalizer_files()] == [
        'first/adapter_model.safetensors', 'second/adapter_model.safetensors']
    effective = instrument.to_dict()
    assert effective['nla']['verbalizer']['stopTokenIDs'] == []
    assert instruments.parse(effective).to_dict() == effective      # the effective form is a fixed point


def _changed(**changes):
    return fx.description(_document()['nla']['files'], _document()['nla']['verbalizer']['adapters'], **changes)


@pytest.mark.parametrize('changes, message', [
    ({'nla.surprise': 1}, 'unknown key'),
    ({'kind': 'jlens'}, "kind must be 'nla'"),
    ({'schemaVersion': 2}, 'schemaVersion'),
    ({'modelRevision': 'main'}, '40-character commit'),
    ({'nla.weights': 'fullModel'}, 'whole fine-tuned models'),
    ({'nla.weights': 'merged'}, "must be 'adapters'"),
    ({'nla.convention': 'embedding-replace-fixed-scale-v1'}, 'not built'),
    ({'nla.convention': 'something-else'}, 'must be one of'),
    ({'nla.readSite.site': 'resid_pre'}, "must be 'resid_post'"),
    ({'nla.readSite.block': fx.LAYERS}, 'numbered from 0|has 4 blocks'),
    ({'nla.injectionSite.block': -1}, 'integer'),
    ({'nla.verbalizer.injectionTokenID': 7}, 'occurs 0 times'),
    ({'nla.verbalizer.prompt': {'rendered': 'x', 'tokenIDs': [99, 4, 99]}}, 'occurs 2 times'),
    ({'nla.verbalizer.prompt': {'template': 'Describe {mark}'}}, 'template'),
    ({'nla.verbalizer.explanation': {'open': '<e>'}}, 'missing: close'),
    ({'nla.verbalizer.stopTokenIDs': ['eos']}, 'stopTokenIDs'),
    ({'nla.verbalizer.stopTokenIDs': 0}, 'stopTokenIDs'),
    ({'nla.verbalizer.stopTokenIDs': False}, 'stopTokenIDs'),
    ({'nla.verbalizer.stopTokenIDs': ''}, 'stopTokenIDs'),
    ({'schemaVersion': 1.0}, 'schemaVersion'),
    ({'schemaVersion': True}, 'schemaVersion'),
    ({'nla.reconstructor': 'later'}, 'JSON object'),
    ({'hiddenSize': float('nan')}, 'integer'),
])
def test_a_description_that_cannot_be_used_is_refused_by_key(changes, message):
    with pytest.raises(instruments.InstrumentRefusal, match=message):
        instruments.parse(_changed(**changes))


@pytest.mark.parametrize('form, code', [
    ({'nla.weights': 'fullModel'}, 'nlaFormNotImplemented'),
    ({'nla.convention': 'embedding-replace-fixed-scale-v1'}, 'nlaConventionNotImplemented'),
    ({'nla.verbalizer.prompt': {'template': 'x'}}, 'nlaPromptFormNotImplemented'),
])
def test_a_known_form_that_is_not_built_has_its_own_code_and_repair(form, code):
    with pytest.raises(instruments.InstrumentRefusal) as refusal:
        instruments.parse(_changed(**form))
    assert refusal.value.code == code and refusal.value.repair_action


@pytest.mark.parametrize('change, message', [
    ({'path': 'loader/nla_model.py'}, 'can carry code'),
    ({'path': 'adapter_model.bin'}, 'can carry code'),
    ({'path': 'weights.pt'}, 'can carry code'),
    ({'path': 'weights.pkl'}, 'can carry code'),
    ({'path': 'tokenizer.json'}, '.safetensors'),
    ({'path': 'first/*.safetensors'}, 'pattern character'),
    ({'path': '../adapter_model.safetensors'}, 'exact relative path'),
    ({'revision': 'main'}, '40-character commit'),
    ({'revision': 'abc1234'}, '40-character commit'),
    ({'sha256': 'A' * 64}, '64 lowercase'),
    ({'bytes': 0}, 'bytes'),
    ({'role': 'tokenizer'}, 'role must be one of'),
    ({'url': 'https://example.invalid/x'}, 'unknown key'),
])
def test_a_file_entry_names_one_safetensors_file_at_one_commit(change, message):
    document = _document()
    document['nla']['files'][0].update(change)
    with pytest.raises(instruments.InstrumentRefusal, match=message):
        instruments.parse(document)


@pytest.mark.parametrize('change, message', [
    ({'type': 'ia3'}, "must be 'lora'"),
    ({'rank': 0}, 'rank'),
    ({'alpha': 0}, 'positive number'),
    ({'rankStabilized': 'yes'}, 'true or false'),
    ({'targetModules': 'q_proj|v_proj'}, 'list of distinct module names'),
    ({'targetModules': ['.*_proj']}, 'list of distinct module names'),
    ({'layers': [0, 0]}, 'distinct 0-based'),
    ({'layers': [9]}, 'names block 9'),
    ({'fileSHA256': 'e' * 64}, 'names no file'),
    ({'modulesToSave': ['lm_head']}, 'unknown key'),
])
def test_an_adapter_is_whitelisted_numbers_and_one_declared_file(change, message):
    document = _document()
    document['nla']['verbalizer']['adapters'][0].update(change)
    with pytest.raises(instruments.InstrumentRefusal, match=message):
        instruments.parse(document)


def test_two_adapters_cannot_share_a_file_and_a_file_is_listed_once():
    document = _document()
    document['nla']['verbalizer']['adapters'][1]['fileSHA256'] = 'a' * 64
    with pytest.raises(instruments.InstrumentRefusal, match='same file'):
        instruments.parse(document)
    document = _document()
    document['nla']['files'][1]['sha256'] = 'a' * 64
    with pytest.raises(instruments.InstrumentRefusal, match='twice'):
        instruments.parse(document)


def test_a_verbalizer_file_no_adapter_uses_is_refused():
    document = _document()
    document['nla']['files'].append(fx.declared('e' * 64, 300, 'third/adapter_model.safetensors'))
    with pytest.raises(instruments.InstrumentRefusal, match='no adapter names: third/adapter_model.safetensors'):
        instruments.parse(document)
    # A reconstructor's file is recorded without an adapter: it is not run yet.
    document['nla']['files'][-1]['role'] = instruments.ROLE_RECONSTRUCTOR
    assert len(instruments.parse(document).files) == 3


def test_an_adapter_must_name_a_verbalizer_file_not_the_reconstructors():
    document = _document()
    document['nla']['files'][0]['role'] = instruments.ROLE_RECONSTRUCTOR
    with pytest.raises(instruments.InstrumentRefusal, match='names no file'):
        instruments.parse(document)


def test_the_explanation_is_what_lies_between_the_declared_marks():
    plain = instruments.parse(_document())
    assert plain.explanation('  words  ') == 'words' and plain.explanation('   ') is None
    marked = instruments.parse(_changed(**{'nla.verbalizer.explanation': {'open': '<e>', 'close': '</e>'}}))
    assert marked.explanation('noise <e> a petition </e> tail <e>second</e>') == 'a petition'
    assert marked.explanation('<e> never closed') is None
    assert marked.explanation('no marks at all') is None
    assert marked.explanation('<e>  </e>') is None


def test_the_guides_example_is_a_description_this_engine_accepts():
    """The documented example, with its placeholders filled in."""
    import re
    guide = (Path(__file__).resolve().parents[2] / 'docs/NLA-INSTRUMENTS.md').read_text()
    example = re.search(r'```json\n(.*?)```', guide, re.S).group(1)
    for placeholder, value in (('<sha256 of the first adapter file>', 'a' * 64),
                               ('<sha256 of the second adapter file>', 'b' * 64),
                               ('<40-character commit>', 'c' * 40)):
        assert placeholder in example
        example = example.replace(placeholder, value)
    instrument = instruments.parse(json.loads(example))
    assert (instrument.readBlock, instrument.injectionBlock, instrument.injectionPosition) == (42, 1, 1)
    assert [adapter.scale for adapter in instrument.adapters] == [2.0, 2.0]
    assert instrument.explanation('<explanation>a theme</explanation>') == 'a theme'


def test_a_record_is_read_from_the_workspace_with_both_hashes(tmp_path):
    name = fx.write_record(tmp_path, _document())
    instrument, record_sha, description_sha = instruments.read_record(tmp_path, name)
    assert len(record_sha) == len(description_sha) == 64
    assert description_sha == archives.digest(instrument.to_dict())
    # The same description in other bytes: another record hash, the same description hash.
    (tmp_path / name).write_text(json.dumps(_document()))
    _, compact_sha, compact_description = instruments.read_record(tmp_path, name)
    assert compact_sha != record_sha and compact_description == description_sha
    with pytest.raises(instruments.InstrumentRefusal, match='missing'):
        instruments.read_record(tmp_path, 'runs/nla-instruments/none/instrument.json')
    (tmp_path / name).write_text('{not json')
    with pytest.raises(instruments.InstrumentRefusal, match='not JSON'):
        instruments.read_record(tmp_path, name)
    (tmp_path / name).write_text('[' * 200_000 + ']' * 200_000)
    with pytest.raises(instruments.InstrumentRefusal, match='not JSON'):
        instruments.read_record(tmp_path, name)


# --- an adapter library's configuration, reduced to the whitelist -----------------

#: The fields of the piloted public checkpoint's own adapter configuration.
PUBLISHED_CONFIG = {
    'alora_invocation_tokens': None, 'alpha_pattern': {}, 'arrow_config': None, 'auto_mapping': None,
    'base_model_name_or_path': None, 'bias': 'none', 'corda_config': None, 'ensure_weight_tying': False,
    'eva_config': None, 'exclude_modules': None, 'fan_in_fan_out': False, 'inference_mode': True,
    'init_lora_weights': True, 'kasa_config': None, 'layer_replication': None, 'layers_pattern': None,
    'layers_to_transform': None, 'loftq_config': {}, 'lora_alpha': 16, 'lora_bias': False, 'lora_dropout': 0.0,
    'lora_ga_config': None, 'megatron_config': None, 'megatron_core': 'megatron.core', 'modules_to_save': None,
    'monteclora_config': None, 'peft_type': 'LORA', 'peft_version': '0.21.2', 'qalora_group_size': 16, 'r': 64,
    'rank_pattern': {}, 'revision': None,
    'target_modules': ['in_proj_b', 'in_proj_qkv', 'gate_proj', 'v_proj', 'o_proj', 'k_proj', 'up_proj',
                       'in_proj_z', 'in_proj_a', 'out_proj', 'down_proj', 'q_proj'],
    'target_parameters': None, 'task_type': 'CAUSAL_LM', 'trainable_token_indices': None, 'use_bdlora': None,
    'use_dora': False, 'use_qalora': False, 'use_rslora': True, 'velora_config': None,
}


def test_the_published_adapter_configuration_reduces_to_the_whitelisted_entry():
    entry = instruments.adapter_from_peft_config(PUBLISHED_CONFIG, model_id='example/base', file_sha256='d' * 64)
    assert entry == {'fileSHA256': 'd' * 64, 'type': 'lora', 'rank': 64, 'alpha': 16.0, 'rankStabilized': True,
                     'targetModules': sorted(PUBLISHED_CONFIG['target_modules']), 'layers': None}


@pytest.mark.parametrize('change, message', [
    ({'modules_to_save': ['lm_head']}, 'saved extra modules'),
    ({'layer_replication': [[0, 4], [2, 6]]}, 'layer replication'),
    ({'auto_mapping': {'base_model_class': 'Thing', 'parent_library': 'somewhere'}}, 'automatic class mapping'),
    ({'use_dora': True}, 'DoRA'),
    ({'use_qalora': True}, 'quantization-aware'),
    ({'rank_pattern': {'q_proj': 8}}, 'per-module ranks'),
    ({'alpha_pattern': {'q_proj': 8}}, 'per-module scaling'),
    ({'loftq_config': {'loftq_bits': 4}}, 'changes the base weights'),
    ({'trainable_token_indices': [1, 2]}, 'retrained token embeddings'),
    ({'fan_in_fan_out': True}, 'transposed weights'),
    ({'lora_bias': True}, 'adapter bias'),
    ({'bias': 'all'}, 'bias terms'),
    ({'target_modules': '.*_proj'}, 'as a pattern'),
    ({'peft_type': 'IA3'}, 'only plain low-rank'),
    ({'base_model_name_or_path': 'another/model'}, 'trained on'),
    ({'use_rslora': None}, 'never guessed'),
    ({'some_future_option': True}, 'does not know'),
])
def test_a_configuration_asking_for_anything_else_is_refused(change, message):
    with pytest.raises(instruments.InstrumentRefusal, match=message):
        instruments.adapter_from_peft_config({**PUBLISHED_CONFIG, **change}, model_id='example/base',
                                             file_sha256='d' * 64)


def test_a_configuration_naming_the_declared_model_or_some_layers_is_accepted():
    entry = instruments.adapter_from_peft_config(
        {**PUBLISHED_CONFIG, 'base_model_name_or_path': 'example/base', 'layers_to_transform': [3, 1]},
        model_id='example/base', file_sha256='d' * 64)
    assert entry['layers'] == [1, 3]


# --- where the files are kept -------------------------------------------------------

def _placed(library, model):
    return instruments.parse(fx.instrument_files(library, model))


def test_holdings_say_what_is_held_without_refusing(library, model, monkeypatch):
    instrument = _placed(library, model)
    held = instruments.holdings(instrument)
    assert held['library'] == str(library) and [row['held'] for row in held['files']] == [True, True]
    instruments.require_held(held)
    # An authoring machine has no library: a fact, not a refusal.
    monkeypatch.setenv('STEERLAB_LENS_LIBRARY_ROOT', '')
    none = instruments.holdings(instrument)
    assert none['library'] is None and not any(row['held'] for row in none['files'])
    with pytest.raises(instruments.InstrumentRefusal, match='no lens library') as refusal:
        instruments.require_held(none)
    assert refusal.value.code == 'nlaFilesNotHeld' and 'STEERLAB_LENS_LIBRARY_ROOT' in refusal.value.repair_action


def test_a_missing_or_wrong_sized_file_is_named_with_where_to_place_it(library, model):
    instrument = _placed(library, model)
    first, second = (entry.sha256 for entry in instrument.files)
    stored = instruments.stored_path(library, first)
    stored.unlink()
    held = instruments.holdings(instrument)
    assert [row['held'] for row in held['files']] == [False, True]
    with pytest.raises(instruments.InstrumentRefusal, match='does not hold 1 of the instrument') as refusal:
        instruments.require_held(held)
    repair = refusal.value.repair_action
    assert f'{library}/nla/{first}/tensors.safetensors' in repair and fx.SOURCE_REVISION in repair
    assert second not in repair
    stored.write_bytes(b'short')
    held = instruments.holdings(instrument)
    assert 'declares' in held['files'][0]['problem']
    with pytest.raises(instruments.InstrumentRefusal, match='5 bytes'):
        instruments.require_held(held)


def test_a_file_of_the_right_size_and_other_bytes_fails_its_hash(library, model):
    instrument = _placed(library, model)
    sha = instrument.files[0].sha256
    stored = instruments.stored_path(library, sha)
    path, fingerprint = instruments.verified(instrument, sha)
    assert path == stored
    instruments.unchanged(path, fingerprint)
    data = bytearray(stored.read_bytes())
    data[-1] ^= 0xFF
    stored.write_bytes(bytes(data))
    assert instruments.holdings(instrument)['files'][0]['held'] is True      # size alone cannot tell
    with pytest.raises(instruments.InstrumentRefusal, match='not the declared') as refusal:
        instruments.verified(instrument, sha)
    assert refusal.value.code == 'nlaFileBytesDiffer'


def test_a_file_replaced_after_its_hash_is_noticed(library, model):
    import os
    instrument = _placed(library, model)
    sha = instrument.files[0].sha256
    path, fingerprint = instruments.verified(instrument, sha)
    data = path.read_bytes()
    replacement = path.with_name('replacement')
    replacement.write_bytes(data)                # the same bytes, but another file
    os.replace(replacement, path)
    with pytest.raises(instruments.InstrumentRefusal, match='changed on the engine') as refusal:
        instruments.unchanged(path, fingerprint)
    assert refusal.value.code == 'nlaFileBytesDiffer'
    path.unlink()
    with pytest.raises(instruments.InstrumentRefusal, match='changed on the engine'):
        instruments.unchanged(path, fingerprint)


def test_a_symbolic_link_in_the_library_is_refused(library, model, tmp_path):
    instrument = _placed(library, model)
    sha = instrument.files[0].sha256
    folder = library / 'nla' / sha
    elsewhere = tmp_path / 'elsewhere'
    folder.rename(elsewhere)
    folder.symlink_to(elsewhere)
    with pytest.raises(instruments.InstrumentRefusal, match='symbolic link'):
        instruments.holdings(instrument)


# --- the arithmetic -----------------------------------------------------------------

def _loaded(library, model):
    instrument = _placed(library, model)
    blocks = list(model.hooked.layers)
    return instrument, [instruments.load_adapter(instruments.stored_path(library, adapter.fileSHA256), adapter,
                                                 blocks, layer_count=fx.LAYERS) for adapter in instrument.adapters]


def _logits(model, ids):
    with torch.no_grad():
        return model.model(input_ids=ids).logits


def test_one_adapted_layer_computes_w_x_plus_each_scaled_low_rank_term():
    """Worked by hand: W = I, x = (1, 2). First adapter: A = [[1, 0]],
    B = [[0], [1]], alpha 4, rank 1, rank-stabilized, so scale 4 and its term
    is 4 * B(A x) = (0, 4). Second: A = [[0, 1]], B = [[1], [0]], alpha 3,
    rank 1, not stabilized, so scale 3 and its term is 3 * (2, 0) = (6, 0).
    y = (1, 2) + (0, 4) + (6, 0) = (7, 6)."""
    layer = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.eye(2))
    first = [(layer, torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0], [1.0]]), 4.0)]
    second = [(layer, torch.tensor([[0.0, 1.0]]), torch.tensor([[1.0], [0.0]]), 3.0)]
    x = torch.tensor([[1.0, 2.0]])
    with instruments.attached([first, second]) as count:
        assert count == 1
        assert layer(x).tolist() == [[7.0, 6.0]]
    assert layer(x).tolist() == [[1.0, 2.0]]


def test_two_stacked_adapters_match_the_adapter_library(tmp_path):
    """The question the design left open: two adapters active at once. The
    library's own forward pass over both is reproduced to within 1e-6 in
    float32."""
    peft = pytest.importorskip('peft')
    model = fx.tiny_model()
    reference = peft.get_peft_model(
        copy.deepcopy(model.model),
        peft.LoraConfig(r=4, lora_alpha=16, use_rslora=True, target_modules=list(fx.FIRST['targets']),
                        init_lora_weights=False), adapter_name='first')
    reference.add_adapter('second', peft.LoraConfig(r=2, lora_alpha=8, use_rslora=False,
                                                    target_modules=list(fx.SECOND['targets']),
                                                    init_lora_weights=False))
    with pytest.warns(UserWarning):
        reference.save_pretrained(str(tmp_path / 'saved'))
    reference.base_model.set_adapter(['first', 'second'])
    ids = torch.randint(1, fx.VOCAB, (1, 9), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        expected = reference(input_ids=ids).logits
    blocks = list(model.hooked.layers)
    loaded = []
    for name, spec in (('first', fx.FIRST), ('second', fx.SECOND)):
        config = json.loads((tmp_path / 'saved' / name / 'adapter_config.json').read_text())
        # Saved from a model object rather than a named checkpoint, the
        # library writes a class to load into the configuration. That is
        # refused as it stands; the test then continues with the field
        # removed, since the tensors are what is being compared.
        assert config['auto_mapping']
        with pytest.raises(instruments.InstrumentRefusal, match='automatic class mapping'):
            instruments.adapter_from_peft_config(config, model_id=fx.MODEL, file_sha256='d' * 64)
        config['auto_mapping'] = None
        entry = instruments.adapter_from_peft_config(config, model_id=fx.MODEL, file_sha256='d' * 64)
        adapter = instruments._adapter(entry, 0)
        assert (adapter.rank, adapter.rankStabilized) == (spec['rank'], spec['stabilized'])
        loaded.append(instruments.load_adapter(tmp_path / 'saved' / name / 'adapter_model.safetensors', adapter,
                                               blocks, layer_count=fx.LAYERS))
    base = _logits(model, ids)
    with instruments.attached(loaded):
        ours = _logits(model, ids)
    assert torch.allclose(ours, expected, atol=1e-6)
    assert not torch.allclose(base, expected, atol=1e-3)


def test_leaving_the_block_gives_the_base_model_back_even_after_an_error(library, model):
    _, loaded = _loaded(library, model)
    ids = torch.randint(1, fx.VOCAB, (1, 7), generator=torch.Generator().manual_seed(4))
    before = _logits(model, ids)
    state = {name: value.clone() for name, value in model.model.state_dict().items()}
    with pytest.raises(RuntimeError, match='stop'):
        with instruments.attached(loaded) as count:
            assert count == 16       # q_proj, v_proj, gate_proj, down_proj in each of 4 blocks
            assert not torch.equal(_logits(model, ids), before)
            raise RuntimeError('stop')
    assert torch.equal(_logits(model, ids), before)
    after = model.model.state_dict()
    assert set(after) == set(state) and all(torch.equal(after[name], state[name]) for name in state)


# --- what an adapter file may hold ---------------------------------------------------

def _file(tmp_path, tensors, name='adapter.safetensors'):
    path = tmp_path / name
    save_file(tensors, str(path))
    return path


def _adapter(**changes):
    spec = {**fx.FIRST, **changes}
    return instruments._adapter(fx.adapter_entry('d' * 64, **spec), 0)


def test_a_layout_is_read_from_the_header(tmp_path, model):
    tensors = fx.adapter_tensors(model, rank=4, targets=fx.FIRST['targets'])
    sites = instruments.adapter_layout(_file(tmp_path, tensors), _adapter(), fx.LAYERS)
    assert len(sites) == 12 and {site.block for site in sites} == {0, 1, 2, 3}
    assert sites[0].module == 'mlp.gate_proj' and sites[0].shapeA == (4, 32) and sites[0].shapeB == (64, 4)


def test_a_plan_sees_a_tensor_that_is_not_floating_point(tmp_path, model):
    """The header names each tensor's type, so this is refused where a plan
    reads the header, not after a job has loaded the model."""
    import numpy as np
    tensors = fx.adapter_tensors(model, rank=4, targets=fx.FIRST['targets'])
    name = sorted(tensors)[0]
    whole = {**tensors, name: np.asarray(tensors[name]).astype(np.int64)}
    with pytest.raises(instruments.InstrumentRefusal, match='1 tensor.s. that are not floating-point') as refusal:
        instruments.adapter_layout(_file(tmp_path, whole), _adapter(), fx.LAYERS)
    assert name in str(refusal.value)
    half = {key: np.asarray(value).astype(np.float16) for key, value in tensors.items()}
    assert len(instruments.adapter_layout(_file(tmp_path, half, 'half.safetensors'), _adapter(), fx.LAYERS)) == 12


def test_a_refusals_examples_do_not_depend_on_the_order_names_were_read_in(tmp_path, model):
    tensors = fx.adapter_tensors(model, rank=4, targets=fx.FIRST['targets'])
    shapes = {name: tuple(value.shape) for name, value in tensors.items()}
    shapes.update({'z.stranger': (1,), 'a.stranger': (1,), 'm.stranger': (1,)})
    said = set()
    for order in (list(shapes), list(reversed(list(shapes)))):
        with pytest.raises(instruments.InstrumentRefusal) as refusal:
            instruments.layout({name: shapes[name] for name in order}, _adapter(), fx.LAYERS)
        said.add(str(refusal.value))
    assert len(said) == 1 and 'a.stranger, m.stranger, z.stranger' in said.pop()


@pytest.mark.parametrize('mutate, message', [
    (lambda t: t.update({'base_model.model.model.layers.0.self_attn.q_proj.lora_magnitude_vector': np.ones(4, np.float32)}),
     'not a plain low-rank pair'),
    (lambda t: t.update({'base_model.model.lm_head.weight': np.ones((2, 2), np.float32)}), 'not a plain low-rank pair'),
    (lambda t: t.update({'base_model.model.model.embed_tokens.lora_embedding_A': np.ones((4, 8), np.float32)}),
     'not a plain low-rank pair'),
    (lambda t: t.pop('base_model.model.model.layers.1.self_attn.q_proj.lora_B.weight'), 'only one half'),
    (lambda t: t.update({'base_model.model.model.layers.7.self_attn.q_proj.lora_A.weight': np.ones((4, 32), np.float32),
                         'base_model.model.model.layers.7.self_attn.q_proj.lora_B.weight': np.ones((32, 4), np.float32)}),
     'has 4 blocks'),
    (lambda t: t.update({'base_model.model.model.layers.0.self_attn.k_proj.lora_A.weight': np.ones((4, 32), np.float32),
                         'base_model.model.model.layers.0.self_attn.k_proj.lora_B.weight': np.ones((16, 4), np.float32)}),
     'does not list'),
    (lambda t: t.update({'base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight': np.ones((8, 32), np.float32)}),
     'rank-4 pair'),
    (lambda t: t.update({'base_model.model.vision.layers.0.self_attn.q_proj.lora_A.weight': np.ones((4, 32), np.float32),
                         'base_model.model.vision.layers.0.self_attn.q_proj.lora_B.weight': np.ones((32, 4), np.float32)}),
     'more than one path'),
    # Two spellings of one block number: a second pair could silently replace the first.
    (lambda t: t.update({'base_model.model.model.layers.00.self_attn.q_proj.lora_A.weight': np.ones((4, 32), np.float32),
                         'base_model.model.model.layers.00.self_attn.q_proj.lora_B.weight': np.ones((32, 4), np.float32)}),
     'not a plain low-rank pair'),
    (lambda t: t.update({'base_model.model.model.layers.\u0660.self_attn.q_proj.lora_A.weight': np.ones((4, 32), np.float32),
                         'base_model.model.model.layers.\u0660.self_attn.q_proj.lora_B.weight': np.ones((32, 4), np.float32)}),
     'not a plain low-rank pair'),
    (lambda t: t.update({'base_model.model.model.layers.\uff10.self_attn.q_proj.lora_A.weight': np.ones((4, 32), np.float32),
                         'base_model.model.model.layers.\uff10.self_attn.q_proj.lora_B.weight': np.ones((32, 4), np.float32)}),
     'not a plain low-rank pair'),
])
def test_a_file_holding_anything_but_declared_plain_pairs_is_refused(tmp_path, model, mutate, message):
    tensors = fx.adapter_tensors(model, rank=4, targets=fx.FIRST['targets'])
    mutate(tensors)
    with pytest.raises(instruments.InstrumentRefusal, match=message):
        instruments.adapter_layout(_file(tmp_path, tensors), _adapter(), fx.LAYERS)


def test_blocks_under_two_paths_cannot_be_bound_to_one_stack(tmp_path, model):
    tensors = fx.adapter_tensors(model, rank=4, targets=('q_proj',), blocks=(0,))
    tensors['base_model.model.vision.layers.1.self_attn.q_proj.lora_A.weight'] = np.ones((4, 32), np.float32)
    tensors['base_model.model.vision.layers.1.self_attn.q_proj.lora_B.weight'] = np.ones((32, 4), np.float32)
    with pytest.raises(instruments.InstrumentRefusal, match='more than one path'):
        instruments.adapter_layout(_file(tmp_path, tensors), _adapter(targets=('q_proj',)), fx.LAYERS)


def test_a_file_for_another_stack_of_blocks_is_not_bound_to_the_decoder(tmp_path, model):
    """Every tensor under a vision encoder's blocks, with shapes that would
    fit: the names say these are not the language model's blocks."""
    tensors = {name.replace('base_model.model.model.', 'base_model.model.vision_tower.encoder.'): value
               for name, value in fx.adapter_tensors(model, rank=4, targets=fx.FIRST['targets']).items()}
    with pytest.raises(instruments.InstrumentRefusal, match='vision_tower.encoder.layers') as refusal:
        instruments.adapter_layout(_file(tmp_path, tensors), _adapter(), fx.LAYERS)
    assert 'vision encoder' in str(refusal.value)
    # A multimodal wrapper's path to the same language model is accepted.
    wrapped = {name.replace('base_model.model.model.', 'base_model.model.model.language_model.'): value
               for name, value in fx.adapter_tensors(model, rank=4, targets=fx.FIRST['targets']).items()}
    assert len(instruments.adapter_layout(_file(tmp_path, wrapped, 'wrapped.safetensors'), _adapter(),
                                          fx.LAYERS)) == 12


def test_declared_layers_limit_what_a_file_may_adapt(tmp_path, model):
    tensors = fx.adapter_tensors(model, rank=4, targets=fx.FIRST['targets'], blocks=(1, 2))
    path = _file(tmp_path, tensors)
    assert len(instruments.adapter_layout(path, _adapter(layers=[1, 2]), fx.LAYERS)) == 6
    with pytest.raises(instruments.InstrumentRefusal, match='does not list'):
        instruments.adapter_layout(path, _adapter(layers=[1]), fx.LAYERS)


def test_something_that_is_not_safetensors_does_not_open(tmp_path):
    path = tmp_path / 'adapter.safetensors'
    path.write_bytes(b'\x80\x04\x95 not tensors')
    with pytest.raises(instruments.InstrumentRefusal, match='does not open as safetensors'):
        instruments.adapter_layout(path, _adapter(), fx.LAYERS)


def test_tensors_must_fit_this_models_layers_and_cover_every_target(tmp_path, model):
    blocks = list(model.hooked.layers)
    good = fx.adapter_tensors(model, rank=4, targets=fx.FIRST['targets'])

    def load(tensors, adapter=None):
        return instruments.load_adapter(_file(tmp_path, tensors), adapter or _adapter(), blocks,
                                        layer_count=fx.LAYERS)

    assert len(load(dict(good))) == 12
    wrong_width = dict(good)
    wrong_width['base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight'] = np.ones((4, 48), np.float32)
    with pytest.raises(instruments.InstrumentRefusal, match='48 inputs'):
        load(wrong_width)
    absent = dict(good)
    absent['base_model.model.model.layers.0.self_attn.gate_proj.lora_A.weight'] = np.ones((4, 32), np.float32)
    absent['base_model.model.model.layers.0.self_attn.gate_proj.lora_B.weight'] = np.ones((32, 4), np.float32)
    with pytest.raises(instruments.InstrumentRefusal, match='does not have'):
        load(absent)
    uncovered = {name: value for name, value in good.items() if '.layers.3.' not in name}
    with pytest.raises(instruments.InstrumentRefusal, match='no tensors for 3 targeted'):
        load(uncovered)
    assert len(load(uncovered, _adapter(layers=[0, 1, 2]))) == 9
    infinite = dict(good)
    name = 'base_model.model.model.layers.2.mlp.gate_proj.lora_B.weight'
    infinite[name] = infinite[name].copy()
    infinite[name][0, 0] = np.inf
    with pytest.raises(instruments.InstrumentRefusal, match='not finite'):
        load(infinite)


def test_only_a_plain_linear_layer_is_adapted(tmp_path, model):
    """A layer that is not exactly a linear layer (a subclass, another
    library's wrapper) would compute something this arithmetic does not
    describe."""
    class Wrapped(torch.nn.Linear):
        pass

    block = model.hooked.layers[0]
    old = block.self_attn.q_proj
    block.self_attn.q_proj = Wrapped(old.in_features, old.out_features, bias=False)
    tensors = fx.adapter_tensors(fx.tiny_model(), rank=4, targets=('q_proj',))
    with pytest.raises(instruments.InstrumentRefusal, match='not a plain'):
        instruments.load_adapter(_file(tmp_path, tensors), _adapter(targets=('q_proj',)),
                                 list(model.hooked.layers), layer_count=fx.LAYERS)


def test_loaded_tensors_take_the_layers_device_and_dtype(tmp_path):
    model = fx.tiny_model()
    model.model.to(torch.bfloat16)
    tensors = fx.adapter_tensors(model, rank=4, targets=('q_proj',))
    loaded = instruments.load_adapter(_file(tmp_path, tensors), _adapter(targets=('q_proj',)),
                                      list(model.hooked.layers), layer_count=fx.LAYERS)
    assert all(a.dtype == b.dtype == torch.bfloat16 for _module, a, b, _scale in loaded)
    ids = torch.randint(1, fx.VOCAB, (1, 5), generator=torch.Generator().manual_seed(2))
    with instruments.attached([loaded]):
        assert _logits(model, ids).dtype == torch.bfloat16
