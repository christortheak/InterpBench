"""A tiny random base model with a matching instrument, for the NLA tests.

Not a test module. Everything is built in temporary storage; nothing is
downloaded.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.numpy import save_file

from steerlab_server.experiment import nla_instrument as instruments
from steerlab_server.steering import vector_store
from steerlab_server.steering.hooks import HookedModel

MODEL = 'example/tiny-base'
REVISION = 'a' * 40
SOURCE_REVISION = 'b' * 40
HIDDEN = 32
LAYERS = 4
VOCAB = 128
READ_BLOCK = 2
INJECTION_BLOCK = 1
INJECTION_TOKEN = 99
PROMPT_TEXT = 'Describe the activation at the mark.'
PROMPT_IDS = [5, 17, 23, INJECTION_TOKEN, 41, 8, 60]
EOS = 2


class FakeTokenizer:
    """Encodes the one prompt it knows; decodes token ids to plain words."""

    eos_token_id = EOS
    pad_token_id = None

    def __init__(self, prompt_ids=None):
        self.prompt_ids = list(PROMPT_IDS if prompt_ids is None else prompt_ids)

    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False, 'the prompt carries its own special tokens'
        return list(self.prompt_ids) if text == PROMPT_TEXT else [1, 1, 1]

    def decode(self, tokens, skip_special_tokens=True):
        return ' '.join(f'w{int(token)}' for token in tokens if not (skip_special_tokens and int(token) == EOS))


def tiny_model(seed=7, tokenizer=None):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    config = LlamaConfig(hidden_size=HIDDEN, num_hidden_layers=LAYERS, num_attention_heads=4,
                         num_key_value_heads=2, intermediate_size=64, vocab_size=VOCAB,
                         max_position_embeddings=256, eos_token_id=EOS, bos_token_id=1)
    model = LlamaForCausalLM(config).eval()
    return SimpleNamespace(model=model, tokenizer=tokenizer or FakeTokenizer(), hooked=HookedModel(model),
                           model_id=MODEL, revision=REVISION, dtype='float32', attn_implementation='eager',
                           device=torch.device('cpu'), context_window=256, hidden_size=HIDDEN, num_layers=LAYERS)


def adapter_tensors(model, *, rank, targets, blocks=None, seed=0, scale=0.2):
    """A plain low-rank pair for every targeted linear layer, in the names an
    adapter library saves them under."""
    generator = np.random.default_rng(seed)
    tensors = {}
    for index, block in enumerate(model.hooked.layers):
        if blocks is not None and index not in blocks:
            continue
        for name, module in block.named_modules():
            if isinstance(module, torch.nn.Linear) and name.rsplit('.', 1)[-1] in targets:
                stem = f'base_model.model.model.layers.{index}.{name}'
                tensors[stem + '.lora_A.weight'] = (generator.standard_normal((rank, module.in_features)) * scale).astype(np.float32)
                tensors[stem + '.lora_B.weight'] = (generator.standard_normal((module.out_features, rank)) * scale).astype(np.float32)
    return tensors


def place(library, tensors):
    """Write tensors where an engine keeps an instrument file; returns the
    file's SHA-256 and size."""
    staging = Path(library) / 'staging.safetensors'
    Path(library).mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(staging))
    data = staging.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    folder = Path(library) / instruments.LIBRARY_FOLDER / sha
    folder.mkdir(parents=True, exist_ok=True)
    staging.rename(folder / instruments.STORED_NAME)
    return sha, len(data)


def declared(sha, size, path, role=instruments.ROLE_VERBALIZER_ADAPTER):
    return {'role': role, 'repository': 'example/tiny-nla', 'revision': SOURCE_REVISION, 'path': path,
            'bytes': size, 'sha256': sha}


def adapter_entry(sha, *, rank, alpha, stabilized, targets, layers=None):
    return {'fileSHA256': sha, 'type': 'lora', 'rank': rank, 'alpha': alpha, 'rankStabilized': stabilized,
            'targetModules': list(targets), 'layers': layers}


def description(files, adapters, **changes):
    document = {
        'schemaVersion': 1, 'kind': 'nla', 'modelID': MODEL, 'modelRevision': REVISION,
        'hiddenSize': HIDDEN, 'layerCount': LAYERS,
        'source': {'repository': 'example/tiny-nla', 'note': 'a random test instrument'},
        'nla': {
            'weights': 'adapters', 'convention': 'additive-norm-matched-v1',
            'readSite': {'block': READ_BLOCK, 'site': 'resid_post'},
            'injectionSite': {'block': INJECTION_BLOCK, 'site': 'resid_post'},
            'verbalizer': {'adapters': adapters, 'injectionTokenID': INJECTION_TOKEN,
                           'prompt': {'rendered': PROMPT_TEXT, 'tokenIDs': list(PROMPT_IDS)}},
            'files': files,
        },
    }
    for key, value in changes.items():
        target = document
        *parents, leaf = key.split('.')
        for parent in parents:
            target = target[parent]
        if value is _DELETE:
            target.pop(leaf, None)
        else:
            target[leaf] = value
    return document


_DELETE = object()
DELETE = _DELETE

FIRST = dict(rank=4, alpha=16, stabilized=True, targets=('q_proj', 'v_proj', 'gate_proj'))
SECOND = dict(rank=2, alpha=8, stabilized=False, targets=('q_proj', 'down_proj'))


def instrument_files(library, model):
    """Two stacked adapters, placed in the library; returns the description."""
    files, adapters = [], []
    for index, spec in enumerate((FIRST, SECOND)):
        tensors = adapter_tensors(model, rank=spec['rank'], targets=spec['targets'], seed=index + 1)
        sha, size = place(library, tensors)
        files.append(declared(sha, size, f'adapter_{index}/adapter_model.safetensors'))
        adapters.append(adapter_entry(sha, **spec))
    return description(files, adapters)


def write_record(root, document, name='instruments/tiny/instrument.json'):
    path = Path(root) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2))
    return name


def write_vector(root, name='mercy', seed=5, *, model=MODEL, zero_layers=(), substrate=None, layers=LAYERS,
                 revision=REVISION):
    generator = torch.Generator().manual_seed(seed)
    per_layer = [[0.0] * HIDDEN if index in zero_layers else [float(x) for x in torch.randn(HIDDEN, generator=generator)]
                 for index in range(layers)]
    vectors = vector_store.ConceptVectors(per_layer=per_layer)
    sidecar = vector_store.SteeringVectorSidecar(
        modelID=model, concept=name, stimulusSetHash=f'test:{name}', layerCount=layers, hiddenSize=HIDDEN,
        normsPerLayer=[vectors.norm(index) for index in range(layers)],
        extractionDate='2026-12-01T00:00:00Z', revision=revision)
    directory = Path(root) / 'runs' / '20261201T000000000-extract'
    vector_store.save(vectors, sidecar, str(directory), name)
    if substrate is not None:
        path = directory / f'{name}.json'
        document = json.loads(path.read_text())
        document['substrate'] = substrate
        path.write_text(json.dumps(document))
    return f'runs/{directory.name}/{name}'
