"""A study whose model revision is a branch, through the real offline loader.

Not a test module. One model id in a private Hugging Face cache holds two
small Llama snapshots, ``A`` and ``B``: one architecture and one tokenizer,
other weights. ``point`` moves ``refs/main`` from one to the other, which is
all that a moved branch is. Loading, extraction, the vector files, promotion,
and freeze are this engine's own; only the sweep's replies are scripted
(``test_sweep_promote._fake_generate``). The ``moved``, ``still``,
``movedWhileParked``, and ``split`` cases of ``recipe_sweep_workspace.py`` are these
workspaces, for the Mac's command line.
"""
from __future__ import annotations

import gc
import os
from contextlib import contextmanager

import recipe_sweep_workspace as w
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import generate as generate_module
from steerlab_server.experiment import paths, tasks
from steerlab_server.steering import model_loader
from test_sweep_promote import _fake_generate, _sweep_workspace

MODEL = "org/m"
A, B = "a1" * 20, "b2" * 20
SEEDS = {A: 0, B: 1}
#: A tag, and the short form of a commit that a download leaves a ref for.
SHORT = A[:12]


def _words(root) -> list[str]:
    """Every word of the study's stimuli, so the two poles read differently."""
    words = {"[PAD]", "[UNK]", "[EOS]"}
    folder = paths.concept_directory("fear", root)
    for name in sorted(os.listdir(folder)):
        with open(os.path.join(folder, name), encoding="utf-8") as handle:
            text = handle.read()
        words |= set("".join(c if c.isalnum() else " " for c in text).split())
    return sorted(words)


def _repository(hub: str) -> str:
    return os.path.join(hub, "models--" + MODEL.replace("/", "--"))


def build_cache(hub: str, words: list[str]) -> None:
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    backend = Tokenizer(WordLevel({word: i for i, word in enumerate(words)},
                                  unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]",
                                        eos_token="[EOS]", unk_token="[UNK]")
    for commit, seed in SEEDS.items():
        folder = os.path.join(_repository(hub), "snapshots", commit)
        torch.manual_seed(seed)
        LlamaForCausalLM(LlamaConfig(
            vocab_size=len(words), hidden_size=8, intermediate_size=16,
            num_hidden_layers=4, num_attention_heads=1, num_key_value_heads=1,
            max_position_embeddings=1024, pad_token_id=words.index("[PAD]"),
            eos_token_id=words.index("[EOS]"))).save_pretrained(folder)
        tokenizer.save_pretrained(folder)
    point(hub, SHORT, A)


def point(hub: str, ref: str, commit: str) -> None:
    """Make ``ref`` name ``commit``, as a download of a moved branch does."""
    folder = os.path.join(_repository(hub), "refs")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, ref), "w", encoding="utf-8") as handle:
        handle.write(commit)


class Branch:
    """The study ``s`` of ``root`` and the cache its model is loaded from.
    ``loaded`` is the commit each load really read, by the model's own
    weights, not by what it was asked for. ``precision`` is what a load runs in."""

    precision = "float32"

    def __init__(self, root, hub, monkeypatch, revision="main"):
        self.root, self.hub, self.loaded = str(root), str(hub), []
        os.makedirs(self.root, exist_ok=True)
        monkeypatch.setenv("HF_HUB_CACHE", self.hub)
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        import huggingface_hub.constants
        import transformers.utils.hub
        for module in (huggingface_hub.constants, transformers.utils.hub):
            for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
                if hasattr(module, name):
                    monkeypatch.setattr(module, name, self.hub)
            if hasattr(module, "HF_HUB_OFFLINE"):
                monkeypatch.setattr(module, "HF_HUB_OFFLINE", True)
        monkeypatch.setattr(generate_module, "generate", _fake_generate())
        _sweep_workspace(self.root, "s", revision=revision)
        build_cache(self.hub, _words(self.root))
        self._weights = {self._first(self._read(c)): c for c in SEEDS}
        self.point(A)

    @staticmethod
    def _first(model) -> float:
        return float(next(model.parameters()).detach().flatten()[0])

    def _read(self, commit):
        from transformers import LlamaForCausalLM
        return LlamaForCausalLM.from_pretrained(
            os.path.join(_repository(self.hub), "snapshots", commit))

    def point(self, commit, ref="main"):
        point(self.hub, ref, commit)

    @contextmanager
    def provider(self, model_id, revision):
        model = model_loader.load(model_id, revision, device="cpu", dtype=self.precision)
        first = self._first(model.model)
        self.loaded.append(self._weights[min(self._weights, key=lambda w: abs(w - first))])
        try:
            yield model
        finally:
            del model
            gc.collect()

    def sweep(self) -> str:
        return os.path.basename(tasks.sweep(
            "s", self.root, model_provider=self.provider, log=w.quiet))

    def split_sweep(self, monkeypatch) -> str:
        """A sweep whose load reads the tokenizer at ``A`` and the model at
        ``B``: the branch moves in between."""
        real = model_loader._model_factory

        def moved(*args, **kwargs):
            self.point(B)
            return real(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(model_loader, "_model_factory", moved)
            return self.sweep()

    def parked_sweep(self, monkeypatch, between) -> str:
        """Parked after its first strength, ``between(run directory)``, resumed."""
        return w.parked_sweep(self.root, "s", monkeypatch, between, self.provider)

    def extract(self) -> str:
        return os.path.basename(tasks.extract(
            "s", self.root, model_provider=self.provider, log=w.quiet))

    def pin(self, revision) -> None:
        """What ``experiment pin-revision`` does to a draft."""
        es.set_model_revision("s", revision, self.root)
