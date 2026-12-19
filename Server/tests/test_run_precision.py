"""The precision `auto` means, in one place (external review 2026-12-18, R5).

A plan sized a load at the precision the checkpoint is stored in while the
loader picked one by device. These hold the two to one policy.
"""
import subprocess
import sys

import pytest

from steerlab_server.steering import model_loader, run_precision

MODELS = ('org/some-model', 'google/gemma-3-4b-it', None)


@pytest.mark.parametrize('device', ['cuda', 'cuda:0', 'cuda:3', 'mps', 'cpu'])
@pytest.mark.parametrize('model_id', MODELS)
@pytest.mark.parametrize('mps_bfloat16', [True, False])
def test_a_plan_counts_the_precision_the_loader_loads(monkeypatch, device, model_id, mps_bfloat16):
    monkeypatch.setattr(model_loader, '_mps_supports_bfloat16', lambda: mps_bfloat16)
    planned, unknown = run_precision.planned('auto', device, model_id)
    assert unknown is None
    assert planned == model_loader.default_dtype(device, model_id)
    assert planned in run_precision.BYTES


def test_the_policy_by_device():
    assert run_precision.default_dtype('cuda') == run_precision.default_dtype('cuda:1') == 'bfloat16'
    assert run_precision.default_dtype('cpu') == 'float32'
    assert run_precision.default_dtype('mps', 'org/other') == 'float16'
    assert run_precision.default_dtype('mps', 'google/gemma-3-27b-it', mps_bfloat16=lambda: True) == 'bfloat16'
    assert run_precision.default_dtype('mps', 'google/gemma-3-27b-it', mps_bfloat16=lambda: False) == 'float32'


def test_a_named_precision_is_the_answer_whatever_the_device():
    for device in (None, 'auto', 'cuda', 'cpu', 'mps'):
        assert run_precision.planned('float32', device) == ('float32', None)
        assert run_precision.planned('bfloat16', device, 'google/gemma-3-4b-it') == ('bfloat16', None)


@pytest.mark.parametrize('device', [None, '', 'auto'])
@pytest.mark.parametrize('requested', [None, '', 'auto'])
def test_automatic_precision_with_no_device_is_not_known_where_a_plan_is_made(device, requested):
    assert run_precision.planned(requested, device, 'org/m') == (None, run_precision.NO_DEVICE)
    assert 'names no device' in run_precision.unresolved_sentence(run_precision.NO_DEVICE)


def test_what_cannot_be_asked_is_not_guessed():
    """Gemma 3 on an Apple GPU is bfloat16 or float32 by the torch build.
    With no answer, the plan has none either."""
    assert run_precision.default_dtype('mps', 'google/gemma-3-4b-it') is None
    assert run_precision.planned('auto', 'mps', 'google/gemma-3-4b-it', mps_bfloat16=lambda: None) == (
        None, run_precision.NO_PROBE)
    assert 'bfloat16 or float32' in run_precision.unresolved_sentence(run_precision.NO_PROBE)


def test_the_policy_loads_no_torch():
    """A plan is made where no model is loaded, by a client that may have no
    engine installed."""
    code = ('import sys; from steerlab_server.steering import run_precision as r; '
            "assert r.planned('auto', 'cuda') == ('bfloat16', None); "
            "assert r.planned('auto', None)[0] is None; "
            "raise SystemExit(1 if 'torch' in sys.modules else 0)")
    assert subprocess.run([sys.executable, '-c', code]).returncode == 0


@pytest.mark.parametrize("named, size", [
    ("bfloat16", 2), ("torch.bfloat16", 2), ("float16", 2), ("torch.float16", 2),
    ("float32", 4), ("torch.float32", 4), (" float32 ", 4),
    (None, None), ("", None), ("torch.", None), ("float64", None), ("float8_e4m3fn", None),
])
def test_a_stored_precision_is_read_one_way_and_never_guessed(named, size):
    """One reading for every estimate that sizes a checkpoint in memory. No
    precision, or one that is not known, has no size: None, never a default
    (external review 2026-12-18, C6)."""
    assert run_precision.stored_bytes(named) == size
