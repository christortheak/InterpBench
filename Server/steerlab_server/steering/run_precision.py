"""The precision a model runs at when a request leaves it to the device.

One policy, read by the loader (``model_loader.default_dtype``) and by every
plan that sizes a load before it happens. A plan that read ``auto`` as "the
precision the checkpoint is stored in" refused a GPU the job would have fit
on: a float32 checkpoint loads in bfloat16 on CUDA, at half the size
(external review 2026-12-18, R5).

Nothing here imports torch: a plan is made where no model is loaded.
"""
from __future__ import annotations

#: Bytes per value, for the precisions a load can run at.
BYTES = {'bfloat16': 2, 'float16': 2, 'float32': 4}



def stored_name(value) -> str | None:
    """The precision a checkpoint's configuration names, without the library
    prefix some configurations write: ``torch.bfloat16`` and ``bfloat16``
    are one precision. None for no value."""
    if value is None:
        return None
    return str(value).strip().rsplit('.', 1)[-1] or None


def stored_bytes(value) -> int | None:
    """Bytes per parameter in a checkpoint stored at ``value``, or None when
    the configuration names no precision or one that is not in ``BYTES``.

    None is "not known", and an estimate that gets it says so. It is never
    replaced by a guess: a guessed two bytes counted a float32 checkpoint at
    twice its size in memory and refused a GPU that holds it (external
    review 2026-12-18, C6)."""
    return BYTES.get(stored_name(value))


def stored_names_of(document) -> list[str]:
    """Every stored precision a model's configuration names, each once and
    sorted: its language model's (``text_config``) and the whole model's,
    each under either spelling (``dtype``, and the older ``torch_dtype``).

    The parts are read apart, and neither spelling outranks the other. A
    reader that flattened the two parts first and then preferred one spelling
    let the whole model's ``torch_dtype`` beat the language model's
    ``dtype``, so the same checkpoint was sized two ways (external review
    2026-12-19, D7). More than one name is a checkpoint whose parts are
    stored differently; how much of it is in each the configuration does not
    say."""
    document = document if isinstance(document, dict) else {}
    text = document.get('text_config')
    named = {stored_name(part.get(key))
             for part in (text if isinstance(text, dict) else {}, document)
             for key in ('torch_dtype', 'dtype')}
    return sorted(name for name in named if name)


def listed(names) -> str:
    """``a``, ``a and b``, or ``a, b, and c``."""
    names = [str(name) for name in names]
    if len(names) < 3:
        return ' and '.join(names)
    return ', '.join(names[:-1]) + ', and ' + names[-1]


def least_weights_sentence(names) -> str:
    """What an estimate says when it counted a checkpoint whose parts name
    more than one stored precision at the least its weights can be."""
    return (f"The model's cached configuration names {len(names)} stored precisions for its parts "
            f'({listed(names)}) and does not say how much of the checkpoint is in each, so the weights are '
            'counted at the least they can be.')


def counted_at_least(estimate: dict, geometry) -> dict:
    """``estimate``, saying so where its weights are a lower bound: the
    geometry lists more than one stored precision (``storedDtypes``) and the
    estimate counted the weights."""
    names = (geometry or {}).get('storedDtypes')
    if not names or type(estimate.get('weightBytes')) is not int:
        return estimate
    return {**estimate, 'storedDtypes': list(names), 'weightBytesAre': 'lowerBound',
            'summary': estimate['summary'] + ' ' + least_weights_sentence(names)}


#: Why a plan cannot name the precision of an ``auto`` request.
NO_DEVICE = 'device'
NO_PROBE = 'mpsBfloat16'


def is_gemma3_repo(model_id: str | None) -> bool:
    if not model_id:
        return False
    lowered = model_id.lower()
    return 'gemma-3' in lowered or 'gemma3' in lowered


def default_dtype(device: str, model_id: str | None = None, *, mps_bfloat16=None) -> str | None:
    """The precision ``auto`` means on ``device``.

    CUDA gets bfloat16; CPU gets float32. Apple MPS usually takes float16,
    but Gemma 3 produces non-finite activations under float16 (its residual
    norms overflow that range), so it gets bfloat16, or float32 on a torch
    build whose MPS backend lacks bfloat16. Which of those two it is depends
    on the machine: ``mps_bfloat16`` is called to ask, and only then. With no
    answer (``None``, or no callable) the result is ``None``.
    """
    if device.startswith('cuda'):
        return 'bfloat16'
    if device == 'mps':
        if is_gemma3_repo(model_id):
            able = mps_bfloat16() if mps_bfloat16 is not None else None
            if able is None:
                return None
            return 'bfloat16' if able else 'float32'
        return 'float16'
    return 'float32'


def _this_machines_mps_bfloat16():
    """Ask the loader's own probe. An MPS plan is made on the machine that
    runs it, so its answer is the load's. ``None`` where the loader cannot
    be imported (a client with no engine installed)."""
    try:
        from . import model_loader
    except Exception:  # noqa: BLE001 - no engine here: the plan says "not known"
        return None
    return model_loader._mps_supports_bfloat16()


def planned(requested: str | None, device: str | None, model_id: str | None = None, *,
            mps_bfloat16=_this_machines_mps_bfloat16):
    """The precision a plan may count on, as ``(name, None)``, or
    ``(None, why)`` when the plan cannot know it.

    A named precision is the answer. ``auto`` is the device's choice, so a
    request that names no device has no answer here (``NO_DEVICE``): the
    engine picks the device where the job runs, and that may not be the
    machine the plan is made on.
    """
    if requested and requested != 'auto':
        return requested, None
    if not device or device == 'auto':
        return None, NO_DEVICE
    name = default_dtype(device, model_id, mps_bfloat16=mps_bfloat16)
    return (name, None) if name else (None, NO_PROBE)


def unresolved_sentence(why: str) -> str:
    """What a plan says when ``planned`` has no answer."""
    if why == NO_DEVICE:
        return ('The request leaves the precision to the device (dtype auto) and names no device, so the '
                'engine chooses both where the job runs: bfloat16 on a CUDA GPU, float32 on a CPU, and float16 '
                'on an Apple GPU (Gemma 3 takes bfloat16 there, or float32 where the build has none).')
    return ('The request leaves the precision to the device (dtype auto), and whether this machine\'s Apple GPU '
            'runs bfloat16 could not be asked here, so the precision is bfloat16 or float32.')
