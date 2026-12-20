"""Bind battery scoring to a condition and explicit execution capabilities.

Backends load lazily; importing this module does not load a model runtime.
Injected callables use the same interface as generate and score_options.
"""
from __future__ import annotations

def battery_backends(model, model_id: str, injections, latent_edits=None, *,
                     generate_text=None, score_choices=None, reading=None):
    """The two scoring back-ends a battery item can use, bound to one
    condition's arming (2026-08-13 battery repair).

    ``generate_fn`` and ``choice_fn`` both take the battery's own
    :class:`battery.BatteryArming` — NOT the study manifest's rendering
    context — so a format-2 battery is scored identically under baseline,
    steering, and variant conditions, and the intervention is the only thing
    that differs. ``choice_fn`` goes through the answer-token logprob
    instrument (the stepped KV-cache path a study's categorical outcome
    endpoints use), so
    nothing is generated and the score cannot move with response length or
    format compliance. Split out so tests can fake both boundaries.

    ``latent_edits`` arms a TRUE SAE latent intervention for the condition
    being scored (2026-08-13 review finding 2). It is a SEPARATE mechanism
    from ``injections`` for the same reason it is separate everywhere else,
    and — exactly like ``_execute_condition``'s ``latent_kwargs`` — it is
    threaded as a keyword ONLY when non-empty, so every non-latent
    condition's ``generate``/``score_options`` call is byte-for-byte the call
    it was before this argument existed. Without it a latent arm's battery
    scored the UNSTEERED model and filed the result under the latent
    condition's name: a capability control that measured nothing.

    ``reading`` (issue #8) is the prompt reading ``choice_fn`` reads its
    prompt by: a study run's capability battery passes the run's, so a choice
    item is read as the run's generation reads it. Threaded, like
    ``latent_edits``, only when given; every other caller reads in a single
    pass, as before."""
    if generate_text is None:
        from .generate import generate as generate_text
    if score_choices is None:
        from .logprob import score_options as score_choices

    latent_kwargs = {"latent_edits": list(latent_edits)} if latent_edits else {}
    reading_kwargs = {"reading": reading} if reading is not None else {}

    def _generate(prompt: str, arming, **observation) -> str:
        # The arming's declared reasoning protocol, threaded like
        # ``latent_kwargs`` only when set (a format-1 reading armed by a
        # study that reasons): every other item's call is unchanged.
        reasoning = (arming.reasoning_kwargs()
                     if hasattr(arming, "reasoning_kwargs") else {})
        return generate_text(model, prompt, model_id=model_id,
                        max_tokens=arming.max_tokens, temperature=0.0,
                        injections=injections, **latent_kwargs,
                        prompt_mode=arming.prompt_mode,
                        system_prompt=arming.system_prompt,
                        qwen_thinking_enabled=arming.qwen_thinking_enabled,
                        **reasoning, **observation)

    def generate_fn(prompt: str, arming) -> str:
        return _generate(prompt, arming)

    # How a generated item's answer is read: the run's own rule
    # (``answer_reading.sampled_reader``), resolved once per arming. Only a
    # generation that reasons is asked for its sampled ids, so every other
    # item's ``generate`` call stays exactly what it was.
    readers: dict = {}
    takes_ids = _accepts_keyword(generate_text, "token_ids_out")

    def _reader_for(arming):
        from . import answer_reading, prompt_render
        effort = getattr(arming, "reasoning_effort", None)
        thinking = (bool(getattr(arming, "qwen_thinking_enabled", False))
                    or (isinstance(effort, str) and bool(effort)
                        and effort != prompt_render.REASONING_OFF))
        key = (arming.prompt_mode, thinking, arming.system_prompt, effort,
               getattr(arming, "reasoning_max_tokens", None))
        if key not in readers:
            readers[key] = answer_reading.sampled_reader(
                model, prompt_mode=arming.prompt_mode, thinking=thinking,
                system_prompt=arming.system_prompt, reasoning_effort=effort,
                reasoning_max_tokens=getattr(arming, "reasoning_max_tokens", None))
        return readers[key]

    def generate_reading(prompt: str, arming):
        """``(text, reading)`` — the reading None when the item is read from
        its text: a generation that does not reason, or a ``generate_text``
        that cannot hand back its sampled ids."""
        reader = _reader_for(arming) if takes_ids else None
        if reader is None:
            return _generate(prompt, arming), None
        token_ids: list = []
        text = _generate(prompt, arming, token_ids_out=token_ids)
        if not token_ids:
            return text, None
        return text, reader.read(text, token_ids, max_tokens=arming.max_tokens,
                                 prompt=prompt)

    def choice_fn(prompt: str, options, arming):
        result = score_choices(
            model, prompt, list(options), model_id=model_id,
            injections=injections, **latent_kwargs, **reading_kwargs,
            prompt_mode=arming.prompt_mode,
            system_prompt=arming.system_prompt,
            qwen_thinking_enabled=arming.qwen_thinking_enabled)
        return result.selected, result.probability

    def always_reasons(arming) -> bool:
        # A template that takes a level and has no off reasons whatever the
        # arming declares; the grader then reads its answer
        # (``battery._reads_reasoning``). A raw completion bypasses it.
        from .prompt_render import RAW_COMPLETION, template_always_reasons
        return (arming.prompt_mode != RAW_COMPLETION
                and template_always_reasons(model))

    generate_fn.always_reasons = always_reasons
    generate_fn.generate_reading = generate_reading
    return generate_fn, choice_fn


def _accepts_keyword(fn, name: str) -> bool:
    """Whether ``fn`` takes the keyword ``name`` (or any keyword): a
    ``generate`` double built against the narrow signature is never handed
    one it cannot take."""
    import inspect
    try:
        parameters = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == name or p.kind == p.VAR_KEYWORD for p in parameters)
