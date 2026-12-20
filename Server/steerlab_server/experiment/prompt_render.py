"""Render a prompt to token ids with family-specific handling (parallel to
Swift ``ExperimentTasks.userInput`` / ``qwenContext``).

**Chat-template parity with the Swift side is the #1 correctness risk** (see the
plan). The rules reproduced here, family-detected from the model id exactly as
Swift does:

- **Gemma 3** has *no system role*: system text is prepended to the first user
  turn (``system + "\\n\\n" + user``), and we rely on the HF chat template + a
  single ``add_special_tokens=False`` tokenize to avoid a double BOS.
- **Qwen3** disables thinking mode for studies: ``enable_thinking=False`` is
  passed to the chat template (chat mode), or `` /no_think`` is appended (raw
  completion), unless a non-off ``reasoningEffort`` is declared — then
  ``enable_thinking=True`` AND ``reasoning_effort=<value>`` go to the template
  (Qwen3.8's template reads the effort; Qwen3's ignores the extra variable,
  which is what makes the declared study reproducible on either).

Two prompt modes mirror ``ExperimentManifest.PromptMode``:
``chatAssistant`` (apply chat template, add generation prompt) and
``rawCompletion`` (no template; the bare/scaffolded text).

THE CAPABILITY RECORD (2026-09-05). The family rules above are no longer
substring tests on the model id: every predicate here reads a
:mod:`model_capabilities` record — the pinned template's PROBED answers to
"is there a system role", "is there a thinking switch", "which effort levels
does the template read" — passed explicitly by a caller that resolved one
from the workspace, or derived on the spot from the tokenizer in hand (the
template itself is the authority, memoized per template hash). With neither
(a test double, an authoring client with no tokenizer) the old id heuristics
answer, as a record that SAYS it is heuristic. Rendering passes ONLY the
template variables the record says the template reads.

THE REASONING EFFORT (2026-09-03). The Qwen-specific boolean
``qwenThinkingEnabled`` was replaced by ``reasoningEffort`` ∈ {off, low,
medium, xhigh}, on the study protocol and on a concept's
``extractionRendering`` alike. Every renderer here takes the effort; the old
boolean survives as a keyword alias (``qwen_thinking_enabled``) that means
``off``/``xhigh`` — because a manifest frozen under the old spelling with
thinking ON ran under the template's DEFAULT effort, which on Qwen3.8 is
``xhigh``. Callers that pass the effort pass it explicitly; callers that
never heard of it keep rendering exactly what they always did.
"""

from __future__ import annotations

from dataclasses import dataclass

CHAT_ASSISTANT = "chatAssistant"
RAW_COMPLETION = "rawCompletion"

#: The declared reasoning effort that means NO thinking block: today's
#: ``enable_thinking=False`` path, byte for byte.
REASONING_OFF = "off"
#: Thinking ON at the template's own default effort: ``enable_thinking=True``
#: and no ``reasoning_effort`` variable at all — the only non-off effort a
#: template with a thinking switch but no effort control can honour.
REASONING_ON = "on"
#: The closed vocabulary of ``reasoningEffort``, in the fixed cross-engine
#: order: off, on, then the probe candidates a template may accept
#: (``model_capabilities.EFFORT_CANDIDATES``). Which LEVELS a given model may
#: declare is the pinned template's answer, not the vocabulary's. Swift twin:
#: ``ReasoningEffort`` (SteeringKit).
REASONING_EFFORTS: tuple[str, ...] = (
    REASONING_OFF, REASONING_ON, "low", "medium", "high", "xhigh")
#: The vocabulary entries that name a LEVEL (a value of ``reasoning_effort``).
REASONING_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh")
#: What a legacy ``qwenThinkingEnabled: true`` means: the template's own
#: default effort, which is what every such study actually ran under.
LEGACY_THINKING_EFFORT = "xhigh"


@dataclass
class RenderedPrompt:
    text: str           # the rendered string (for logging/inspection)
    input_ids: list[int]  # token ids fed to the model
    prompt_token_count: int


def _is_gemma(model_id: str) -> bool:
    """The id heuristic, kept ONLY as the fallback inside
    ``model_capabilities.heuristic`` and for the family label."""
    return "gemma" in model_id.lower()


def _is_qwen(model_id: str) -> bool:
    return "qwen" in model_id.lower()


def capabilities_for(model_id: str, tokenizer=None, capabilities=None,
                     revision: str | None = None):
    """The capability record a renderer or gate reads, in precedence order:
    the one the caller resolved; else the tokenizer's own template (probed,
    memoized per template hash); else the id heuristic, which says so.
    Swift twin: ``PromptRendering.capabilities(for:)``."""
    if capabilities is not None:
        return capabilities
    from . import model_capabilities as mc
    if tokenizer is not None:
        return mc.for_tokenizer(tokenizer, model_id=model_id, revision=revision)
    return mc.effective(mc.heuristic(model_id, revision))


def has_thinking_mode(model_id: str, capabilities=None) -> bool:
    """Whether a non-off effort REACHES the pinned chat template — through a
    thinking switch (the record's ``thinkingSwitch``: Qwen3/Qwen3.8), or as a
    level on a template that has no switch (Muse Glimmer 1.5). Gemma 3 has
    neither — a non-off effort on it would reach nothing, so the declaration
    gates refuse it by name rather than letting a study look as if it
    reasoned. Swift twin: ``PromptRendering.hasThinkingMode``."""
    return capabilities_for(model_id, capabilities=capabilities).has_reasoning_mode


def resolve_reasoning_effort(reasoning_effort: str | None,
                             qwen_thinking_enabled: bool = False) -> str:
    """The effort a renderer applies: the declared value when one was passed,
    else the legacy boolean's meaning (``off`` / ``xhigh``)."""
    if reasoning_effort is None:
        return LEGACY_THINKING_EFFORT if qwen_thinking_enabled else REASONING_OFF
    if reasoning_effort not in REASONING_EFFORTS:
        raise ValueError(
            f"unknown reasoningEffort {reasoning_effort!r} — known: "
            + ", ".join(REASONING_EFFORTS))
    return reasoning_effort


class EffortUnrenderable(ValueError):
    """A declared effort the pinned template cannot take (rejected by the
    template). The declaration gates refuse it first; this is the render-time
    guard for a hand-edited manifest, typed so it is never a raw Jinja error
    from inside a run."""


def thinking_template_kwargs(model_id: str, effort: str, capabilities=None) -> dict:
    """The chat-template variables the effort becomes, for this template.

    ONLY the variables the record says the template reads. Nothing for a
    template without a thinking switch. ``off`` is exactly the kwargs every
    study has always rendered with (``enable_thinking=False``), so an off
    study's prompt bytes cannot move; ``on`` is ``enable_thinking=True``
    alone; a level adds ``reasoning_effort`` beside it when the template
    reads the variable and accepts the level — a level the template IGNORES
    renders as ``on`` (byte-identical to what such a template always
    produced, and the gates refuse declaring it anew), a level the template
    REJECTS raises :class:`EffortUnrenderable`. A heuristic record keeps the
    pre-record behaviour: every assumed level is passed through.

    AN EFFORT-ONLY TEMPLATE (2026-12-18: it reads ``reasoning_effort`` and
    has no switch) gets the level alone, never ``enable_thinking``. ``on`` is
    no variable at all — the template's own default. ``off`` has no render on
    such a template, so it becomes the LOWEST level the template accepts: the
    declaration gates refuse ``off`` on it for exactly that reason
    (:func:`effort_off_unavailable_reason`), and this is what an ungated
    caller (a chat turn, an extraction read) gets instead of the template's
    silent default.

    THE CLOCK. A template that reads ``current_date`` gets it empty, when the
    probe saw that an empty value writes no date (``Capabilities.clock_pin``),
    on every render and whatever the effort — otherwise the same manifest
    would render different prompt bytes each day.
    Swift twin: ``PromptRendering.thinkingContext``.
    """
    record = capabilities_for(model_id, capabilities=capabilities)
    return {**_effort_template_kwargs(model_id, effort, record),
            **record.clock_pin}


def _effort_template_kwargs(model_id: str, effort: str, record) -> dict:
    from . import model_capabilities as mc
    if record.effort_only:
        if effort == REASONING_ON:
            return {}
        if effort == REASONING_OFF:
            return {"reasoning_effort": record.lowest_accepted_effort}
        if record.effort_verdict(effort) == mc.REJECTED:
            raise EffortUnrenderable(effort_rejected_reason(effort, model_id, record))
        return {"reasoning_effort": effort}
    if not record.has_thinking_switch:
        return {}
    if effort == REASONING_OFF:
        return {"enable_thinking": False}
    if effort == REASONING_ON:
        return {"enable_thinking": True}
    verdict = record.effort_verdict(effort)
    if verdict == mc.REJECTED:
        raise EffortUnrenderable(effort_rejected_reason(effort, model_id, record))
    if verdict == mc.IGNORED or (verdict is None and record.effort_variable_read is False):
        return {"enable_thinking": True}
    return {"enable_thinking": True, "reasoning_effort": effort}


# --- the declared reasoning protocol (manifest keys and their rules) ---------

#: Manifest / protocol key of the effort. Swift twin: `CodingKeys.reasoningEffort`.
REASONING_EFFORT_KEY = "reasoningEffort"
#: Manifest / protocol key of the reasoning block's own token cap.
REASONING_MAX_TOKENS_KEY = "reasoningMaxTokens"
#: The key this vocabulary replaced. READ (as off/xhigh) wherever no
#: ``reasoningEffort`` is present, so every manifest frozen under it keeps
#: loading and verifying unchanged; never written by a new declaration.
LEGACY_THINKING_KEY = "qwenThinkingEnabled"


def read_reasoning_effort(d: dict) -> str:
    """The effort a manifest dict declares.

    A NON-OFF ``reasoningEffort`` wins outright. Otherwise a legacy
    ``qwenThinkingEnabled: true`` still means the template's default effort
    (xhigh) — even beside an explicit ``off``, which every manifest created
    since the effort existed carries by default: the boolean is the OLDER,
    more deliberate declaration on such a document (a hand edit, or a
    pre-effort toggle written onto a fresh manifest), and reading it as off
    would silently drop a thinking mode the study asked for. The writers never
    leave both keys on a draft (``set_protocol`` drops the boolean). Then
    ``reasoningEffort`` as spelled, else off.

    A malformed value comes back VERBATIM (as a string) rather than being
    corrected: :func:`verify` names it, and silently reading ``"hgih"`` as off
    would be the exact misspelling-changes-the-measurement failure the closed
    vocabulary exists to prevent. Swift twin:
    ``ExperimentManifest.resolvedReasoningEffort``.
    """
    effort = d.get(REASONING_EFFORT_KEY)
    if effort is not None and str(effort) != REASONING_OFF:
        return str(effort)
    if bool(d.get(LEGACY_THINKING_KEY, False)):
        return LEGACY_THINKING_EFFORT
    return REASONING_OFF if effort is None else str(effort)


def read_reasoning_max_tokens(d: dict) -> int | None:
    """The declared reasoning budget, or None. A non-integer (or a bool, or
    a non-positive number) reads as None here and is named by
    :func:`reasoning_protocol_violations` — the same split
    ``truncation_gate.declared_threshold`` makes."""
    value = d.get(REASONING_MAX_TOKENS_KEY)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value


#: Refusal sentences shared VERBATIM with the Swift twin
#: (``ExperimentStore.setSamplingProtocol`` / ``modelOutputPinViolations``).
BUDGET_WITHOUT_EFFORT_REASON = (
    f"{REASONING_MAX_TOKENS_KEY} is declared but {REASONING_EFFORT_KEY} is "
    "off — the model generates no reasoning block to cap; declare a non-off "
    f"{REASONING_EFFORT_KEY} or drop the budget")


def unknown_effort_reason(value) -> str:
    return (f"unknown {REASONING_EFFORT_KEY} {value!r} — known: "
            + ", ".join(REASONING_EFFORTS))


def effort_without_budget_reason(effort: str) -> str:
    return (f"{REASONING_EFFORT_KEY} '{effort}' needs a "
            f"{REASONING_MAX_TOKENS_KEY} — the reasoning block's own token "
            "cap, declared and never defaulted; maxTokens stays the answer "
            "budget, counted from the token after </think>")


def effort_without_thinking_mode_reason(effort: str, model_id: str) -> str:
    return (f"{REASONING_EFFORT_KEY} '{effort}' declared for {model_id}, "
            "whose chat template has no thinking switch (enable_thinking "
            "changes nothing it renders) — the template would ignore it and "
            "the study would look as if it reasoned when it did not; declare "
            f"{REASONING_EFFORT_KEY} off")


def effort_off_unavailable_reason(model_id: str, capabilities) -> str:
    """``off`` on a template that takes an effort level and has no switch:
    nothing it renders means "do not reason"."""
    accepted = ", ".join(capabilities.usable_efforts) or "none"
    return (f"{REASONING_EFFORT_KEY} '{REASONING_OFF}' declared for {model_id}, "
            "whose chat template takes a reasoning-effort level and has no "
            "thinking switch (nothing it renders turns reasoning off) — the "
            "study would reason at the template's lowest level while its "
            f"manifest asserts {REASONING_OFF}; declare a level it accepts: "
            f"{accepted}")


def effort_ignored_reason(effort: str, model_id: str) -> str:
    """A level on a template that has the switch but never reads
    ``reasoning_effort`` (Qwen3-14B/-32B): the study would run at the
    template's default while its manifest asserted the level."""
    return (f"{REASONING_EFFORT_KEY} '{effort}' declared for {model_id}, "
            "whose chat template reads enable_thinking but ignores "
            "reasoning_effort — the study would run at the template's default "
            f"effort while its manifest asserts {effort}; declare "
            f"{REASONING_EFFORT_KEY} {REASONING_ON} (thinking at the "
            "template's default), or pin a model whose template reads the "
            "effort")


def effort_rejected_reason(effort: str, model_id: str, capabilities) -> str:
    accepted = ", ".join(capabilities.accepted_efforts) or "none"
    return (f"{REASONING_EFFORT_KEY} '{effort}' is rejected by the chat "
            f"template of {model_id} (the template raises on it) — accepted "
            f"levels: {accepted}; or declare {REASONING_EFFORT_KEY} "
            f"{REASONING_ON}")


def effort_unprobed_reason(effort: str, model_id: str, capabilities) -> str:
    """A level the record never judged — a heuristic record asked for a
    level the old family rule never assumed (``high``), or a probed record
    from an older candidate list."""
    accepted = ", ".join(capabilities.accepted_efforts) or "none"
    return (f"{REASONING_EFFORT_KEY} '{effort}' is not known to be accepted "
            f"by the chat template of {model_id} (record source "
            f"{capabilities.source}; accepted levels: {accepted}) — probe the "
            "template (model capabilities --probe) or declare a level it "
            "accepts")


def effort_assumed_advisory(effort: str, model_id: str) -> str:
    return (f"{REASONING_EFFORT_KEY} '{effort}' on {model_id} is ASSUMED "
            "accepted from the model id — no probed capability record; a "
            "template that ignores reasoning_effort would run at its default "
            "effort. Probe it: model capabilities --probe")


def system_prompt_unsupported_reason(model_id: str) -> str:
    return (f"a system prompt is declared for {model_id}, whose chat template "
            "has no way to deliver system text (it raises on, or drops, a "
            "system turn) — drop the system prompt, or write the frame into "
            "the task prompts yourself and say so in METHODS")


def malformed_budget_reason(value) -> str:
    return (f"{REASONING_MAX_TOKENS_KEY} must be a positive integer — got "
            f"{value!r}")


def always_reasons_instrument_reason(model_id: str) -> str:
    """An answer-token instrument on a template that always reasons. Swift
    twin: ``ReasoningEffort.alwaysReasonsInstrumentReason``."""
    return ("outcomeInstruments includes an answer-token instrument but the "
            f"chat template of {model_id} takes a reasoning-effort level and "
            "has no thinking switch, so the model always reasons before it "
            "answers — an answer-token instrument reads the first position "
            "after the prompt, where this model writes its reasoning, not "
            "its answer; use sampled answers")


class AnswerTokenUnscorable(ValueError):
    """An answer-token score was asked of a model whose template always
    reasons, under that template."""


def reasoning_protocol_violations(*, effort, reasoning_max_tokens,
                                  model_id: str, capabilities=None,
                                  raw_completion: bool = False) -> list[str]:
    """Every rule a declared reasoning protocol must satisfy, as the
    sentences both engines refuse with. ``effort`` and
    ``reasoning_max_tokens`` are the RAW declared values (None = absent).

    - the effort is in the closed vocabulary;
    - a non-off effort names a template with a thinking switch, or one that
      takes a level without a switch;
    - ``off`` names a template that can render off (an effort-only template
      cannot; a raw-completion study renders no template, so ``off`` is true
      of it and is not refused — ``raw_completion``);
    - a LEVEL names one the template accepts (``on`` needs only the switch;
      an ignored level is refused, a rejected one is refused, an assumed one
      — heuristic record — passes and is advised on elsewhere);
    - a non-off effort carries a positive-integer reasoning budget;
    - an off effort carries none.
    """
    problems: list[str] = []
    if effort is None:
        effort = REASONING_OFF
    if not isinstance(effort, str) or effort not in REASONING_EFFORTS:
        problems.append(unknown_effort_reason(effort))
        return problems
    if reasoning_max_tokens is not None and (
            isinstance(reasoning_max_tokens, bool)
            or not isinstance(reasoning_max_tokens, int)
            or reasoning_max_tokens < 1):
        problems.append(malformed_budget_reason(reasoning_max_tokens))
        return problems
    record = capabilities_for(model_id, capabilities=capabilities)
    if effort == REASONING_OFF:
        if reasoning_max_tokens is not None:
            problems.append(BUDGET_WITHOUT_EFFORT_REASON)
        if record.effort_only and not raw_completion:
            problems.append(effort_off_unavailable_reason(model_id, record))
        return problems
    if not record.has_reasoning_mode:
        problems.append(effort_without_thinking_mode_reason(effort, model_id))
    elif effort != REASONING_ON:
        problems += effort_level_violations(effort, model_id, record)
    if reasoning_max_tokens is None:
        problems.append(effort_without_budget_reason(effort))
    return problems


def effort_level_violations(effort: str, model_id: str, capabilities) -> list[str]:
    """The one rule about a LEVEL: the pinned template must accept it."""
    from . import model_capabilities as mc
    verdict = capabilities.effort_verdict(effort)
    if verdict in (mc.ACCEPTED, mc.ASSUMED):
        return []
    if verdict == mc.IGNORED:
        return [effort_ignored_reason(effort, model_id)]
    if verdict == mc.REJECTED:
        return [effort_rejected_reason(effort, model_id, capabilities)]
    return [effort_unprobed_reason(effort, model_id, capabilities)]


def reasoning_protocol_advisories(*, effort, model_id: str,
                                  capabilities=None) -> list[str]:
    """Non-blocking notes beside a declaration the gates accepted: a level
    ASSUMED from a heuristic record, and — only when the record DECIDED
    something, i.e. a non-off effort is declared — the record's own
    advisories (heuristic source, a stand-in revision). A study that reasons
    not at all is not nagged about a record it never read."""
    record = capabilities_for(model_id, capabilities=capabilities)
    notes: list[str] = []
    if not isinstance(effort, str):
        return notes
    # What a template with these facts does to EVERY render, said once
    # beside any declaration on it — off included, because the clock and the
    # reasoning channel do not depend on the effort.
    notes += record_render_notes(model_id, record)
    if effort == REASONING_OFF:
        return notes
    if effort in REASONING_LEVELS:
        from . import model_capabilities as mc
        if record.effort_verdict(effort) == mc.ASSUMED:
            notes.append(effort_assumed_advisory(effort, model_id))
    notes += [a for a in record.advisories if a not in notes]
    return notes


def record_render_notes(model_id: str, capabilities) -> list[str]:
    """The notes a template's optional facts earn (none for a template
    without them): the clock it would read, and the reasoning messages the
    decode rewrites. Swift twin: ``ReasoningEffort.recordRenderNotes``."""
    notes: list[str] = []
    clock = capabilities.clock_variable
    if clock:
        if clock.get("emptyOmits") is True:
            notes.append(
                f"the chat template of {model_id} writes today's date into "
                f"the prompt unless {clock.get('name')} is given — it is "
                "rendered empty, so the prompt carries no date and its bytes "
                "do not change with the day")
        else:
            notes.append(
                f"the chat template of {model_id} writes today's date into "
                f"the prompt, and an empty {clock.get('name')} does not "
                "remove it — the rendered prompt changes with the day; write "
                "the date you mean into the system prompt and say so in "
                "METHODS")
    channel = capabilities.reasoning_channel
    if channel:
        notes.append(
            f"{model_id} writes its reasoning as a separate message "
            f"({channel.get('reasoningHeader')}) before its answer "
            f"({channel.get('answerHeader')}), not inside <think> tags — the "
            "generation record carries that reasoning as a leading "
            "<think>…</think> block, so the answer is read the same way as "
            "any other reasoning model's")
    return notes


def template_always_reasons(model) -> bool:
    """Whether this LOADED model's template reasons whatever is declared: it
    takes an effort level and has no switch, so an ``off`` render still
    reasons (at the template's lowest level). Read from the loaded
    tokenizer's own template, probed; False when there is none to probe. The
    panel runner asks, so that such a seat's turn is split like any thinking
    seat's and its reasoning is never passed on. Swift twin: the
    ``alwaysReasons`` line of ``MultiAgentRunner.turnReasoning``."""
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        return False
    try:
        record = capabilities_for(
            getattr(model, "model_id", "") or "", tokenizer=tokenizer,
            revision=getattr(model, "revision", None))
    except Exception:  # noqa: BLE001 - unprobeable here
        return False
    return bool(record.is_probed and record.effort_only)


def has_system_role(model_id: str, capabilities=None) -> bool:
    """Whether the pinned chat template has a SYSTEM ROLE — the record's
    ``systemRole == systemTurn``.

    The capability :func:`render` branches on, named so authoring surfaces can
    ask it without re-deriving the rule: True means a declared system prompt
    is inserted as a genuine system turn, False means the SAME text is
    prepended to the first user turn (``system + separator + user``, the
    separator the probe recorded) because the template has nowhere else to
    put it. Either way it reaches the model — which is the property
    ``set-system-prompt`` reports — unless the record says ``unsupported``,
    which :func:`system_prompt_violations` refuses. Swift twin:
    ``PromptRendering.hasSystemRole``.
    """
    return capabilities_for(model_id, capabilities=capabilities).has_system_role


def system_prompt_delivery(model_id: str, prompt_mode: str,
                           capabilities=None) -> str:
    """How a declared system prompt reaches the model: ``promptPrepend``
    (rawCompletion renders no template at all), ``systemTurn``,
    ``prependedToFirstUserTurn``, or ``undeliverable``."""
    if prompt_mode == RAW_COMPLETION:
        return "promptPrepend"
    record = capabilities_for(model_id, capabilities=capabilities)
    if record.has_system_role:
        return "systemTurn"
    if record.system_prompt_deliverable:
        return "prependedToFirstUserTurn"
    return "undeliverable"


def system_prompt_violations(*, system_prompt, model_id: str, prompt_mode: str,
                             capabilities=None) -> list[str]:
    """The one rule about a system prompt: under a chat template, the
    template must be able to deliver it."""
    if not (system_prompt or "").strip():
        return []
    if system_prompt_delivery(model_id, prompt_mode, capabilities) == "undeliverable":
        return [system_prompt_unsupported_reason(model_id)]
    return []


class SystemRoleUnsupported(ValueError):
    """Render-time guard for a system prompt on a template the record marks
    ``unsupported`` — the declaration gates refuse it first."""


def fold_system_prompt(system: str, user: str, capabilities) -> str:
    """The fold a template without a system role gets: the probe-recorded
    separator (``"\n\n"`` on Gemma 3 and under the heuristic)."""
    separator = capabilities.fold_separator
    if separator is None:
        separator = "\n\n"
    return system + separator + user


# --- Conversation-structure constraints (per vendored family) -----------------

@dataclass(frozen=True)
class ConversationConstraints:
    """What a family's chat template refuses at render time.

    Determined EMPIRICALLY against the pinned tokenizers (2026-07-13, all
    eight cached models — see ``test_seeded_turns.py``'s live-template check,
    which fails loudly if a re-vendored template drifts from this table):

    - **Gemma 3** (``google/gemma-3-4b-it`` + all mlx-community 4b/12b/27b):
      the template's role loop raises ``jinja2 TemplateError('Conversation
      roles must alternate user/assistant/user/assistant/...')`` for an
      assistant-first history AND for any consecutive same-role pair.
    - **Qwen3** (0.6B/4B/14B/32B): fully permissive — assistant-first and
      consecutive same-role histories all render.

    Swift twin: ``ExperimentTasks.conversationConstraints``.
    """
    requires_leading_user_turn: bool
    forbids_consecutive_same_role: bool

    def to_dict(self) -> dict:
        return {
            "requiresLeadingUserTurn": self.requires_leading_user_turn,
            "forbidsConsecutiveSameRole": self.forbids_consecutive_same_role,
        }


def conversation_constraints(model_id: str) -> ConversationConstraints:
    """Family constraints table (static per vendored family — both are pinned)."""
    if _is_gemma(model_id):
        return ConversationConstraints(
            requires_leading_user_turn=True,
            forbids_consecutive_same_role=True)
    return ConversationConstraints(
        requires_leading_user_turn=False,
        forbids_consecutive_same_role=False)


def family_label(model_id: str) -> str:
    """Short family label for constraint messages ("gemma-3", "qwen3", or the
    model id itself when the family is unrecognized). Swift twin:
    ``ExperimentTasks.familyLabel``."""
    lowered = model_id.lower()
    if "gemma" in lowered:
        return "gemma-3"
    if "qwen" in lowered:
        return "qwen3"
    return model_id


# --- Scripted study transcripts (the metacognition-study instrument) ----------
#
# A task-prompt item MAY carry a `transcript` — a scripted multi-turn
# conversation (researcher-authored assistant turns included: "words in the
# model's mouth") pinned as hashed stimulus data via the ordinary
# taskPromptsHash. The helpers below are the cross-engine data contract:
# validation rules AND their exact message strings must match the Swift twins
# in `ExperimentTasks` (pinned by the committed fixture
# `prompts/fixtures/transcript-validation/cases.json`).

TRANSCRIPT_ROLES = ("system", "user", "assistant")

TRANSCRIPT_RAW_COMPLETION_MESSAGE = (
    "task prompts include scripted transcripts but promptMode is "
    "rawCompletion — transcript items render through the chat template by "
    "definition; use chatAssistant")


def normalize_transcript(turns: list) -> list[dict]:
    """Normalized `{role, content}` turns (extra keys — e.g. a Playground
    export's `seeded` flag — are dropped): rendering must ignore them, and the
    RECORD copy of the transcript is identical across engines."""
    normalized = []
    for turn in turns or []:
        if not isinstance(turn, dict):
            normalized.append({"role": "", "content": ""})
            continue
        role = turn.get("role")
        content = turn.get("content")
        normalized.append({
            "role": role if isinstance(role, str) else "",
            "content": content if isinstance(content, str) else "",
        })
    return normalized


def transcript_schema_violation(turns: list, item_id: str) -> str | None:
    """First schema violation of one item's scripted transcript, or None.

    The rules (validated identically at load on BOTH engines): non-empty;
    roles from {system, user, assistant}; non-empty content per turn; at most
    one system turn, and only first; the FINAL turn must be `user` —
    generation produces the assistant's reply (a trailing assistant turn
    would be assistant-prefix continuation, out of scope v1).
    """
    turns = normalize_transcript(turns)
    if not turns:
        return (f"item '{item_id}': transcript is empty — a scripted "
                "transcript needs at least a final user turn")
    for index, turn in enumerate(turns):
        if turn["role"] not in TRANSCRIPT_ROLES:
            return (f"item '{item_id}': transcript turn {index + 1} has role "
                    f"'{turn['role']}' — allowed roles are system, user, "
                    "assistant")
        if not turn["content"].strip():
            return (f"item '{item_id}': transcript turn {index + 1} has "
                    "empty content")
    if any(t["role"] == "system" for t in turns[1:]):
        return (f"item '{item_id}': transcript may carry at most one system "
                "turn, and it must be first")
    final = turns[-1]["role"]
    if final == "assistant":
        return (f"item '{item_id}': transcript ends with an assistant turn — "
                "generation produces the assistant's reply to a final user "
                "turn; assistant-prefix continuation is out of scope for "
                "scripted-transcript studies (v1)")
    if final != "user":
        return (f"item '{item_id}': transcript must end with a user turn "
                "(generation produces the assistant's reply to it)")
    return None


def transcript_family_violation(turns: list, item_id: str,
                                model_id: str) -> str | None:
    """First family chat-template constraint the transcript violates, or None.

    Checked over the NON-SYSTEM turns (a leading system turn composes with —
    replaces — the study system prompt and is handled by the renderer's own
    family convention). Positions in messages are 1-based indices into the
    FULL transcript so the researcher can find the offending turns.
    """
    constraints = conversation_constraints(model_id)
    family = family_label(model_id)
    indexed = [(i, t) for i, t in enumerate(normalize_transcript(turns))
               if t["role"] != "system"]
    if constraints.requires_leading_user_turn and indexed \
            and indexed[0][1]["role"] == "assistant":
        return (f"item '{item_id}': {family}'s chat template requires the "
                "conversation to start with a user turn — this transcript "
                "starts with an assistant turn")
    if constraints.forbids_consecutive_same_role:
        for (i, a), (j, b) in zip(indexed, indexed[1:]):
            if a["role"] == b["role"]:
                return (f"item '{item_id}': {family}'s chat template requires "
                        "strict user/assistant alternation — transcript turns "
                        f"{i + 1} and {j + 1} are consecutive {a['role']} "
                        "turns")
    return None


def transcript_display_text(turns: list) -> str:
    """The record's display text for a transcript item without its own
    `text`/`prompt`: the final user turn (schema-validated to exist)."""
    turns = normalize_transcript(turns)
    return turns[-1]["content"] if turns else ""


def render_transcript(tokenizer, transcript: list, *, model_id: str,
                      prompt_mode: str = CHAT_ASSISTANT,
                      system_prompt: str | None = None,
                      qwen_thinking_enabled: bool = False,
                      reasoning_effort: str | None = None,
                      capabilities=None) -> RenderedPrompt:
    """Render one scripted-transcript study item through the model family's
    REAL chat template — the same :func:`render_messages` path the interactive
    Playground verified byte-parity for, so pinned stimulus bytes and the
    interactive instrument can never drift.

    System-prompt composition RULE (cross-engine): a transcript's own system
    turn REPLACES the study-level system prompt for that item — the transcript
    is the more specific declaration. (Swift twin:
    ``ExperimentTasks.transcriptMessages``.)
    """
    if prompt_mode == RAW_COMPLETION:
        raise ValueError("scripted transcripts require chatAssistant prompt mode")
    turns = normalize_transcript(transcript)
    system = system_prompt
    if turns and turns[0]["role"] == "system":
        system = turns[0]["content"]
        turns = turns[1:]
    return render_messages(
        tokenizer, turns, model_id=model_id, prompt_mode=CHAT_ASSISTANT,
        system_prompt=system, qwen_thinking_enabled=qwen_thinking_enabled,
        reasoning_effort=reasoning_effort, capabilities=capabilities)


class ChatTemplateConstraintError(ValueError):
    """A chat template refused the conversation at render time (e.g. Gemma's
    'Conversation roles must alternate…'). Subclasses ``ValueError`` so
    existing 400 translation still catches it; routes that catch it FIRST can
    return the structured ``detail()`` instead of a bare string."""

    def __init__(self, message: str, *, model_id: str, constraint: str = "roleOrder"):
        super().__init__(message)
        self.message = message
        self.model_id = model_id
        self.constraint = constraint

    def detail(self) -> dict:
        return {
            "message": self.message,
            "constraint": self.constraint,
            "modelID": self.model_id,
        }


def _constraint_kind(message: str) -> str:
    lowered = message.lower()
    if "role" in lowered or "alternate" in lowered or "user turn" in lowered:
        return "roleOrder"
    return "template"


def _apply_chat_template(tokenizer, chat, *, model_id: str, **kwargs) -> str:
    """``apply_chat_template`` with template-refusal translation: a jinja
    ``TemplateError`` (how templates' ``raise_exception`` surfaces) — or an
    alternation ``ValueError`` raised inside a template — becomes a
    :class:`ChatTemplateConstraintError`, never a raw 500 at the route."""
    try:
        import jinja2
        template_error: type[Exception] = jinja2.exceptions.TemplateError
    except ImportError:  # pragma: no cover - transformers depends on jinja2
        template_error = ()
    try:
        return tokenizer.apply_chat_template(chat, **kwargs)
    except ChatTemplateConstraintError:
        raise
    except template_error as exc:
        raise ChatTemplateConstraintError(
            str(exc), model_id=model_id,
            constraint=_constraint_kind(str(exc))) from exc
    except ValueError as exc:
        # Some templates/tokenizers raise the alternation refusal as a bare
        # ValueError; only translate messages that name a role-order problem —
        # anything else propagates unchanged.
        if _constraint_kind(str(exc)) == "roleOrder":
            raise ChatTemplateConstraintError(
                str(exc), model_id=model_id, constraint="roleOrder") from exc
        raise


def resolve_prompt_mode(prompt_mode: str | None) -> str:
    """The mode a generation renders AND decodes under, by the renderer's
    own rule: raw only when the mode says raw; every other value, None
    included, renders through the chat template (:func:`render` tests
    ``== RAW_COMPLETION`` and nothing else). Resolved once, so a reader of
    the output can never take a chat render for a raw one."""
    if prompt_mode == RAW_COMPLETION:
        return RAW_COMPLETION
    return prompt_mode or CHAT_ASSISTANT


def tokenizes_with_special_tokens(prompt_mode: str) -> bool:
    """Whether :func:`render` tokenizes its text WITH the tokenizer's own
    special tokens: a raw completion does (matching the Swift raw-text path,
    which adds them once), a chat render does not (the template already wrote
    them — the double-BOS guard). One rule, read by :func:`render` and by
    ``prompt_span``, which re-tokenizes the same text with offsets."""
    return prompt_mode == RAW_COMPLETION


def render(tokenizer, prompt: str, *, model_id: str,
           prompt_mode: str = CHAT_ASSISTANT, system_prompt: str | None = None,
           qwen_thinking_enabled: bool = False,
           add_generation_prompt: bool = True,
           reasoning_effort: str | None = None,
           capabilities=None) -> RenderedPrompt:
    """Render one prompt to token ids.

    ``add_generation_prompt`` exists for the EXTRACTION rendering path
    (``steering.extraction_rendering``), which may want the conversation
    rendered without the trailing generation prompt. Generation callers never
    pass it: the default reproduces the measured-generation render exactly,
    so this parameter cannot change what any existing caller does.

    ``reasoning_effort`` is the declared effort (see the module docstring);
    when None the legacy ``qwen_thinking_enabled`` boolean decides.
    ``capabilities`` is the model's capability record; when None the
    tokenizer's own template answers (:func:`capabilities_for`).
    """
    effort = resolve_reasoning_effort(reasoning_effort, qwen_thinking_enabled)
    record = capabilities_for(model_id, tokenizer, capabilities)
    system = (system_prompt or "").strip()
    has_system = bool(system)

    if prompt_mode == RAW_COMPLETION:
        text = prompt
        if has_system:
            text = system + "\n\n" + text
        if record.has_thinking_switch:
            # The soft switch of a ChatML thinking family, appended to raw
            # text exactly as before the record existed.
            text += " /no_think" if effort == REASONING_OFF else " /think"
        # Raw completion: tokenize as-is (special tokens per tokenizer default,
        # matching the Swift raw-text path which adds them once).
        ids = tokenizer(text, add_special_tokens=tokenizes_with_special_tokens(
            prompt_mode)).input_ids
        return RenderedPrompt(text=text, input_ids=list(ids), prompt_token_count=len(ids))

    # chatAssistant
    user = prompt
    messages: list[dict] = []
    if has_system:
        if record.has_system_role:
            messages.append({"role": "system", "content": system})
        elif record.system_prompt_deliverable:
            user = fold_system_prompt(system, user, record)  # no system role
        else:
            raise SystemRoleUnsupported(system_prompt_unsupported_reason(model_id))
    messages.append({"role": "user", "content": user})

    template_kwargs = thinking_template_kwargs(model_id, effort, record)

    text = _apply_chat_template(
        tokenizer, messages, model_id=model_id,
        tokenize=False, add_generation_prompt=add_generation_prompt,
        **template_kwargs)
    # The template already emits BOS/special markers; tokenize without adding a
    # second set (double-BOS guard, esp. for Gemma).
    ids = tokenizer(text, add_special_tokens=tokenizes_with_special_tokens(
        prompt_mode)).input_ids
    return RenderedPrompt(text=text, input_ids=list(ids), prompt_token_count=len(ids))


# --- the ASSISTANT VOICE (extraction only) -----------------------------------

#: The throwaway user turn the assistant-voice construction renders WITH and
#: then subtracts. It exists only because chat templates are written around a
#: conversation (Gemma 3's raises outright on an assistant-first history — see
#: :func:`conversation_constraints`), and it never reaches the model: the
#: rendered prefix that contains it is removed by string subtraction below.
#: A single ASCII letter, so no family's template can transform it.
ASSISTANT_VOICE_PROBE_TURN = "x"


class AssistantVoiceUnsupported(ValueError):
    """This family's chat template cannot express the assistant-voice render.

    Typed and carrying a repair, per house style — never a silent fallback to
    the user voice, which would answer a different question than the one the
    recipe declared.
    """


def render_assistant_turn(tokenizer, text: str, *, model_id: str,
                          qwen_thinking_enabled: bool = False,
                          reasoning_effort: str | None = None,
                          capabilities=None) -> RenderedPrompt:
    """Render one stimulus as the model's OWN OUTPUT — the assistant voice.

    THE EXACT RENDERED FORM. On Gemma 3 this produces, and nothing else::

        <bos><start_of_turn>model\\n{stimulus}<end_of_turn>\\n

    On a ChatML family (Qwen 3)::

        <|im_start|>assistant\\n{stimulus}<|im_end|>\\n

    — the template's own assistant-turn markers wrapping the stimulus, with NO
    preceding user content, and the family's BOS added exactly once by the
    tokenizer's defaults (the template's own BOS lives in the prefix this
    construction subtracts, so ``add_special_tokens=True`` restores one and
    only one).

    HOW, and why not otherwise. Chat templates are functions of a
    CONVERSATION, and most of them refuse an assistant-first one outright
    (Gemma 3 raises ``Conversation roles must alternate…``). Hand-writing the
    markers per family would be a SECOND rendering definition, which is the
    exact drift ``extractionRendering`` exists to make impossible. So the
    turn's markers are obtained from the template itself, by subtraction:

    1. render ``[user(probe)]`` with no generation prompt → ``prefix``;
    2. render ``[user(probe), assistant(stimulus)]`` with no generation
       prompt → ``full``;
    3. ``full`` begins with ``prefix`` — everything after it is precisely the
       assistant turn the template writes, markers included.

    Injecting real user content instead of subtracting the probe would
    confound the contrast the voice exists to isolate: the vector would carry
    whatever the user turn said. The probe never reaches the model.

    The Swift twin REFUSES this voice (``PromptRendering.assistantVoiceReason``):
    MLXLMCommon's tokenizer bridge exposes only the generation-prompt form of
    ``applyChatTemplate``, so step 1 is unavailable there and reconstructing it
    by token arithmetic holds for Gemma but breaks on Qwen3's thinking
    scaffold. A study that needs this voice extracts here.
    """
    template_kwargs = thinking_template_kwargs(
        model_id, resolve_reasoning_effort(reasoning_effort, qwen_thinking_enabled),
        capabilities_for(model_id, tokenizer, capabilities))
    probe = [{"role": "user", "content": ASSISTANT_VOICE_PROBE_TURN}]
    prefix = _apply_chat_template(
        tokenizer, probe, model_id=model_id, tokenize=False,
        add_generation_prompt=False, **template_kwargs)
    full = _apply_chat_template(
        tokenizer, probe + [{"role": "assistant", "content": text}],
        model_id=model_id, tokenize=False, add_generation_prompt=False,
        **template_kwargs)
    if not isinstance(prefix, str) or not isinstance(full, str) \
            or not full.startswith(prefix) or len(full) == len(prefix):
        raise AssistantVoiceUnsupported(
            f"the chat template for '{model_id}' does not render an assistant "
            "turn as a suffix of the conversation before it, so the "
            "assistant-voice construction cannot isolate the turn's own "
            "markers — repair: extract this concept with voice 'user', or "
            "with mode 'raw', and say in METHODS which voice the direction "
            "came from (never let a voice fall back silently: the two voices "
            "are different directions)")
    rendered = full[len(prefix):]
    # add_special_tokens=True, DELIBERATELY, and only here: the subtraction
    # above removed the template's own leading BOS along with the probe turn,
    # so the tokenizer's default re-adds exactly one. The user-voice path
    # keeps add_special_tokens=False because there the template's BOS survives.
    ids = tokenizer(rendered, add_special_tokens=True).input_ids
    return RenderedPrompt(text=rendered, input_ids=list(ids),
                          prompt_token_count=len(ids))


# --- RepE reader scaffolds ---------------------------------------------------

READER_RENDERING_CONVENTION = (
    "rawCompletion scaffold: no chat template, no system role, no family "
    "thinking suffix; tokenized by the extraction path (extractor.activations) "
    "with the tokenizer's default special tokens — single BOS added by the "
    "tokenizer, LAT token = final scaffold token")

#: The convention stamped into a CHAT-TEMPLATE-rendered reader artifact. This
#: is the reference implementation's ``user_tag``/``assistant_tag``
#: construction: the scaffold is the user turn's content and the family
#: template supplies every special token, so the final token is the generation
#: prompt's tail — exactly what ``rep_token=-1`` reads in
#: ``f"{user_tag} {instruction} {scenario} {assistant_tag}"``. Swift twin:
#: ``RepEReader.chatTemplateRenderingConvention``.
READER_CHAT_TEMPLATE_RENDERING_CONVENTION = (
    "chatTemplate scaffold: the rendered scaffold is the USER TURN's content "
    "and the family chat template supplies every special token (single BOS, "
    "turn markers, generation prompt); tokenized by the extraction path "
    "(extractor.activations) through PromptRendering — LAT token = final token "
    "of the generation prompt, the repo's assistant_tag position")

# Chat-template / special-token markers that must never appear in a reader
# scaffold. Under a RAW rendering the scaffold IS the whole token sequence, so
# an embedded BOS or turn marker is the double-BOS / hand-tokenized-template
# hazard; under a CHAT-TEMPLATE rendering the scaffold is the user turn's
# CONTENT, so an embedded marker forges a turn boundary inside a turn. Same
# list, two different reasons — see :func:`render_reader`.
_READER_FORBIDDEN_MARKERS = (
    "<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>",   # Gemma
    "<|im_start|>", "<|im_end|>", "<|endoftext|>",          # Qwen/ChatML
    "</s>",
)


def reader_rendering_convention(rendering=None) -> str:
    """The convention string for a declared reader rendering. Raw resolves to
    the byte-frozen :data:`READER_RENDERING_CONVENTION`, so a raw fit is
    byte-identical to every reader written before the option existed."""
    if rendering is None or getattr(rendering, "is_raw", True):
        return READER_RENDERING_CONVENTION
    return READER_CHAT_TEMPLATE_RENDERING_CONVENTION


def render_reader(text: str, *, model_id: str, rendering=None) -> str:
    """Family-aware pass for a RepE reader scaffold (measurement, not chat).

    **Under ``raw``** (the default, and every reader fitted before the
    rendering became declarable) reader scaffolds are **rawCompletion-style
    plain text**: the RepE LAT reader reads the hidden state at the scaffold's
    final token, so the rendered string must reach the model through exactly
    the tokenizer conventions the extractor uses (``extractor.activations``
    tokenizes with the tokenizer defaults — single BOS, no chat template).
    Family notes:

    - **Gemma**: no system role exists and the HF tokenizer adds BOS itself; a
      scaffold that embeds ``<bos>``/turn markers would double them.
    - **Qwen**: no `` /no_think`` suffix is appended (unlike the rawCompletion
      *generation* path) — nothing is generated, and appending it would move
      the LAT token off the scaffold's final position.

    **Under ``chatTemplate``** the family template IS the marker mechanism — it
    supplies BOS, the turn markers and the generation prompt exactly once, and
    the scaffold becomes the user turn's content. The double-BOS rationale
    above therefore does not apply and its refusal must not fire. What survives
    is a narrower hazard: a marker embedded in the CONTENT forges a turn
    boundary inside the turn, splitting the scaffold the model was meant to
    read as one unit and moving the LAT token off the generation prompt's tail.
    The manual-``<s>`` check is dropped there, because under a template a
    leading ``<s>`` in content is ordinary text, not a hand-written BOS.

    The convention actually applied is stamped into every reader artifact as
    ``renderingConvention`` (see :func:`reader_rendering_convention`).
    """
    del model_id  # both families share the plain-text contract today
    is_raw = rendering is None or getattr(rendering, "is_raw", True)
    for marker in _READER_FORBIDDEN_MARKERS:
        if marker in text:
            if is_raw:
                raise ValueError(
                    f"reader scaffold embeds special/chat-template marker {marker!r} — "
                    "scaffolds must be plain text; the tokenizer adds special tokens "
                    "exactly once (double-BOS / hand-tokenized-template hazard)")
            raise ValueError(
                f"reader scaffold embeds turn marker {marker!r} inside the user "
                "turn's content — under a chatTemplate rendering the template "
                "supplies the markers, so an embedded one forges a turn boundary "
                "and moves the LAT token off the generation prompt. Repair: write "
                "the scaffold as plain content and let the template do the framing")
    if is_raw and text.lstrip().startswith("<s>"):
        raise ValueError(
            "reader scaffold embeds a manual '<s>' BOS — the tokenizer adds it")
    return text


def render_for_generation(tokenizer, prompt: str, *, model_id: str,
                          transcript: list | None = None,
                          prompt_mode: str = CHAT_ASSISTANT,
                          system_prompt: str | None = None,
                          qwen_thinking_enabled: bool = False,
                          reasoning_effort: str | None = None) -> RenderedPrompt:
    """What a measured generation renders for one study item: the item's
    whole scripted ``transcript`` when it has one (whose own system turn
    replaces ``system_prompt``), else the prompt text.

    ONE function for the generation path (``generate.stream_generate``) and
    for anything that must know the length generation will read (the run's
    prompt-reading record), so the two cannot disagree. A transcript item's
    ``prompt`` is only its display text, the final user turn."""
    if transcript is not None:
        return render_transcript(
            tokenizer, transcript, model_id=model_id, prompt_mode=prompt_mode,
            system_prompt=system_prompt,
            qwen_thinking_enabled=qwen_thinking_enabled,
            reasoning_effort=reasoning_effort)
    return render(tokenizer, prompt, model_id=model_id, prompt_mode=prompt_mode,
                  system_prompt=system_prompt,
                  qwen_thinking_enabled=qwen_thinking_enabled,
                  reasoning_effort=reasoning_effort)


def render_messages(tokenizer, messages: list[dict], *, model_id: str,
                    prompt_mode: str = CHAT_ASSISTANT,
                    system_prompt: str | None = None,
                    qwen_thinking_enabled: bool = False,
                    continue_final_message: bool = False,
                    reasoning_effort: str | None = None,
                    capabilities=None) -> RenderedPrompt:
    """Render a multi-turn chat transcript for interactive server chat.

    Study runs intentionally stay on ``render``'s single-prompt path. This
    helper gives the remote Steering tab turn-level parity without pretending
    the whole transcript is one user message.

    Message dicts may carry extra provenance keys — notably ``seeded: true``
    on researcher-authored assistant turns (the metacognition instrument:
    "words in the model's mouth") and ``edited: true`` on generated turns the
    researcher altered afterwards. Rendering deliberately IGNORES them: a
    seeded or edited assistant turn must be byte-identical to a real one in
    the prompt the model sees; the flags live in the request/transcript
    RECORD only.

    With ``continue_final_message=True`` the final message must be an
    assistant turn; it is rendered as an INCOMPLETE turn (no end-of-turn
    marker, no new generation prompt) via transformers' own
    ``continue_final_message`` so generation continues it mid-turn.

    The scripted-transcript STUDY instrument renders through THIS function
    too (:func:`render_transcript`, reached from the unified run executor via
    ``generate``/``score_options``) — the same role-tagged path interactive
    chat uses — so pinned stimulus bytes and the interactive instrument can
    never drift.
    """
    cleaned: list[dict] = []
    for message in messages:
        role = str(message.get("role", "user")).strip() or "user"
        content = str(message.get("content", "")).strip()
        if role not in {"system", "user", "assistant"} or not content:
            continue
        cleaned.append({"role": role, "content": content})
    if continue_final_message:
        if not cleaned or cleaned[-1]["role"] != "assistant":
            raise ValueError(
                "continueFinalMessage requires the final message to be a "
                "non-empty assistant turn (the prefix the model continues)")
        if prompt_mode == RAW_COMPLETION:
            raise ValueError(
                "continueFinalMessage requires chatAssistant prompt mode — "
                "raw completion has no assistant turn to continue")
    record = capabilities_for(model_id, tokenizer, capabilities)
    if not cleaned:
        return render(tokenizer, "", model_id=model_id, prompt_mode=prompt_mode,
                      system_prompt=system_prompt,
                      qwen_thinking_enabled=qwen_thinking_enabled,
                      reasoning_effort=reasoning_effort, capabilities=record)
    if prompt_mode == RAW_COMPLETION:
        text = "\n".join(f"{m['role']}: {m['content']}" for m in cleaned)
        return render(tokenizer, text, model_id=model_id, prompt_mode=prompt_mode,
                      system_prompt=system_prompt,
                      qwen_thinking_enabled=qwen_thinking_enabled,
                      reasoning_effort=reasoning_effort, capabilities=record)

    system = (system_prompt or "").strip()
    chat = list(cleaned)
    if system:
        if record.has_system_role:
            if chat[0]["role"] != "system":
                chat.insert(0, {"role": "system", "content": system})
        elif record.system_prompt_deliverable:
            # No system role: the frame folds into the FIRST user turn with
            # the separator the probe recorded.
            for idx, message in enumerate(chat):
                if message["role"] == "user":
                    chat[idx] = {"role": "user",
                                 "content": fold_system_prompt(system, message["content"], record)}
                    break
            else:
                chat.insert(0, {"role": "user", "content": system})
        else:
            raise SystemRoleUnsupported(system_prompt_unsupported_reason(model_id))
    if not record.has_system_role:
        # A transcript's OWN system turn on a template without a system role:
        # fold it the same way rather than hand the template a turn it
        # cannot place (Gemma 3 raises on one).
        if chat and chat[0]["role"] == "system":
            own = chat.pop(0)["content"]
            if not record.system_prompt_deliverable:
                raise SystemRoleUnsupported(system_prompt_unsupported_reason(model_id))
            if chat and chat[0]["role"] == "user":
                chat[0] = {"role": "user",
                           "content": fold_system_prompt(own, chat[0]["content"], record)}
            else:
                chat.insert(0, {"role": "user", "content": own})

    template_kwargs = thinking_template_kwargs(
        model_id, resolve_reasoning_effort(reasoning_effort, qwen_thinking_enabled),
        record)
    if continue_final_message:
        # transformers renders the final assistant turn WITHOUT its
        # end-of-turn suffix and adds no generation prompt (sentinel-tag
        # algorithm; raises if the template transforms the final content
        # so the continuation would be dishonest).
        text = _apply_chat_template(
            tokenizer, chat, model_id=model_id,
            tokenize=False, add_generation_prompt=False,
            continue_final_message=True, **template_kwargs)
    else:
        text = _apply_chat_template(
            tokenizer, chat, model_id=model_id,
            tokenize=False, add_generation_prompt=True, **template_kwargs)
    ids = tokenizer(text, add_special_tokens=False).input_ids
    return RenderedPrompt(text=text, input_ids=list(ids), prompt_token_count=len(ids))
