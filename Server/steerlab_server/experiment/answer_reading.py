"""The ANSWER of one generation, told apart from its reasoning once.

A generation's recorded ``output`` is everything the model wrote: under a
reasoning study that is a reasoning block and then the answer, in one string.
Every reader that scores what the model ANSWERED — the categorical choice,
the numeric parsers, generated-text battery grading, the paired judge's two
sides, the deferred judging packets, and the re-read of stored choices —
reads the answer this module derives, never the whole string. A reader that
took the whole string read the reasoning as the answer: ``NO because …``
followed by the answer ``YES`` parsed as NO, and a reply with no answer at
all earned whatever its reasoning mentioned first.

What this module never does:

* change ``output`` or the sampled ids. The reading is ADDED beside them
  (``answer``, ``answerStatus`` on a record), so the literal record is kept;
* touch a generation that did not reason. A study whose reasoning is off
  reads its whole reply as the answer exactly as it always did, even when
  the text happens to contain a ``<think>`` tag;
* change what the text metrics (``wordCount``, ``distinct2``,
  ``markerDensity``) or the reader scores (``readerScores``) measure. They
  were computed over the whole output for every completed study, and they
  still are; their scope is stated in CONDUCTING-A-STUDY and CLI-REFERENCE.

THE RULE, with the same meaning ``paired_judge.strip_leading_think_block``
and the panel runner document: only a LEADING reasoning block is reasoning.
A ``<think>`` aside after the answer, or a literal tag inside the visible
answer, is content and survives into the answer.

* With the sampled ids in hand (a live generation), the boundary is the true
  one: the first ``</think>`` id (``truncation_gate.think_close_token_id``)
  for a block the prompt or the model opened, or the token that opens the
  first visible message for a model that writes its reasoning as a separate
  message (``reasoning_channel``). A generation whose ids never cross it
  wrote no answer.
* With text alone (a stored record), the shared splitter
  (``reasoning_split.split``) finds the block, and the record's own facts
  settle what text cannot: its ``finishReason`` (a reply cut off inside its
  reasoning has no answer) and, when known, whether the prompt opened the
  block (then a reply with no tag at all is all reasoning).

THE STATUS (``answerStatus``), one of:

* ``answered`` — an answer follows the reasoning (or the model, asked to
  reason, wrote none and answered directly);
* ``noAnswer`` — the model stopped without writing an answer: its block
  closed with nothing after it, or it ended inside its reasoning;
* ``cutOffInReasoning`` — a token cap ended the generation before its
  reasoning closed.

Only ``answered`` carries an answer. A reply without one is never a parsed
choice and never earns credit, whatever its finish reason was.

Swift twin: ``AnswerReading`` in ``Sources/ExperimentKit/AnswerReading.swift``,
pinned to this module by ``Tests/Fixtures/cross-engine/answer-reading.json``.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import prompt_render, reasoning_split, truncation_gate

#: The record keys this module adds to a reasoning generation's record.
ANSWER_KEY = "answer"
STATUS_KEY = "answerStatus"

ANSWERED = "answered"
NO_ANSWER = "noAnswer"
CUT_OFF_IN_REASONING = "cutOffInReasoning"
STATUSES: tuple[str, ...] = (ANSWERED, NO_ANSWER, CUT_OFF_IN_REASONING)


@dataclass(frozen=True)
class AnswerReading:
    """One generation, read once. ``status`` is None for a generation that
    did not reason: then ``answer`` is the whole output and nothing was
    split."""

    answer: str | None
    reasoning: str | None
    status: str | None

    @property
    def structured(self) -> bool:
        return self.status is not None

    @property
    def has_answer(self) -> bool:
        return self.answer is not None

    def text(self) -> str:
        """What a reader that scores the answer reads: the answer, or the
        empty string when there is none."""
        return self.answer if self.answer is not None else ""

    def record_fields(self) -> dict:
        """The keys a record carries, empty for an unstructured reading so a
        study whose reasoning is off keeps its record bytes."""
        if self.status is None:
            return {}
        return {ANSWER_KEY: self.answer, STATUS_KEY: self.status}


def unstructured(output) -> AnswerReading:
    return AnswerReading(answer=output if isinstance(output, str) else "",
                         reasoning=None, status=None)


def _answered(answer: str, reasoning: str | None) -> AnswerReading:
    if not reasoning_split.strip_space(answer):
        return AnswerReading(answer=None, reasoning=reasoning, status=NO_ANSWER)
    return AnswerReading(answer=answer, reasoning=reasoning, status=ANSWERED)


def _unanswered(reasoning: str | None, finish_reason) -> AnswerReading:
    cut = (isinstance(finish_reason, str)
           and finish_reason in truncation_gate.CUT_OFF_REASONS)
    return AnswerReading(answer=None, reasoning=reasoning,
                         status=CUT_OFF_IN_REASONING if cut else NO_ANSWER)


def _boundary_index(token_ids, *, think_close_id=None, boundary_factory=None):
    """Where the reasoning ends in the sampled ids: the index of the token
    that closes it, -1 when the generation started past it, None when the ids
    never cross it."""
    ids = [int(i) for i in token_ids]
    if boundary_factory is not None:
        boundary = boundary_factory()
        if boundary.closed:
            return -1
        return next((i for i, t in enumerate(ids) if boundary.observe(t)), None)
    close = int(think_close_id)
    return next((i for i, t in enumerate(ids) if t == close), None)


def read(output, *, reasoning: bool, finish_reason=None,
         opens_in_prompt: bool | None = None, token_ids=None,
         think_close_id: int | None = None, boundary_factory=None,
         decode=None) -> AnswerReading:
    """The answer, the reasoning, and the answer status of one generation.

    ``reasoning`` says whether the generation was asked to reason (or ran on
    a template that always does); False reads the whole output as the answer,
    unchanged. ``token_ids`` with ``think_close_id`` or ``boundary_factory``
    (a ``reasoning_channel.boundary_factory``) gives the true boundary;
    ``decode(ids) -> str`` decodes the answer ids when the text carries no
    closing tag where the ids do."""
    text = output if isinstance(output, str) else ""
    if not reasoning:
        return unstructured(text)
    found = reasoning_split.split(text)
    ids = list(token_ids or ())
    if ids and (boundary_factory is not None or think_close_id is not None):
        at = _boundary_index(ids, think_close_id=think_close_id,
                             boundary_factory=boundary_factory)
        if at is None:
            # The ids never left the reasoning. One exception: a model whose
            # prompt did NOT open the block, and which wrote no block of its
            # own, answered directly.
            if (boundary_factory is None and opens_in_prompt is False
                    and found.state == reasoning_split.NONE):
                return _answered(text, None)
            return _unanswered(
                found.reasoning if found.reasoning is not None else text,
                finish_reason)
        if found.state == reasoning_split.CLOSED:
            return _answered(found.answer, found.reasoning)
        if boundary_factory is not None:
            # A message-channel generation whose first message was the
            # answer: no reasoning block was written, and the text is the
            # answer.
            return _answered(text, None)
        if decode is not None:
            return _answered(decode(ids[at + 1:]), None)
        return _answered(found.answer, found.reasoning)
    # Text alone.
    if found.state == reasoning_split.CLOSED:
        return _answered(found.answer, found.reasoning)
    if found.state == reasoning_split.UNCLOSED:
        return _unanswered(found.reasoning, finish_reason)
    if opens_in_prompt is True or finish_reason == truncation_gate.FINISH_LENGTH_IN_REASONING:
        return _unanswered(text, finish_reason)
    return _answered(text, None)


# --- live generations ---------------------------------------------------------


@dataclass(frozen=True)
class LiveReader:
    """How one arm's generations are read, resolved once per arm from the
    loaded model: whether they reason, and where their reasoning ends in the
    sampled ids."""

    model: object
    prompt_mode: str
    think_close_id: int | None
    boundary_factory: object
    decode: object

    def opens_in_prompt(self, prompt: str, *, transcript=None,
                        system_prompt: str | None = None,
                        reasoning_effort: str | None = None) -> bool | None:
        """Whether the prompt this item renders ends inside an open reasoning
        block, read from the render itself; None when it cannot be rendered
        here (a test double), which leaves the decision to the text."""
        if self.boundary_factory is not None:
            return None
        try:
            rendered = prompt_render.render_for_generation(
                self.model.tokenizer, prompt, model_id=self.model.model_id,
                transcript=transcript, prompt_mode=self.prompt_mode,
                system_prompt=system_prompt, qwen_thinking_enabled=True,
                reasoning_effort=reasoning_effort)
        except Exception:  # noqa: BLE001 - unrenderable here: read by text
            return None
        return reasoning_split.opens_reasoning(rendered.text)

    def read(self, output, *, token_ids=None, finish_reason=None,
             opens_in_prompt: bool | None = None) -> AnswerReading:
        return read(output, reasoning=True, finish_reason=finish_reason,
                    opens_in_prompt=opens_in_prompt, token_ids=token_ids,
                    think_close_id=self.think_close_id,
                    boundary_factory=self.boundary_factory, decode=self.decode)


def live_reader(model, *, prompt_mode: str, thinking: bool) -> LiveReader | None:
    """The reader for one arm, or None when its generations do not reason:
    the arm declares no reasoning and its template does not reason anyway
    (``prompt_render.template_always_reasons``, which a raw completion never
    reaches). None keeps every such arm's records exactly as they were."""
    raw = prompt_mode == prompt_render.RAW_COMPLETION
    if not thinking and (raw or not prompt_render.template_always_reasons(model)):
        return None
    from . import reasoning_channel
    tokenizer = getattr(model, "tokenizer", None)
    boundary = reasoning_channel.boundary_factory(model, prompt_mode)
    close_id = (truncation_gate.think_close_token_id(tokenizer)
                if boundary is None else None)
    decode = None
    if tokenizer is not None and hasattr(tokenizer, "decode"):
        def decode(ids):
            return tokenizer.decode(list(ids), skip_special_tokens=True)
    return LiveReader(model=model, prompt_mode=prompt_mode,
                      think_close_id=close_id, boundary_factory=boundary,
                      decode=decode)


# --- stored records -----------------------------------------------------------


def _effort_reasons(effort) -> bool:
    return isinstance(effort, str) and bool(effort) and effort != prompt_render.REASONING_OFF


def is_panel_turn(record: dict) -> bool:
    """A panel turn flattened into a run's records. Its ``output`` is already
    the answer the panel routed (``multi_agent.turn_text``); it is never split
    again."""
    return "reasoningStatus" in record or "turnID" in record


@dataclass(frozen=True)
class RunFacts:
    """What a completed run says about how its generations reasoned: the
    study's declared effort (``reasoningEffort``, or the legacy
    ``qwenThinkingEnabled``), and, when a probed capability record says so,
    whether its template opens the reasoning block in the prompt."""

    effort: str = prompt_render.REASONING_OFF
    opens_in_prompt: bool | None = None

    @classmethod
    def from_settings(cls, settings, *, opens_in_prompt: bool | None = None) -> "RunFacts":
        if not isinstance(settings, dict):
            return cls()
        return cls(effort=prompt_render.read_reasoning_effort(settings),
                   opens_in_prompt=opens_in_prompt)

    @classmethod
    def from_manifest(cls, manifest, *, opens_in_prompt: bool | None = None) -> "RunFacts":
        raw = getattr(manifest, "raw", None)
        if isinstance(raw, dict):
            return cls.from_settings(raw, opens_in_prompt=opens_in_prompt)
        effort = getattr(manifest, "reasoning_effort", None)
        return cls(effort=effort if isinstance(effort, str) else prompt_render.REASONING_OFF,
                   opens_in_prompt=opens_in_prompt)

    @classmethod
    def for_run(cls, settings, root: str | None = None) -> "RunFacts":
        """The facts of a run from its own settings (the manifest snapshot in
        its ``experiment.json``, or the manifest's dict), with whether its
        template opens the block in the prompt read from the workspace's
        probed capability record when there is one. Never raises: what
        cannot be read stays unknown, and the text decides."""
        if not isinstance(settings, dict):
            return cls()
        opens = None
        model_id = settings.get("modelID")
        if (isinstance(model_id, str) and model_id
                and settings.get("promptMode") != prompt_render.RAW_COMPLETION):
            try:
                from . import model_capabilities as mc
                found = mc.lookup(model_id, settings.get("modelRevision"), root)
                if found is not None and found.is_probed:
                    opens = found.think_open_in_prompt
            except Exception:  # noqa: BLE001 - unknown, as before
                opens = None
        return cls.from_settings(settings, opens_in_prompt=opens)

    def reasons(self, record: dict) -> bool:
        """Whether this record's generation reasoned: an agent arm by the
        level it ran at (``agentReasoningEffort``), every other arm by the
        study's effort. A panel turn is never read as reasoning here."""
        if not isinstance(record, dict) or is_panel_turn(record):
            return False
        agent = record.get("agentReasoningEffort")
        if isinstance(agent, str):
            return _effort_reasons(agent)
        return _effort_reasons(self.effort)


def of_record(record: dict, facts: RunFacts | None = None) -> AnswerReading:
    """A stored record's reading. A record this engine wrote under a
    reasoning study carries its own (``answerStatus``), read from the sampled
    ids when it was generated, and that wins. An older record is read by
    text, with its own ``finishReason``, under ``facts``; without facts, or
    for a study that did not reason, the whole output is the answer."""
    output = record.get("output") if isinstance(record, dict) else None
    status = record.get(STATUS_KEY) if isinstance(record, dict) else None
    if isinstance(status, str) and status in STATUSES:
        answer = record.get(ANSWER_KEY)
        if status != ANSWERED or not isinstance(answer, str):
            return AnswerReading(answer=None, reasoning=None,
                                 status=status if status != ANSWERED else NO_ANSWER)
        return AnswerReading(answer=answer, reasoning=None, status=ANSWERED)
    if facts is None or not facts.reasons(record):
        return unstructured(output)
    return read(output, reasoning=True,
                finish_reason=record.get(truncation_gate.RECORD_KEY),
                opens_in_prompt=facts.opens_in_prompt)


def answer_text(record: dict, facts: RunFacts | None = None) -> str:
    """What a reader that scores the answer reads from a stored record: the
    answer, the empty string when there is none, the whole output when the
    generation did not reason."""
    return of_record(record, facts).text()
