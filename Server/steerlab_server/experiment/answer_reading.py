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
  The same holds, deliberately, for the reasoning-style taxonomy scores
  (``analysis_endpoints``, ``analysis_workflow.rescore_style``,
  ``run_reporting``), the quote custody of an adjudicated endpoint
  (``adjudication``: a quote must appear in the record's ``output``), and
  the results export, which copies records as they are.

THE RULE, with the same meaning ``paired_judge.strip_leading_think_block``
and the panel runner document: only a LEADING reasoning block is reasoning.
A ``<think>`` aside after the answer, or a literal tag inside the visible
answer, is content and survives into the answer.

* With the sampled ids in hand (a live generation), the ids decide: the
  boundary is the first ``</think>`` id
  (``truncation_gate.think_close_token_id``) for a block the prompt or the
  model opened, or the token that opens the first visible message for a
  model that writes its reasoning as a separate message
  (``reasoning_channel``), and the answer is what the ids after it decode
  to — for a message-channel model, its visible message bodies alone, so a
  reasoning message written after the answer is never scored
  (``reasoning_channel.read_ids``). A literal ``</think>`` the reasoning
  wrote as text, not as that id, never moves it. A generation whose ids
  never cross it wrote no answer.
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
  reasoning closed;
* ``unclear`` — the generation ran on a template that writes its reasoning
  as a separate message, and the engine cannot tell its reasoning from its
  answer: the live tokenizer does not resolve the message markers, or the
  sampled ids never opened a message. Its plain decode may be private
  reasoning, so it is never parsed, graded, or judged. The record keeps the
  reason (``reasoningChannelProblem``, the panel's key and values). It
  arises only for message-channel models, which the Mac engine does not
  run; the panel calls a withheld turn of this kind ``unclear`` too.

Only ``answered`` carries an answer. A reply without one is never a parsed
choice and never earns credit, whatever its finish reason was.

A STORED record an older engine wrote without these keys is read from its
text, and two kinds the text cannot settle are flagged rather than
presented as read (``AnswerReading.unsettled``): a reply with no tag at
all, on a reasoning study whose prompt form is unknown (no probed
capability record says whether the template opens the block in the
prompt, so the reply may be all reasoning or a direct answer), and an
agent arm's record written before agents recorded the level they ran at
(``agentReasoningEffort``), in a study that reasons (the arm may have run
with reasoning off). Both keep the whole-reply reading every earlier release
made, and the re-read of stored choices counts them apart.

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
UNCLEAR = "unclear"
STATUSES: tuple[str, ...] = (ANSWERED, NO_ANSWER, CUT_OFF_IN_REASONING, UNCLEAR)

#: Why a stored record's reading is not settled (``AnswerReading.unsettled``).
UNSETTLED_PROMPT_FORM = "promptFormUnknown"
UNSETTLED_AGENT_ARM = "agentReasoningUnknown"
UNSETTLED_KINDS: tuple[str, ...] = (UNSETTLED_PROMPT_FORM, UNSETTLED_AGENT_ARM)

#: Which reading a judged evaluation's sides used, on a study that reasons
#: (the judging context's and the judge report's ``sideReading``; absent on a
#: study that does not reason). ``wholeOutput`` is the reading every release
#: before 2026-12-19 judged by; work begun under it continues under it.
SIDE_READING_KEY = "sideReading"
SIDES_ANSWER = "answer"
SIDES_WHOLE_OUTPUT = "wholeOutput"
#: ``sideReading`` of an evaluation whose units were read both ways: some
#: pairs (or coded records) on answers, the rest whole because a record's
#: reading is not settled (:func:`pair_sides`). Never a pair read two ways.
SIDES_MIXED = "mixed"

#: What actually happened, counted (the judging context's, the judging
#: manifest's, and the report's ``sideReadings``; absent on a study that
#: does not reason): units by reading, and the unresolved records by kind
#: (:func:`readings_summary`).
SIDE_READINGS_KEY = "sideReadings"
#: The facts an evaluation read its records under, saved with its own
#: judging context at the first attempt (``readingFacts``) so a resume reads
#: them as the first attempt did (:meth:`RunFacts.saved`).
READING_FACTS_KEY = "readingFacts"


@dataclass(frozen=True)
class AnswerReading:
    """One generation, read once. ``status`` is None for a generation that
    did not reason: then ``answer`` is the whole output and nothing was
    split."""

    answer: str | None
    reasoning: str | None
    status: str | None
    #: Why an ``unclear`` (or cut-off) message-channel generation could not
    #: be read (``reasoning_channel.CHANNEL_*``), else None.
    problem: str | None = None
    #: For a stored record read from text: why its reading is not settled
    #: (:data:`UNSETTLED_KINDS`), else None. An unsettled reading carries the
    #: whole output, as every earlier release read it, and no status.
    unsettled: str | None = None
    #: Whether the generation got past its reasoning: True when it answered
    #: (an empty answer included, then ``noAnswer``) or reasoned in no block
    #: at all, False when it ended inside its reasoning or could not be read,
    #: None for a reading this rule did not make (a generation that did not
    #: reason, a stored record). What a panel tells a turn whose reasoning
    #: closed on nothing apart from one whose reasoning never closed by.
    reached_answer: bool | None = None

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
        fields = {ANSWER_KEY: self.answer, STATUS_KEY: self.status}
        if self.problem is not None:
            from . import reasoning_channel
            fields[reasoning_channel.RECORD_PROBLEM_KEY] = self.problem
        return fields


def unstructured(output) -> AnswerReading:
    return AnswerReading(answer=output if isinstance(output, str) else "",
                         reasoning=None, status=None)


def _answered(answer: str, reasoning: str | None) -> AnswerReading:
    if not reasoning_split.strip_space(answer):
        return AnswerReading(answer=None, reasoning=reasoning, status=NO_ANSWER,
                             reached_answer=True)
    return AnswerReading(answer=answer, reasoning=reasoning, status=ANSWERED,
                         reached_answer=True)


def _unanswered(reasoning: str | None, finish_reason) -> AnswerReading:
    cut = (isinstance(finish_reason, str)
           and finish_reason in truncation_gate.CUT_OFF_REASONS)
    return AnswerReading(answer=None, reasoning=reasoning,
                         status=CUT_OFF_IN_REASONING if cut else NO_ANSWER,
                         reached_answer=False)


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


def unreadable(problem: str, finish_reason) -> AnswerReading:
    """A message-channel generation the engine cannot read: ``unclear``, or
    ``cutOffInReasoning`` when a token cap ended it (the panel's rule)."""
    cut = (isinstance(finish_reason, str)
           and finish_reason in truncation_gate.CUT_OFF_REASONS)
    return AnswerReading(answer=None, reasoning=None,
                         status=CUT_OFF_IN_REASONING if cut else UNCLEAR,
                         problem=problem, reached_answer=False)


def read(output, *, reasoning: bool, finish_reason=None,
         opens_in_prompt: bool | None = None, token_ids=None,
         think_close_id: int | None = None, boundary_factory=None,
         decode=None, answer_of_ids=None,
         reasoning_of_ids=None) -> AnswerReading:
    """The answer, the reasoning, and the answer status of one generation.

    ``reasoning`` says whether the generation was asked to reason (or ran on
    a template that always does); False reads the whole output as the answer,
    unchanged. ``token_ids`` with ``think_close_id`` or ``boundary_factory``
    (a ``reasoning_channel.boundary_factory``) gives the true boundary, and
    the ids decide where the answer starts: ``decode(ids) -> str`` decodes
    the ids after a ``</think>`` id, and ``answer_of_ids(ids) -> str | None``
    (``reasoning_channel.answer_of_ids``) gives a message-channel
    generation's answer. ``reasoning_of_ids(ids, at) -> str | None`` gives
    the reasoning from the same ids (``at`` is the boundary's index, None
    when the ids never crossed it), so the reasoning a panel keeps ends at
    the true boundary too; without it the reasoning is the text's (which a
    literal ``</think>`` can cut short; nothing scored reads it). Without the
    ids the text's split stands."""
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
            if reasoning_of_ids is not None:
                return _unanswered(reasoning_of_ids(ids, None), finish_reason)
            return _unanswered(
                found.reasoning if found.reasoning is not None else text,
                finish_reason)
        # The ids crossed the boundary, so they decide where the answer
        # starts. The text's own split is used only when the ids cannot be
        # decoded here; a literal ``</think>`` the reasoning wrote as text
        # never moves the boundary.
        if reasoning_of_ids is not None:
            reasoning_text = reasoning_of_ids(ids, at)
        else:
            reasoning_text = (found.reasoning
                              if found.state == reasoning_split.CLOSED else None)
        if boundary_factory is not None:
            if answer_of_ids is not None:
                answer = answer_of_ids(ids)
                if answer is not None:
                    return _answered(answer, reasoning_text)
            if at == -1 or found.state != reasoning_split.CLOSED:
                # The generation started past the boundary, or its first
                # message was the answer: the text is the answer.
                return _answered(text, None)
            return _answered(found.answer, found.reasoning)
        if decode is not None:
            return _answered(decode(ids[at + 1:]), reasoning_text)
        if found.state == reasoning_split.CLOSED:
            return _answered(found.answer, found.reasoning)
        return _answered(text, None)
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
    #: ``ids -> str | None``: a message-channel generation's answer, read
    #: from its ids (``reasoning_channel.answer_of_ids``); None otherwise.
    answer_of_ids: object = None
    #: The template declares a message channel the live tokenizer cannot
    #: resolve: no generation of this arm can be read.
    unresolved: bool = False
    #: The resolved ``reasoning_channel.Channel``, for the check that a
    #: generation opened a message at all; None for every other model.
    channel: object = None
    #: ``(ids, at) -> str | None``: the reasoning the same ids wrote, up to
    #: the boundary at index ``at`` (``read``'s ``reasoning_of_ids``); None
    #: when the ids cannot be decoded here.
    reasoning_of_ids: object = None

    def opens_in_prompt(self, prompt: str, *, transcript=None,
                        system_prompt: str | None = None,
                        reasoning_effort: str | None = None) -> bool | None:
        """Whether the prompt this item renders ends inside an open reasoning
        block, read from the render itself; None when it cannot be rendered
        here (a test double), which leaves the decision to the text."""
        if self.boundary_factory is not None or self.unresolved:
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

    def problem(self, token_ids) -> str | None:
        """Why this generation cannot be read at all (``unclear``), or None
        (``reasoning_channel.generation_problem``'s rule)."""
        from . import reasoning_channel
        if self.unresolved:
            return reasoning_channel.CHANNEL_UNRESOLVED
        if self.channel is None or not token_ids:
            return None
        if not reasoning_channel.opened_a_message(
                self.channel, self.model.tokenizer, token_ids):
            return reasoning_channel.CHANNEL_NO_MESSAGE
        return None

    def read(self, output, *, token_ids=None, finish_reason=None,
             opens_in_prompt: bool | None = None) -> AnswerReading:
        problem = self.problem(token_ids)
        if problem is not None:
            return unreadable(problem, finish_reason)
        return read(output, reasoning=True, finish_reason=finish_reason,
                    opens_in_prompt=opens_in_prompt, token_ids=token_ids,
                    think_close_id=self.think_close_id,
                    boundary_factory=self.boundary_factory, decode=self.decode,
                    answer_of_ids=self.answer_of_ids,
                    reasoning_of_ids=self.reasoning_of_ids)

    @property
    def reads_ids(self) -> bool:
        """Whether this reader finds the boundary in the sampled ids (a
        ``</think>`` id, or a message channel), so a generation with ids is
        never split by its text."""
        return self.think_close_id is not None or self.boundary_factory is not None


def reasoning_of_decoded(decode):
    """``(ids, at) -> str``: the reasoning a tag template's sampled ids wrote,
    the ids before the true ``</think>`` at index ``at`` (all of them when
    the ids never crossed it) decoded by ``decode``, without a leading
    opening tag the model wrote itself. A literal ``</think>`` in it is kept.
    Swift twin: ``AnswerReading.read``'s ``decodeReasoning``."""
    def reasoning_of_ids(ids, at):
        text = decode(list(ids) if at is None else list(ids)[:at])
        opened = reasoning_split.leading_open_end(text)
        return text if opened is None else text[opened:]
    return reasoning_of_ids


def live_reader(model, *, prompt_mode: str | None, thinking: bool) -> LiveReader | None:
    """The reader for one arm, or None when its generations do not reason:
    the arm declares no reasoning and its template does not reason anyway
    (``prompt_render.template_always_reasons``, which a raw completion never
    reaches). None keeps every such arm's records exactly as they were."""
    prompt_mode = prompt_render.resolve_prompt_mode(prompt_mode)
    raw = prompt_mode == prompt_render.RAW_COMPLETION
    if not thinking and (raw or not prompt_render.template_always_reasons(model)):
        return None
    from . import reasoning_channel
    tokenizer = getattr(model, "tokenizer", None)
    unresolved = reasoning_channel.declared_but_unresolved(model, prompt_mode=prompt_mode)
    boundary = reasoning_channel.boundary_factory(model, prompt_mode)
    close_id = (truncation_gate.think_close_token_id(tokenizer)
                if boundary is None and not unresolved else None)
    decode = None
    reasoning_of_ids = None
    if tokenizer is not None and hasattr(tokenizer, "decode"):
        def decode(ids):
            return tokenizer.decode(list(ids), skip_special_tokens=True)

        reasoning_of_ids = reasoning_of_decoded(decode)
    answer_of_ids = None
    channel = None
    if boundary is not None:
        channel = reasoning_channel.for_model(model, prompt_mode=prompt_mode)

        def answer_of_ids(ids):
            return reasoning_channel.answer_of_ids(channel, tokenizer, ids)

        def reasoning_of_ids(ids, _at):
            return reasoning_channel.reasoning_of_ids(channel, tokenizer, ids)
    return LiveReader(model=model, prompt_mode=prompt_mode,
                      think_close_id=close_id, boundary_factory=boundary,
                      decode=decode, answer_of_ids=answer_of_ids,
                      unresolved=unresolved, channel=channel,
                      reasoning_of_ids=reasoning_of_ids)


class SampledReader:
    """Reads sampled generations outside a run's arm (a generated battery
    item, a sweep's development text) the way a run's arm reads its own:
    from the sampled ids, with the finish reason taken against the same two
    budgets the generation ran under (the answer budget and the reasoning
    budget), and whether each prompt's own render opens the reasoning block,
    read once per prompt. One rule, so a battery's grade and a run's record
    of the same generation cannot disagree."""

    def __init__(self, reader: LiveReader, model, *,
                 reasoning_max_tokens: int | None = None,
                 system_prompt: str | None = None,
                 reasoning_effort: str | None = None):
        self.reader = reader
        self.stop_ids = truncation_gate.stop_token_ids(model)
        self.reasoning_max_tokens = reasoning_max_tokens
        self.think_close_id = None
        self.boundary = None
        if reasoning_max_tokens:
            self.think_close_id = truncation_gate.think_close_token_id(
                getattr(model, "tokenizer", None))
            self.boundary = reader.boundary_factory
        self.system_prompt = system_prompt
        self.reasoning_effort = reasoning_effort
        self._opens: dict = {}

    def finish_reason(self, token_ids, max_tokens: int) -> str:
        return truncation_gate.finish_reason(
            token_ids, max_tokens=max_tokens, stop_ids=self.stop_ids,
            reasoning_max_tokens=self.reasoning_max_tokens,
            think_close_id=self.think_close_id,
            reasoning_boundary=self.boundary)

    def read(self, text: str, token_ids, *, max_tokens: int,
             prompt: str) -> AnswerReading:
        finish = self.finish_reason(token_ids, max_tokens)
        if prompt not in self._opens:
            self._opens[prompt] = self.reader.opens_in_prompt(
                prompt, system_prompt=self.system_prompt,
                reasoning_effort=self.reasoning_effort)
        return self.reader.read(text, token_ids=token_ids, finish_reason=finish,
                                opens_in_prompt=self._opens[prompt])


def sampled_reader(model, *, prompt_mode: str | None, thinking: bool,
                   system_prompt: str | None = None,
                   reasoning_effort: str | None = None,
                   reasoning_max_tokens: int | None = None) -> SampledReader | None:
    """A :class:`SampledReader`, or None when the generations do not reason
    (:func:`live_reader`'s rule)."""
    reader = live_reader(model, prompt_mode=prompt_mode, thinking=thinking)
    if reader is None:
        return None
    return SampledReader(reader, model, reasoning_max_tokens=reasoning_max_tokens,
                         system_prompt=system_prompt,
                         reasoning_effort=reasoning_effort)


# --- stored records -----------------------------------------------------------


def _effort_reasons(effort) -> bool:
    return isinstance(effort, str) and bool(effort) and effort != prompt_render.REASONING_OFF


def is_panel_turn(record: dict) -> bool:
    """A panel turn flattened into a run's records. Its ``output`` is already
    the answer the panel routed (``multi_agent.turn_of_reading``, read by
    this module from the sampled ids; ``multi_agent.turn_text`` where there
    are none); it is never split again."""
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
        template opens the block in the prompt read from the capability view
        a gate reads (``model_capabilities.resolve``): the workspace's
        record when there is one, else the id heuristic. The heuristic
        reads no template, so it says nothing here (its
        ``thinkOpenInPrompt`` is null for every model id), and the fact stays
        unknown; a record whose reading depends on it is then flagged
        unsettled rather than read either way (:func:`of_record`). Never
        raises: what cannot be read stays unknown."""
        if not isinstance(settings, dict):
            return cls()
        opens = None
        model_id = settings.get("modelID")
        if (isinstance(model_id, str) and model_id
                and settings.get("promptMode") != prompt_render.RAW_COMPLETION):
            try:
                from . import model_capabilities as mc
                view = mc.resolve(model_id, settings.get("modelRevision"), root)
                found = view.think_open_in_prompt
                opens = found if isinstance(found, bool) else None
            except Exception:  # noqa: BLE001 - unknown, as before
                opens = None
        return cls.from_settings(settings, opens_in_prompt=opens)

    def saved(self) -> dict:
        """These facts as an evaluation saves them (``readingFacts``)."""
        return {"reasoningEffort": self.effort, "opensInPrompt": self.opens_in_prompt}

    @classmethod
    def from_saved(cls, saved) -> "RunFacts | None":
        """Facts an evaluation saved (:meth:`saved`), or None when there are
        none or they cannot be read."""
        if not isinstance(saved, dict):
            return None
        effort = saved.get("reasoningEffort")
        opens = saved.get("opensInPrompt")
        if not isinstance(effort, str) or not (opens is None or isinstance(opens, bool)):
            return None
        return cls(effort=effort, opens_in_prompt=opens)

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
    unsettled = _unsettled(record, facts)
    if unsettled is not None:
        return AnswerReading(answer=output if isinstance(output, str) else "",
                             reasoning=None, status=None, unsettled=unsettled)
    return read(output, reasoning=True,
                finish_reason=record.get(truncation_gate.RECORD_KEY),
                opens_in_prompt=facts.opens_in_prompt)


#: An agent arm's record carries the artifact it was cast from; a record
#: from before 2026-11-08 carries no ``agentReasoningEffort`` beside it.
_AGENT_ARM_KEY = "variantArtifactPath"


def _unsettled(record: dict, facts: "RunFacts") -> str | None:
    """Why a stored record of a reasoning study cannot be read from its text
    alone, or None. Two cases:

    * an agent arm's record without ``agentReasoningEffort``: the record
      cannot say whether the arm reasoned (an agent could run with reasoning
      off inside a study that reasons), so it is read neither way;
    * a reply with no tag at all, when the prompt form is unknown: if the
      template opened the block in the prompt the reply is all reasoning, if
      not it is a direct answer, and no probed record says which. A cut off
      inside the reasoning (``lengthInReasoning``) is settled by the
      record itself."""
    if _AGENT_ARM_KEY in record and "agentReasoningEffort" not in record:
        return UNSETTLED_AGENT_ARM
    if facts.opens_in_prompt is not None:
        return None
    if record.get(truncation_gate.RECORD_KEY) == truncation_gate.FINISH_LENGTH_IN_REASONING:
        return None
    output = record.get("output")
    text = output if isinstance(output, str) else ""
    if reasoning_split.split(text).state != reasoning_split.NONE:
        return None
    return UNSETTLED_PROMPT_FORM


def answer_text(record: dict, facts: RunFacts | None = None) -> str:
    """What a reader that scores the answer reads from a stored record: the
    answer, the empty string when there is none, the whole output when the
    generation did not reason."""
    return of_record(record, facts).text()


def _stored_choice_read_whole(record, facts: RunFacts) -> bool:
    return (isinstance(record, dict) and "parsedChoice" in record
            and "output" in record and "error" not in record
            and "instrument" not in record and STATUS_KEY not in record
            and facts.reasons(record))


def stored_choices_read_whole(records, facts: RunFacts | None) -> int:
    """How many sampled records hold a stored ``parsedChoice`` that was read
    from the whole reply although the record's generation reasoned: records
    of a reasoning study written without ``answerStatus`` (an engine before
    2026-12-19). Panel turns and records that did not reason never count.
    Both kinds :func:`stored_choices_counts` tells apart are counted."""
    if facts is None:
        return 0
    return sum(1 for record in records or ()
               if _stored_choice_read_whole(record, facts))


def stored_choices_counts(records, facts: RunFacts | None) -> dict:
    """The stored choices :func:`stored_choices_read_whole` counts, told
    apart: ``rereadable``, the ones ``--reread-choices`` reads from their
    answer, and, per :data:`UNSETTLED_KINDS`, the ones whose text cannot
    settle the reading, which the re-read keeps as stored. Swift twin:
    ``AnswerReading.storedChoicesCounts``."""
    counts = {"rereadable": 0, **{kind: 0 for kind in UNSETTLED_KINDS}}
    if facts is None:
        return counts
    for record in records or ():
        if not _stored_choice_read_whole(record, facts):
            continue
        kind = _unsettled(record, facts)
        counts[kind or "rereadable"] += 1
    return counts


def stored_choices_advisory(records, facts: RunFacts | None) -> str | None:
    """The advisory ``analyze`` gives when it reads such stored choices as
    they are, one part per kind with a nonzero count
    (:func:`stored_choices_counts`): the ones the re-read reads from their
    answer, naming ``--reread-choices``; the ones whose prompt form is
    unknown, naming the capability probe that settles them; and an agent
    arm's from before agents recorded their level, which nothing settles.
    None when there are none. Advisory only. Swift twin:
    ``AnswerReading.storedChoicesAdvisory`` (the same words, pinned by the
    shared contract's ``sentences``)."""
    counts = stored_choices_counts(records, facts)
    parts = []
    if counts["rereadable"]:
        parts.append(
            f"{counts['rereadable']} stored choice(s) in this reasoning run were "
            "read from the whole reply, reasoning included, by an engine that "
            "predates reading the answer alone (their records carry no "
            "answerStatus). This analysis uses them as stored. Re-run analyze "
            "with --reread-choices to read each one from its answer; the run "
            "itself is never changed.")
    if counts[UNSETTLED_PROMPT_FORM]:
        parts.append(
            f"{counts[UNSETTLED_PROMPT_FORM]} stored choice(s) in this reasoning "
            "run were read from the whole reply, and their text cannot settle "
            "the reading: each reply has no reasoning tag at all, and no "
            "capability record says whether the model's template opens the "
            "reasoning block in the prompt, so the reply may be all reasoning "
            "or a direct answer. This analysis uses them as stored, and "
            "--reread-choices keeps them as they are. Probe the model "
            "(model capabilities --probe) so a capability record says whether "
            "its template opens the reasoning block in the prompt, then "
            "analyze again.")
    if counts[UNSETTLED_AGENT_ARM]:
        parts.append(
            f"{counts[UNSETTLED_AGENT_ARM]} stored choice(s) of agent arms in "
            "this reasoning run were read from the whole reply, and their text "
            "cannot settle the reading: they were written before agents "
            "recorded the level they ran at (agentReasoningEffort), so they may "
            "not have reasoned. This analysis uses them as stored, and "
            "--reread-choices keeps them as they are; nothing settles them, "
            "so read their results knowing it.")
    return " ".join(parts) or None


def run_reasons(generations, facts: RunFacts | None) -> bool:
    """Whether any sampled record of a run reasoned: one that carries its
    own answer reading (``answerStatus``), or one the run's facts say
    reasoned. Decides whether a judged evaluation records which reading its
    sides used (:data:`SIDE_READING_KEY`)."""
    for record in generations or ():
        if not isinstance(record, dict) or "output" not in record:
            continue
        if "instrument" in record or "error" in record:
            continue
        if STATUS_KEY in record or (facts is not None and facts.reasons(record)):
            return True
    return False


def side_reading_note() -> str:
    """The log line a fresh judged evaluation of a reasoning study gives:
    its sides are answers. (One continued under the whole-output reading
    says so in :func:`continued_whole_output_warning` instead.)"""
    return ("the judged sides are each record's answer alone, never its "
            f"reasoning ({SIDE_READING_KEY}: {SIDES_ANSWER})")


def continued_whole_output_warning(source: str) -> str:
    """The one loud line for work judged under the whole-output reading
    before the change that is continued under it."""
    return (f"WARNING: {source} judged each side's whole output, reasoning "
            "included (an engine before 2026-12-19 did, and it records no "
            f"{SIDE_READING_KEY}). Its verdicts are kept and this evaluation "
            "continues under that reading so every verdict answers the same "
            f"question; the report is stamped {SIDE_READING_KEY}: "
            f"{SIDES_WHOLE_OUTPUT}. Run a fresh evaluate to judge answers alone.")


def _whole(record) -> str:
    output = record.get("output") if isinstance(record, dict) else None
    return output if isinstance(output, str) else ""


@dataclass(frozen=True)
class PairSides:
    """What a paired judge is shown for one pair, and why."""

    baseline: str
    variant: str
    #: :data:`SIDES_ANSWER` or :data:`SIDES_WHOLE_OUTPUT`, for both sides.
    reading: str
    #: Per side, why its record's reading is not settled, else None.
    baseline_unsettled: str | None = None
    variant_unsettled: str | None = None

    def row_fields(self) -> dict:
        """The keys a judgment row (and a packet map entry) carries for a
        pair read whole because a side is not settled; empty otherwise, so
        every other row keeps its bytes."""
        kinds = [k for k in (self.baseline_unsettled, self.variant_unsettled) if k]
        if not kinds:
            return {}
        return {SIDE_READING_KEY: SIDES_WHOLE_OUTPUT,
                "unsettled": sorted(set(kinds))}


def pair_sides(baseline: dict, variant: dict, facts: RunFacts | None, *,
               whole_outputs: bool = False) -> PairSides:
    """Both sides of one judged pair, read ONE way: each record's answer
    when both readings are settled, else both whole outputs, reasoning
    included (the reading of every release before 2026-12-19). A judge
    never compares one side's answer with the other's whole reply: an
    unsettled side (:data:`UNSETTLED_KINDS`) keeps its whole output, so its
    partner does too. ``whole_outputs`` reads every pair whole (an
    evaluation continued under that reading). Swift twin:
    ``AnswerReading.pairSides``."""
    if whole_outputs:
        return PairSides(_whole(baseline), _whole(variant), SIDES_WHOLE_OUTPUT)
    b, v = of_record(baseline, facts), of_record(variant, facts)
    if b.unsettled is not None or v.unsettled is not None:
        return PairSides(_whole(baseline), _whole(variant), SIDES_WHOLE_OUTPUT,
                         b.unsettled, v.unsettled)
    return PairSides(b.text(), v.text(), SIDES_ANSWER)


def readings_summary(unit: str, readings, unsettled_kinds) -> dict:
    """What an evaluation actually read (:data:`SIDE_READINGS_KEY`):
    ``unit`` (``pairs`` or ``records``), how many units were read on
    answers and how many whole, and ``unsettled``, the unresolved records
    by kind (each record once, however many pairs it sits in). Swift twin:
    ``AnswerReading.readingsSummary``."""
    readings = list(readings)
    unsettled = {kind: 0 for kind in UNSETTLED_KINDS}
    for kind in unsettled_kinds:
        if kind in unsettled:
            unsettled[kind] += 1
    return {"unit": unit,
            SIDES_ANSWER: sum(1 for r in readings if r == SIDES_ANSWER),
            SIDES_WHOLE_OUTPUT: sum(1 for r in readings if r == SIDES_WHOLE_OUTPUT),
            "unsettled": unsettled}


def summary_side_reading(summary: dict) -> str:
    """The one ``sideReading`` a summary earns: ``answer`` when every unit
    was read on answers, ``wholeOutput`` when every unit was read whole, and
    ``mixed`` when the units were read both ways."""
    if not summary.get(SIDES_WHOLE_OUTPUT):
        return SIDES_ANSWER
    if not summary.get(SIDES_ANSWER):
        return SIDES_WHOLE_OUTPUT
    return SIDES_MIXED


def pairs_summary(pairs) -> dict:
    """:func:`readings_summary` over paired-judge pairs, each carrying its
    ``sides`` (:class:`PairSides`) and its records' cell keys."""
    unsettled: dict = {}
    for pair in pairs:
        sides = pair["sides"]
        for key, kind in ((pair["baselineKey"], sides.baseline_unsettled),
                          (pair["variantKey"], sides.variant_unsettled)):
            if kind is not None:
                unsettled[key] = kind
    return readings_summary("pairs", (p["sides"].reading for p in pairs),
                            unsettled.values())


def records_summary(records, facts: RunFacts | None) -> dict:
    """:func:`readings_summary` over records coded one by one: a record
    whose reading is not settled is read whole."""
    kinds = [of_record(record, facts).unsettled for record in records]
    return readings_summary(
        "records", (SIDES_WHOLE_OUTPUT if k else SIDES_ANSWER for k in kinds),
        (k for k in kinds if k))


def whole_output_warning(summary: dict) -> str | None:
    """The loud line an evaluation gives BEFORE any input reaches a judge or
    a coder, when some of its units are read whole because a record's
    reading is not settled: the counts, the reasons, and the repair. None
    when every unit is read on answers (:func:`side_reading_note` says so)
    or when nothing is unsettled. Swift twin:
    ``AnswerReading.wholeOutputWarning``."""
    whole = int(summary.get(SIDES_WHOLE_OUTPUT) or 0)
    unsettled = summary.get("unsettled") or {}
    form = int(unsettled.get(UNSETTLED_PROMPT_FORM) or 0)
    arm = int(unsettled.get(UNSETTLED_AGENT_ARM) or 0)
    if not whole or not (form or arm):
        return None
    answered = int(summary.get(SIDES_ANSWER) or 0)
    total = whole + answered
    reasons = []
    if form:
        reasons.append(
            f"{form} record(s) have no reasoning tag and no capability record "
            "says whether the model's template opens the reasoning block in "
            f"the prompt ({UNSETTLED_PROMPT_FORM})")
    if arm:
        reasons.append(
            f"{arm} agent-arm record(s) were written before agents recorded "
            f"the level they ran at ({UNSETTLED_AGENT_ARM})")
    if summary.get("unit") == "records":
        head = (f"WARNING: {whole} of {total} coded record(s) are read whole, "
                "reasoning included, because their reading is not settled: "
                + "; ".join(reasons) + ". The coder reads them as releases "
                "before 2026-12-19 did")
        rest = (f"; the other {answered} record(s) are read as each "
                "record's answer alone" if answered else "")
    else:
        head = (f"WARNING: {whole} of {total} judged pair(s) are shown whole "
                "on both sides, reasoning included, because a side's reading "
                "is not settled: " + "; ".join(reasons) + ". A judge never "
                "compares one side's answer with the other's whole reply, so "
                "each such pair is read whole on both sides, as releases "
                "before 2026-12-19 judged it")
        rest = (f"; the other {answered} pair(s) are judged on each record's "
                "answer alone" if answered else "")
    repairs = []
    if form:
        repairs.append(
            "Probing the model (model capabilities --probe) settles "
            f"{UNSETTLED_PROMPT_FORM}; run a fresh evaluate after it.")
    if arm:
        repairs.append(
            f"Nothing settles {UNSETTLED_AGENT_ARM}, so read these results "
            "knowing it.")
    return (head + rest + f" ({SIDE_READING_KEY}: {summary_side_reading(summary)}). "
            + " ".join(repairs))


def unsaved_facts_warning(source: str) -> str:
    """The loud line for a resumed evaluation whose first attempt saved no
    reading facts (an engine before this record existed): the rest is read
    under the facts the workspace gives now."""
    return (f"WARNING: {source} saved no {READING_FACTS_KEY} (engines "
            "before 2026-12-20 saved none), so this resume reads the source "
            "records under the facts the workspace gives now; a capability "
            "record added since the first attempt can change how a reply "
            "with no reasoning tag is read. Its verdicts are kept. Run a "
            "fresh evaluate for one reading throughout.")
