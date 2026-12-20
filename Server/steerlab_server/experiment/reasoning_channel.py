"""Reasoning a model writes as a SEPARATE MESSAGE, read as the ``<think>``
block the engine's readers understand (2026-12-18).

Most reasoning models write one stream: a ``<think>`` block, a ``</think>``,
then the answer. Muse Glimmer 1.5 writes MESSAGES instead. Its generation
prompt ends ``<|start|>assistant`` and the model continues::

     to=self<|message|>…reasoning…<|eom|>
    <|start|>assistant to=user<|message|>…answer…<|eot|>

The markers are special tokens, so the ordinary decode
(``skip_special_tokens=True``) drops them and leaves `` to=self…reasoning…
assistant to=user…answer`` — reasoning fused to the answer with nothing to
split on, which a choice parser would read as the answer.

This module is the one place that knows the message grammar. It turns the
sampled ids into the text the rest of the engine, the Mac, and every stored
record already agree on::

    <think>
    …reasoning…
    </think>

    …answer…

so :mod:`.reasoning_split`, the panel runner, and :mod:`.answer_reading`
(which every scorer of the answer reads) need no second rule. Nothing is added to or removed from
what the model wrote inside a message; only the message markers become tags.
The sampled ids are kept beside the text wherever they already were
(``token_ids_out``), so the literal record is not lost.

WHERE THE GRAMMAR COMES FROM. Not from the model id: the capability probe
(:func:`model_capabilities.reasoning_channel_of`) reads the three marker
tokens and the two message headers off a render of the pinned template, and
:class:`Channel` is built from that record, with every marker's id resolved
against the LIVE tokenizer (:func:`channel_of`). A template without the
record key is never touched by anything here, and neither is a raw
completion: the requested prompt mode decides whether a generation is read
through the channel (:func:`for_model`), never a marker in the prompt.

THE RULES, all in :class:`ChannelParser` (pure: integers in, events out):

* A message is ``START header MESSAGE body END``. ``END`` is the template's
  end-of-message token or any token that ends the generation.
* A header that ends with the reasoning mark (``self``, what is left of the
  reasoning header after the prefix it shares with the answer header) opens a
  REASONING message. Every other header — the answer's, or one the template
  never showed, such as a progress update — opens a VISIBLE message, because
  text the model addressed to a reader is never filed as reasoning.
* Reasoning messages before the first visible one form the leading block.
  Reasoning after visible text is written as a ``<think>…</think>`` aside in
  place, so the rendering keeps everything the model wrote.
* The ANSWER is the visible message bodies alone (:func:`read_ids`), joined
  as the rendering joins them: a reasoning message written after a visible
  one is never part of it, while text a visible message wrote, a literal
  ``<think>`` included, is. The rendering is for inspection; the answer is
  what a reader scores and what a panel passes on.
* A reasoning message cut off by a token cap leaves the block unclosed, which
  is the shape :mod:`.reasoning_split` already reads as "no answer".
* Only an answer message closes the block. A generation that ends before
  one opens (its reasoning cut off, the next header cut off, or no answer
  written) leaves it open.
* Output with no message marker at all is written as the plain decode,
  unless it is a header a token cap cut off (``HEADER_TOKEN_LIMIT``), which
  is written as nothing.

THE BUDGET. :class:`ChannelBoundary` is the reasoning/answer boundary
:class:`truncation_gate.ReasoningBudget` and
:func:`truncation_gate.finish_reason` count from: the ``MESSAGE`` token that
opens the first visible message plays the part ``</think>`` plays elsewhere.

There is no Swift twin: the Mac has no implementation of a message-channel
architecture and never decodes one. It reads the text this module wrote.
"""

from __future__ import annotations

import queue
from dataclasses import dataclass

from . import reasoning_split

#: What the message markers become. The layout a ``<think>`` family writes.
THINK_OPEN_TEXT = "<think>\n"
THINK_CLOSE_TEXT = "\n</think>\n\n"
#: Between two messages of the same kind.
MESSAGE_GAP_TEXT = "\n\n"
#: The longest run of sampled ids, with no message marker and no stop token
#: at its end, that is taken for a message header cut off by a token cap
#: (the real headers are three to five tokens) and so written as nothing.
#: Longer output, or output the model ended itself, is text the grammar does
#: not describe, and is written as its plain decode.
HEADER_TOKEN_LIMIT = 16

HEADER = "header"
REASONING = "reasoning"
ANSWER = "answer"

OPEN = "open"
TEXT = "text"
CLOSE = "close"

#: Why a generation on a message-channel template has no readable answer
#: (the record's ``reasoningChannelProblem``, on a panel turn and on a run's
#: record alike; :func:`generation_problem`).
CHANNEL_UNRESOLVED = "markersUnresolved"
CHANNEL_NO_MESSAGE = "noMessageOpened"
RECORD_PROBLEM_KEY = "reasoningChannelProblem"


@dataclass(frozen=True)
class Channel:
    """The message grammar of one model, as token ids and the mark that
    names a reasoning header."""

    start_id: int
    message_id: int
    end_of_message_id: int
    reasoning_mark: str
    stop_ids: frozenset = frozenset()

    @property
    def end_ids(self) -> frozenset:
        return frozenset({self.end_of_message_id}) | frozenset(self.stop_ids)

    def with_stop_ids(self, stop_ids) -> "Channel":
        return Channel(self.start_id, self.message_id, self.end_of_message_id,
                       self.reasoning_mark, frozenset(int(i) for i in stop_ids or ()))


def _single_token_id(tokenizer, text: str) -> int | None:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except Exception:  # noqa: BLE001 - a double that cannot answer
        return None
    ids = list(ids) if ids is not None else []
    return int(ids[0]) if len(ids) == 1 else None


def channel_of(capabilities, tokenizer=None, stop_ids=()) -> Channel | None:
    """The :class:`Channel` a capability record describes, or None — for a
    record without a ``reasoningChannel``, and for one whose markers are not
    single tokens in this tokenizer (then no id marks a message boundary and
    the plain decode stands).

    With a tokenizer in hand, every marker id is resolved against THAT
    tokenizer, never taken from the record: a record is shared by every
    tokenizer whose template has the same hash (``model_capabilities`` keeps
    one per template), and the ids it recorded belong to whichever tokenizer
    was probed first, which may be another revision's vocabulary. The
    recorded ids are read only when no tokenizer is given."""
    block = getattr(capabilities, "reasoning_channel", None)
    if not isinstance(block, dict):
        return None
    from . import model_capabilities as mc
    marks = mc.channel_marks(str(block.get("reasoningHeader") or ""),
                             str(block.get("answerHeader") or ""))
    if marks is None:
        return None
    recorded = block.get("tokenIDs") if isinstance(block.get("tokenIDs"), dict) else {}
    ids = {}
    for key in mc.CHANNEL_TOKEN_KEYS:
        if tokenizer is not None:
            value = _single_token_id(tokenizer, str(block.get(key) or ""))
        else:
            value = recorded.get(key)
            if isinstance(value, bool) or not isinstance(value, int):
                value = None
        if value is None:
            return None
        ids[key] = int(value)
    return Channel(start_id=ids["start"], message_id=ids["message"],
                   end_of_message_id=ids["endOfMessage"],
                   reasoning_mark=marks[0],
                   stop_ids=frozenset(int(i) for i in stop_ids or ()))


def _record_for(model):
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        return None
    from . import model_capabilities as mc
    from . import prompt_render
    if not mc.looks_probeable(tokenizer):
        return None
    try:
        return prompt_render.capabilities_for(
            getattr(model, "model_id", "") or "", tokenizer=tokenizer,
            revision=getattr(model, "revision", None))
    except Exception:  # noqa: BLE001 - unprobeable: the plain decode stands
        return None


def for_model(model, *, prompt_mode: str | None) -> Channel | None:
    """The channel a loaded model's OWN template describes, when this
    generation is one it applies to: its prompt was rendered through that
    template, which the REQUESTED prompt mode says (``prompt_mode``). A raw
    completion is never read through the channel, even when its text quotes a
    marker; the mode is passed, never inferred from the prompt's ids. None
    for every model whose template has no message channel, for a raw
    completion, and for a test double with no template to probe. The marker
    ids are the LIVE tokenizer's (:func:`channel_of`)."""
    from . import prompt_render, truncation_gate
    if prompt_mode == prompt_render.RAW_COMPLETION:
        return None
    record = _record_for(model)
    if record is None:
        return None
    return channel_of(record, model.tokenizer, truncation_gate.stop_token_ids(model))


def declared_but_unresolved(model, *, prompt_mode: str | None) -> bool:
    """True when the model's template is KNOWN to write its reasoning as a
    separate message (its capability record carries ``reasoningChannel``)
    and this generation renders through it, but the live tokenizer cannot
    resolve the markers to single ids — so the decode could not tell the
    reasoning from the answer. A reader that passes text on (a panel) then
    withholds the turn instead of passing the plain decode, which would carry
    the private reasoning."""
    from . import prompt_render
    if prompt_mode == prompt_render.RAW_COMPLETION:
        return False
    record = _record_for(model)
    if record is None or not isinstance(getattr(record, "reasoning_channel", None), dict):
        return False
    return channel_of(record, model.tokenizer) is None


def opened_a_message(channel: Channel, tokenizer, token_ids, *, prompt_ids=None) -> bool:
    """Whether a generation's sampled ids opened any message at all. A
    structured generation that opened none (a header the model never closed
    with the message marker, however long) wrote text the grammar does not
    describe, and its plain decode may be reasoning."""
    parser = ChannelParser(channel, _decoder(tokenizer))
    if prompt_ids is not None:
        parser.prime(prompt_ids)
    if parser.opened:
        return True
    for token_id in token_ids or ():
        parser.feed(token_id)
        if parser.opened:
            return True
    return False


def generation_problem(model, *, prompt_mode: str | None, token_ids) -> str | None:
    """Why a generation's text cannot be read as reasoning and answer
    although its template writes them as separate messages, or None: the
    live tokenizer cannot resolve the markers (:data:`CHANNEL_UNRESOLVED`),
    or the sampled ids never opened a message (:data:`CHANNEL_NO_MESSAGE`).
    Either way the plain decode may carry the private reasoning, so every
    reader treats the generation as having no answer. Python-only: the Mac
    runs no message-channel model."""
    if declared_but_unresolved(model, prompt_mode=prompt_mode):
        return CHANNEL_UNRESOLVED
    channel = for_model(model, prompt_mode=prompt_mode)
    if channel is None or not token_ids:
        return None
    if not opened_a_message(channel, model.tokenizer, token_ids):
        return CHANNEL_NO_MESSAGE
    return None


def read_ids(channel: Channel, tokenizer, token_ids, *,
             prompt_ids=None) -> tuple[str | None, str | None]:
    """``(reasoning, answer)`` of a generation's sampled ids, told apart by
    the message each token was written in, never by text.

    The answer is the VISIBLE message bodies alone, joined by
    :data:`MESSAGE_GAP_TEXT` and decoded by the same incremental rule the
    rendering uses (:class:`ChannelWriter`), so a generation with one visible
    message answers exactly the bytes its rendering ends with. None when no
    visible message opened. A reasoning message after a visible one is never
    part of it, and a literal tag a visible message wrote stays in it.

    The reasoning is every reasoning message body, leading and later alike,
    joined the same way; None when the generation wrote none. Nothing is
    dropped between the two: what a panel withholds is kept here."""
    decode = _decoder(tokenizer)
    parser = ChannelParser(channel, decode)
    if prompt_ids is not None:
        parser.prime(prompt_ids)
    answer_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    answer = ChannelWriter(answer_chunks.append, decode)
    reasoning = ChannelWriter(reasoning_chunks.append, decode)
    kind = parser.state if parser.state != HEADER else None
    reasoning.resume(parser.state)
    visible = kind == ANSWER
    wrote_reasoning = kind == REASONING
    for token_id in token_ids or ():
        for event, payload in parser.feed(int(token_id)):
            if event == OPEN:
                kind = payload
                visible = visible or payload == ANSWER
                wrote_reasoning = wrote_reasoning or payload == REASONING
            (answer if kind == ANSWER else reasoning).apply([(event, payload)])
            if event == CLOSE:
                kind = None
    answer.finish()
    reasoning.finish()
    reasoning_text = "".join(reasoning_chunks)
    if reasoning_text.startswith(THINK_OPEN_TEXT):
        reasoning_text = reasoning_text[len(THINK_OPEN_TEXT):]
    return (reasoning_text if wrote_reasoning else None,
            "".join(answer_chunks) if visible else None)


def answer_of_ids(channel: Channel, tokenizer, token_ids, *, prompt_ids=None) -> str | None:
    """The answer a generation's sampled ids wrote: its visible message
    bodies (:func:`read_ids`), or None when no visible message opened. The
    boundary is the ids', so a reasoning message whose text happens to
    contain ``</think>`` cannot move it, and a reasoning message after the
    answer is not part of it."""
    return read_ids(channel, tokenizer, token_ids, prompt_ids=prompt_ids)[1]


def reasoning_of_ids(channel: Channel, tokenizer, token_ids, *,
                     prompt_ids=None) -> str | None:
    """The reasoning a generation's sampled ids wrote (:func:`read_ids`)."""
    return read_ids(channel, tokenizer, token_ids, prompt_ids=prompt_ids)[0]


def boundary_factory(model, prompt_mode: str | None = None):
    """``() -> ChannelBoundary`` for a generation that starts at the
    template's generation prompt, or None when the model has no message
    channel or the prompt is a raw completion. What a caller that re-derives
    a finish reason from retained ids hands to
    :func:`truncation_gate.finish_reason`."""
    from . import prompt_render
    if prompt_mode == prompt_render.RAW_COMPLETION:
        return None
    channel = for_model(model, prompt_mode=prompt_mode)
    if channel is None:
        return None
    decode = _decoder(model.tokenizer)
    return lambda: ChannelBoundary(ChannelParser(channel, decode))


def _decoder(tokenizer):
    def decode(ids) -> str:
        return tokenizer.decode(list(ids), skip_special_tokens=True)
    return decode


class ChannelParser:
    """The message grammar as a pure rule, fed one sampled id at a time.

    :meth:`feed` returns the events that id causes, in order: ``(OPEN,
    kind)`` when a message body begins, ``(TEXT, id)`` for a body token,
    ``(CLOSE, kind)`` when a body ends. ``decode(ids) -> str`` turns header
    ids into text; it is the only thing here that touches a tokenizer, so a
    test drives the rule with integers and a dictionary.

    A generation normally starts in a header (the prompt ended ``START
    assistant``). :meth:`prime` reads the prompt's tail instead, so a
    continued final message (an assistant prefill) starts inside its body.
    """

    def __init__(self, channel: Channel, decode):
        self.channel = channel
        self.decode = decode
        self.state = HEADER
        self.header_ids: list[int] = []
        #: Whether any message body has opened — False for output that
        #: carries no message marker at all.
        self.opened = False

    def _kind(self, header_ids) -> str:
        text = reasoning_split.strip_space(self.decode(header_ids) or "")
        return REASONING if text.endswith(self.channel.reasoning_mark) else ANSWER

    def prime(self, prompt_ids) -> None:
        """Start where the prompt left off: in a header after its last
        ``START``, or inside the body its last ``MESSAGE`` opened."""
        ids = [int(i) for i in prompt_ids or ()]
        channel = self.channel
        controls = {channel.start_id, channel.message_id} | set(channel.end_ids)
        last = next((i for i in range(len(ids) - 1, -1, -1) if ids[i] in controls),
                    None)
        self.state, self.header_ids = HEADER, []
        if last is None:
            return
        if ids[last] == channel.start_id:
            self.header_ids = ids[last + 1:]
        elif ids[last] == channel.message_id:
            start = next((i for i in range(last - 1, -1, -1)
                          if ids[i] == channel.start_id), None)
            self.state = self._kind(ids[start + 1:last] if start is not None else [])
            self.opened = True

    def feed(self, token_id: int) -> list[tuple]:
        token_id = int(token_id)
        channel = self.channel
        if self.state == HEADER:
            if token_id == channel.message_id:
                self.state = self._kind(self.header_ids)
                self.header_ids = []
                self.opened = True
                return [(OPEN, self.state)]
            if token_id == channel.start_id or token_id in channel.end_ids:
                self.header_ids = []
                return []
            self.header_ids.append(token_id)
            return []
        kind = self.state
        if token_id in channel.end_ids or token_id == channel.start_id:
            # A START with no END before it still ends the body: the next
            # header begins either way.
            self.state, self.header_ids = HEADER, []
            return [(CLOSE, kind)]
        if token_id == channel.message_id:
            return []  # a stray marker inside a body is not text
        return [(TEXT, token_id)]


class ChannelBoundary:
    """Where the reasoning ends, for the token budget: :meth:`observe`
    returns True on the token that opens the first VISIBLE message. Already
    ``closed`` when the generation started inside one."""

    def __init__(self, parser: ChannelParser):
        self.parser = parser
        self.closed = parser.state == ANSWER

    def observe(self, token_id: int) -> bool:
        if self.closed:
            return False
        for event, payload in self.parser.feed(token_id):
            if event == OPEN and payload == ANSWER:
                self.closed = True
                return True
        return False


def _is_cjk(code_point: int) -> bool:
    """The CJK ideograph blocks, for the same reason the transformers text
    streamer checks them: such text has no spaces to hold a word back on."""
    return (0x4E00 <= code_point <= 0x9FFF or 0x3400 <= code_point <= 0x4DBF
            or 0x20000 <= code_point <= 0x2A6DF or 0x2A700 <= code_point <= 0x2B73F
            or 0x2B740 <= code_point <= 0x2B81F or 0x2B820 <= code_point <= 0x2CEAF
            or 0xF900 <= code_point <= 0xFAFF or 0x2F800 <= code_point <= 0x2FA1F)


class ChannelWriter:
    """Parser events in, canonical text out — the one writer the streamer
    and :func:`render_ids` share, so a streamed text and a text rebuilt from
    retained ids are the same bytes.

    Body tokens are decoded incrementally by the transformers text streamer's
    own rule (hold back the last partial word, flush on a newline), so a
    multi-token character is never emitted in halves.
    """

    def __init__(self, emit, decode):
        self._emit_text = emit
        self.decode = decode
        self.think_open = False
        self.wrote = False
        self._cache: list[int] = []
        self._printed = 0

    def resume(self, state: str) -> None:
        """Adopt the state a primed parser starts in: a continued reasoning
        message is an open block whose opening tag the prompt already holds."""
        if state == REASONING:
            self.think_open = True

    def _emit(self, text: str) -> None:
        if text:
            self.wrote = True
            self._emit_text(text)

    def _flush(self) -> None:
        if self._cache:
            text = self.decode(self._cache)
            self._emit(text[self._printed:])
        self._cache, self._printed = [], 0

    def _token(self, token_id: int) -> None:
        self._cache.append(int(token_id))
        text = self.decode(self._cache)
        if text.endswith("\n"):
            printable = text[self._printed:]
            self._cache, self._printed = [], 0
        elif text and _is_cjk(ord(text[-1])):
            printable = text[self._printed:]
            self._printed += len(printable)
        else:
            printable = text[self._printed:text.rfind(" ") + 1]
            self._printed += len(printable)
        self._emit(printable)

    def apply(self, events) -> None:
        for event, payload in events:
            if event == TEXT:
                self._token(payload)
                continue
            self._flush()
            if event == CLOSE:
                continue
            if payload == REASONING:
                if self.think_open:
                    self._emit(MESSAGE_GAP_TEXT)
                else:
                    self._emit((MESSAGE_GAP_TEXT if self.wrote else "")
                               + THINK_OPEN_TEXT)
                    self.think_open = True
            else:
                if self.think_open:
                    self._emit(THINK_CLOSE_TEXT)
                    self.think_open = False
                elif self.wrote:
                    self._emit(MESSAGE_GAP_TEXT)

    def finish(self) -> None:
        """End of the generation. Only an answer message closes the
        reasoning block: a generation that ends before one opens — cut off
        in its reasoning, cut off in the header that follows it, or stopped
        with no answer at all — leaves the block open, which the readers
        take as "no answer was written" and pass nothing on."""
        self._flush()


def render_ids(channel: Channel, tokenizer, token_ids, *, prompt_ids=None) -> str:
    """The canonical text of a finished generation's sampled ids: exactly
    what :class:`ChannelTextStreamer` streamed for them."""
    decode = _decoder(tokenizer)
    parser = ChannelParser(channel, decode)
    if prompt_ids is not None:
        parser.prime(prompt_ids)
    chunks: list[str] = []
    writer = ChannelWriter(chunks.append, decode)
    writer.resume(parser.state)
    ids = [int(i) for i in token_ids or ()]
    for token_id in ids:
        writer.apply(parser.feed(token_id))
    if not parser.opened:
        return unopened_text(channel, decode, ids)
    writer.finish()
    return "".join(chunks)


def unopened_text(channel: Channel, decode, ids) -> str:
    """The text of sampled ids that opened no message: nothing for a header
    a token cap cut off, the plain decode otherwise (``HEADER_TOKEN_LIMIT``)."""
    ids = [int(i) for i in ids or ()]
    if not ids:
        return ""
    if len(ids) <= HEADER_TOKEN_LIMIT and ids[-1] not in channel.end_ids:
        return ""
    return decode(ids)


class ChannelTextStreamer:
    """The ``put``/``end`` streamer ``generate()`` drives, yielding canonical
    text chunks. A drop-in for ``TextIteratorStreamer(skip_prompt=True)``:
    the first ``put`` is the prompt (read only to learn where it left off),
    every later one is sampled ids.

    Output with no message marker is held until the end and written as the
    plain decode, so a generation the grammar does not describe still yields
    its text — late, and never garbled.
    """

    _STOP = object()

    def __init__(self, tokenizer, channel: Channel, timeout: float | None = None):
        self.timeout = timeout
        self._queue: queue.Queue = queue.Queue()
        self._decode = _decoder(tokenizer)
        self._channel = channel
        self._parser = ChannelParser(channel, self._decode)
        self._writer = ChannelWriter(self._queue.put, self._decode)
        self._prompt_pending = True
        self._unopened: list[int] = []

    def put(self, value) -> None:
        shape = getattr(value, "shape", None)
        if shape is not None and len(shape) > 1:
            if shape[0] > 1:
                raise ValueError("ChannelTextStreamer only supports batch size 1")
            value = value[0]
        ids = [int(i) for i in (value.tolist() if hasattr(value, "tolist") else value)]
        if self._prompt_pending:
            self._prompt_pending = False
            self._parser.prime(ids)
            self._writer.resume(self._parser.state)
            return
        for token_id in ids:
            if not self._parser.opened:
                self._unopened.append(token_id)
            self._writer.apply(self._parser.feed(token_id))

    def end(self) -> None:
        if not self._parser.opened and self._unopened:
            text = unopened_text(self._channel, self._decode, self._unopened)
            if text:
                self._queue.put(text)
        else:
            self._writer.finish()
        self._unopened = []
        self._prompt_pending = True
        self._queue.put(self._STOP)

    def __iter__(self):
        return self

    def __next__(self) -> str:
        value = self._queue.get(timeout=self.timeout)
        if value is self._STOP:
            raise StopIteration
        return value
