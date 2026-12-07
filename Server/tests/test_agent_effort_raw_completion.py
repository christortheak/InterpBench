"""A record names the thinking the model's input actually carried, in raw completion too.

A raw completion bypasses the chat template. All it can say about thinking is the soft
switch appended to the text: `` /think`` or `` /no_think`` on a model whose template has a
thinking switch, and nothing at all on a model without one. So an agent that declares a
level (``low``, ``high``) and uses raw completion feeds the model the same tokens as one
that declares plain ``on``, and its records must say ``on``, never the level.

These tests run agents through every owner that stamps an effort (both playground chat
routes, an ordinary study's records, and a panel turn) on the real one-layer model whose
chat template writes each level as its own token. Each compares the token IDs the model
was fed with what the record says. The same agents in chat-template mode are the positive
control: there the levels render differently, and the records name them.

The level the agent ASKED for stays where it always was: in the agent file, which a study
record names by path and hash, the study's frozen manifest carries whole, a panel's pinned
scenario names per seat, and the synchronous chat answer carries whole.
"""
import json
from contextlib import closing
from pathlib import Path

import pytest

from steerlab_server.experiment import (agent_identity, condition_execution, multi_agent,
                                        prompt_render)
from steerlab_server.experiment.manifest import Manifest
from steerlab_server.experiment.model_variant import ModelVariant

import test_agent_create as base
from test_agent_effort_paths import (MODEL, PROMPT, REVISION, chat_client, effort_llama, events,
                                     rendered)  # noqa: F401 - rendered is a fixture
from test_agent_round2 import study_with_arm
from test_panel_agent_wiring import panel_study

RAW, CHAT = prompt_render.RAW_COMPLETION, prompt_render.CHAT_ASSISTANT

#: What each declared effort is recorded as in raw completion, on a model whose template
#: has a thinking switch: the soft switch says on or off and nothing more.
RAW_STAMP = {'off': 'off', 'on': 'on', 'low': 'on', 'medium': 'on', 'high': 'on', 'xhigh': 'on'}

#: A chat template with no thinking switch: it renders the same text whatever it is told.
PLAIN_TEMPLATE = "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}assistant"


def plain_llama():
    """The same one-layer model with a chat template that has no thinking switch."""
    model = effort_llama()
    model.tokenizer.chat_template = PLAIN_TEMPLATE
    return model


def agent(effort, mode, name=None):
    """An agent that declares ``effort`` and renders its prompts in ``mode``."""
    return ModelVariant.from_dict({
        'name': name or f'{effort}-{mode}', 'baseModelID': MODEL, 'baseRevision': REVISION,
        'promptMode': mode, 'reasoningEffort': effort})


def record_of(model):
    return prompt_render.capabilities_for(MODEL, tokenizer=model.tokenizer, revision=REVISION)


# --- the renderer, and the one rule that reads it -------------------------------------


def test_a_raw_completion_carries_the_soft_switch_and_no_level():
    """What the stamp must agree with: the text the raw renderer itself produces."""
    model = effort_llama()

    def text(effort, mode=RAW, of=model):
        return prompt_render.render(of.tokenizer, PROMPT, model_id=MODEL, prompt_mode=mode,
                                    reasoning_effort=effort)

    assert text('off').text == PROMPT + ' /no_think'
    for effort in ('on', *prompt_render.REASONING_LEVELS):
        assert text(effort).text == PROMPT + ' /think'
        assert text(effort).input_ids == text('on').input_ids
    assert text('off').input_ids != text('on').input_ids
    # A model with no thinking switch gets no suffix at all, whatever is declared.
    plain = plain_llama()
    for effort in prompt_render.REASONING_EFFORTS:
        assert text(effort, of=plain).text == PROMPT
    # The positive control: the chat template writes each level differently.
    assert len({tuple(text(level, CHAT).input_ids)
                for level in prompt_render.REASONING_LEVELS}) == 4


@pytest.mark.parametrize('effort', prompt_render.REASONING_EFFORTS)
def test_the_stamp_follows_the_renderer_that_produced_the_input(effort):
    model, plain = effort_llama(), plain_llama()
    stamp = agent_identity.rendered_effort
    # Raw completion: on or off, as the appended switch says.
    assert stamp(effort, MODEL, record_of(model), prompt_mode=RAW) == RAW_STAMP[effort]
    # Chat template: unchanged, the level itself on a template that reads it.
    assert stamp(effort, MODEL, record_of(model), prompt_mode=CHAT) == effort
    # No thinking switch: nothing of the effort reaches the input in either mode.
    for mode in (RAW, CHAT):
        assert stamp(effort, MODEL, record_of(plain), prompt_mode=mode) == 'off'


# --- playground chat, both routes -----------------------------------------------------


def chat_stamps(client, body):
    """The effort each chat route names for one request: the synchronous answer's field,
    then the final event of the stream on both forms of that route."""
    answer = client.post('/api/variant/generate', json=body)
    assert answer.status_code == 200, answer.text
    named = [answer.json()['reasoningEffort']]
    for extra in ({}, {'requireLoaded': True}):
        stream = client.post('/api/variant/generate/stream', json={**body, **extra})
        assert stream.status_code == 200, stream.text
        done = events(stream.text)[-1]
        assert done['done'] is True
        named.append(done['reasoningEffort'])
    return named


def chat_body(effort, *, source, form):
    """A chat request that renders in raw completion: because the agent's own file selects
    it (``agent``), or because the request overrides a chat-template agent (``request``)."""
    body = {'variant': agent(effort, RAW if source == 'agent' else CHAT).to_dict(), 'maxTokens': 2}
    body.update({'text': PROMPT} if form == 'text'
                else {'messages': [{'role': 'user', 'content': PROMPT}]})
    if source == 'request':
        body['promptMode'] = RAW
    return body


@pytest.mark.parametrize('form', ['text', 'messages'])
@pytest.mark.parametrize('source', ['agent', 'request'])
def test_a_raw_chat_turn_names_on_for_every_level(source, form, rendered, tmp_path, monkeypatch):
    model = effort_llama()
    client, _ = chat_client(tmp_path, monkeypatch, model)
    fed = {}
    for effort in ('low', 'high', 'on', 'off'):
        rendered.clear()
        assert chat_stamps(client, chat_body(effort, source=source, form=form)) \
            == [RAW_STAMP[effort]] * 3
        # The synchronous turn and both streamed turns read one input.
        assert len(rendered) == 3 and rendered[0] == rendered[1] == rendered[2]
        fed[effort] = rendered[0]
    # The two levels and plain on fed the model the same tokens; off did not.
    assert fed['low'] == fed['high'] == fed['on']
    assert fed['off'] != fed['on']


@pytest.mark.parametrize('source', ['agent', 'request'])
def test_a_raw_chat_turn_on_a_model_with_no_thinking_switch_names_off(
        source, rendered, tmp_path, monkeypatch):
    model = plain_llama()
    client, _ = chat_client(tmp_path, monkeypatch, model)
    fed = []
    for effort in ('low', 'high', 'off'):
        rendered.clear()
        assert chat_stamps(client, chat_body(effort, source=source, form='text')) == ['off'] * 3
        fed.append(rendered[0])
    assert fed[0] == fed[1] == fed[2]


@pytest.mark.parametrize('form', ['text', 'messages'])
def test_a_chat_template_turn_still_names_the_level(form, rendered, tmp_path, monkeypatch):
    """The positive control: in chat-template mode the levels are different inputs, and each
    answer names its own."""
    model = effort_llama()
    client, _ = chat_client(tmp_path, monkeypatch, model)
    fed = {}
    for effort in ('low', 'high'):
        rendered.clear()
        body = chat_body(effort, source='agent', form=form)
        body['variant']['promptMode'] = CHAT
        assert chat_stamps(client, body) == [effort] * 3
        fed[effort] = rendered[0]
    assert fed['low'] != fed['high']


def test_a_request_can_take_a_raw_agent_back_to_the_chat_template(rendered, tmp_path, monkeypatch):
    """The stamp reads the mode the turn rendered with, which is the request's when it names
    one: a raw agent asked for a chat-template turn names its level again."""
    model = effort_llama()
    client, _ = chat_client(tmp_path, monkeypatch, model)
    body = chat_body('low', source='agent', form='text')
    body['promptMode'] = CHAT
    assert chat_stamps(client, body) == ['low'] * 3


# --- an ordinary study's records ------------------------------------------------------


def study_records(root, model, variant):
    """Run the agent's arm through the executor every study uses; its records."""
    from steerlab_server.experiment import resume
    manifest = Manifest.from_dict({
        'name': 'example', 'modelID': MODEL, 'concepts': [], 'conditions': [], 'seeds': [0],
        'maxTokens': 2, 'temperature': 0.0, 'promptMode': CHAT,
        'variantConditions': [{'name': variant.name, 'artifactPath': 'runs/fit/agent.json',
                               'artifactHash': 'a' * 64, 'artifact': variant.to_dict()}]})
    [vc] = manifest.variant_conditions
    eff = condition_execution.effective_variant_condition(vc, manifest, model, None,
                                                         wants_choice=False)
    directory = Path(root) / 'runs' / ('study-' + variant.name)
    directory.mkdir(parents=True, exist_ok=True)
    with closing(resume.GenerationWriter(str(directory))) as writer:
        condition_execution.execute_condition(
            model, eff, [{'id': 'item-0', 'prompt': PROMPT}], writer, name='example',
            manifest=manifest, experiment_hash='b' * 64, wants_choice=False, wants_sampled=True,
            reader_scorers=[], should_cancel=None, log=lambda _: None, root=str(root))
    return manifest, [json.loads(line)
                      for line in (directory / 'generations.jsonl').read_text().splitlines()]


def test_a_raw_agent_arm_records_on_for_every_level(rendered, tmp_path):
    model = effort_llama()
    fed = {}
    for effort in ('low', 'high', 'on', 'off'):
        rendered.clear()
        manifest, [record] = study_records(tmp_path, model, agent(effort, RAW))
        [fed[effort]] = rendered
        assert record['agentReasoningEffort'] == RAW_STAMP[effort]
        # The record says the arm rendered raw, and names the agent file by path and hash;
        # the study's manifest carries that file whole, with the level it declares.
        assert record['promptMode'] == RAW
        assert (record['variantArtifactPath'], record['variantArtifactHash']) \
            == ('runs/fit/agent.json', 'a' * 64)
        [arm] = manifest.raw['variantConditions']
        assert arm['artifact']['reasoningEffort'] == effort
    assert fed['low'] == fed['high'] == fed['on']
    assert fed['off'] != fed['on']


def test_a_raw_agent_arm_on_a_model_with_no_thinking_switch_records_off(rendered, tmp_path):
    model = plain_llama()
    fed = []
    for effort in ('low', 'high', 'off'):
        rendered.clear()
        _, [record] = study_records(tmp_path, model, agent(effort, RAW))
        assert record['agentReasoningEffort'] == 'off'
        fed += rendered
    assert fed[0] == fed[1] == fed[2]


def test_a_chat_template_agent_arm_still_records_the_level(rendered, tmp_path):
    """The positive control: the same two agents in chat-template mode are different
    inputs, and each arm's records name its own level."""
    model = effort_llama()
    fed = {}
    for effort in ('low', 'high'):
        rendered.clear()
        _, [record] = study_records(tmp_path, model, agent(effort, CHAT))
        [fed[effort]] = rendered
        assert record['agentReasoningEffort'] == effort
        assert record['promptMode'] == CHAT
    assert fed['low'] != fed['high']


# --- a panel seat ----------------------------------------------------------------------


def seat_turn(root, model, variant):
    """Play a one-turn panel whose seat is cast with the agent, on the real model; the
    turn's record."""
    root = Path(root) / ('panel-' + variant.name)
    root.mkdir(parents=True)
    path = root / 'seat-agent.json'
    path.write_text(json.dumps(variant.to_dict()))
    scenario = multi_agent.Scenario(
        name='p', base_model_id=MODEL, max_tokens=2,
        agents=[multi_agent.Agent(id='a', name='Ava', base_model_id=MODEL,
                                  variant_artifact_path=str(path))],
        turns=[multi_agent.Turn(id='t1', title='Ava speaks', speaker_agent_id='a',
                                prompt_template=PROMPT, output_label='ava1', routing='all')])
    multi_agent.run_scenario(model, scenario, run_dir=str(root), temperature=0.0)
    [record] = [json.loads(line) for line in (root / 'turns.jsonl').read_text().splitlines()]
    return record


def test_a_raw_panel_seat_records_on_for_every_level(rendered, tmp_path):
    model = effort_llama()
    fed = {}
    for effort in ('low', 'high', 'on', 'off'):
        rendered.clear()
        record = seat_turn(tmp_path, model, agent(effort, RAW))
        [fed[effort]] = rendered
        assert record['reasoningEffort'] == RAW_STAMP[effort]
    assert fed['low'] == fed['high'] == fed['on']
    assert fed['off'] != fed['on']


def test_a_raw_panel_seat_on_a_model_with_no_thinking_switch_records_off(rendered, tmp_path):
    model = plain_llama()
    fed = []
    for effort in ('low', 'high', 'off'):
        rendered.clear()
        assert seat_turn(tmp_path, model, agent(effort, RAW))['reasoningEffort'] == 'off'
        fed += rendered
    assert fed[0] == fed[1] == fed[2]


def test_a_chat_template_panel_seat_still_records_the_level(rendered, tmp_path):
    model = effort_llama()
    fed = {}
    for effort in ('low', 'high'):
        rendered.clear()
        assert seat_turn(tmp_path, model, agent(effort, CHAT))['reasoningEffort'] == effort
        [fed[effort]] = rendered
    assert fed['low'] != fed['high']


# --- said before the queue -------------------------------------------------------------

#: The sentence both engines say (Swift twin: ``ModelVariantArtifact.rawCompletionLevelNote``,
#: pinned by ``RawCompletionEffortTests``).
ARM_NOTE = ("agent arm 'arm': this agent uses raw completion, which can only switch thinking "
            "on or off, so its level low runs as on, and its records say on.")


@pytest.mark.parametrize('fields, noted', [
    ({'promptMode': RAW, 'reasoningEffort': 'low'}, True),
    ({'promptMode': RAW, 'reasoningEffort': 'xhigh', 'qwenThinkingEnabled': True}, True),
    # Plain on and off are what a raw completion can say, so nothing is lost.
    ({'promptMode': RAW, 'reasoningEffort': 'on'}, False),
    ({'promptMode': RAW, 'reasoningEffort': 'off'}, False),
    # The thinking switch alone declares no level.
    ({'promptMode': RAW, 'qwenThinkingEnabled': True}, False),
    # The chat template carries a level.
    ({'promptMode': CHAT, 'reasoningEffort': 'low'}, False),
    ({'reasoningEffort': 'low'}, False),
])
def test_a_raw_agent_that_declares_a_level_is_noted(fields, noted):
    note = agent_identity.raw_completion_level_note("agent arm 'arm'", fields)
    if noted:
        level = fields['reasoningEffort']
        assert note == ARM_NOTE.replace('level low', f'level {level}')
    else:
        assert note is None


def test_verify_says_a_raw_agent_arms_level_runs_as_on(tmp_path, capsys, monkeypatch):
    manifest = study_with_arm(tmp_path, {'promptMode': RAW, 'reasoningEffort': 'low'},
                              model='Qwen/Qwen3.8-27B')
    assert agent_identity.manifest_raw_completion_level_notes(manifest, str(tmp_path)) == [ARM_NOTE]
    # An advisory, never a refusal: the arm breaks no rule.
    assert agent_identity.manifest_arm_problems(manifest, str(tmp_path)) == []
    monkeypatch.setattr(Manifest, 'verify', lambda self, root=None: [])
    code, document = base.cli(tmp_path, capsys, 'experiment', 'verify', 'study')
    assert code == 0, document
    assert [a['detail'] for a in document['advisories']
            if a['code'] == 'agentLevelRunsAsOn'] == [ARM_NOTE]


def test_verify_says_nothing_of_a_chat_template_agent_arm(tmp_path, capsys, monkeypatch):
    study_with_arm(tmp_path, {'promptMode': CHAT, 'reasoningEffort': 'low'},
                   model='Qwen/Qwen3.8-27B')
    monkeypatch.setattr(Manifest, 'verify', lambda self, root=None: [])
    code, document = base.cli(tmp_path, capsys, 'experiment', 'verify', 'study')
    assert code == 0, document
    assert not [a for a in document['advisories'] if a['code'] == 'agentLevelRunsAsOn']


def test_verify_says_a_raw_seat_agents_level_runs_as_on(tmp_path, capsys, monkeypatch):
    manifest = panel_study(tmp_path, {'promptMode': RAW, 'reasoningEffort': 'medium'})
    note = ARM_NOTE.replace("agent arm 'arm'", "seat 'Ava'").replace('level low', 'level medium')
    assert agent_identity.manifest_raw_completion_level_notes(manifest, str(tmp_path)) == [note]
    # An advisory, never a refusal: the seat's agent breaks no rule.
    assert agent_identity.manifest_arm_problems(manifest, str(tmp_path)) == []
    monkeypatch.setattr(Manifest, 'verify', lambda self, root=None: [])
    code, document = base.cli(tmp_path, capsys, 'experiment', 'verify', 'study')
    assert code == 0, document
    assert [a['detail'] for a in document['advisories']
            if a['code'] == 'agentLevelRunsAsOn'] == [note]


def test_a_panel_that_is_not_the_pinned_one_is_not_noted(tmp_path):
    """As the seat rules read it: a stale file at the pinned path says nothing of the
    study's seats."""
    manifest = panel_study(tmp_path, {'promptMode': RAW, 'reasoningEffort': 'medium'})
    assert len(agent_identity.manifest_raw_completion_level_notes(manifest, str(tmp_path))) == 1
    manifest.raw['multiAgentScenarioHash'] = '0' * 64
    assert agent_identity.manifest_raw_completion_level_notes(manifest, str(tmp_path)) == []
