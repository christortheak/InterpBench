"""One agent thinks at one level on every path that renders its prompt.

An agent file may declare ``reasoningEffort`` beside the legacy
``qwenThinkingEnabled`` boolean. These tests run the same agents through an
ordinary study, the span preflight, and both playground chat owners (streaming
and synchronous) on a real tiny model whose chat template writes each level as
a different token, and compare the token IDs each path feeds the model.

Three agents throughout: one that declares ``low`` in a study with no
reasoning budget (the level the legacy boolean cannot say), and the two legacy
boolean-only agents (true and false), whose calls and rendered tokens must stay
exactly what they were.
"""
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from steerlab_server.api import variant_chat
from steerlab_server.experiment import (agent_identity, condition_execution, instrumentation_evidence as evidence,
                                        model_capabilities, policy_execution, policy_spans, prompt_render, prompt_span)
from steerlab_server.experiment.model_variant import ModelVariant
from test_span_policies import published, span_settings

MODEL, REVISION = 'example/model', 'a' * 40
PROMPT = 'example selected example selected example'

#: Writes the thinking state as words of the vocabulary, so each level is its
#: own token: ``plain`` when thinking is off, ``think <level>`` when it is on
#: at a level, and ``think xhigh`` when it is on and no level is given (the
#: template's own default, the level the legacy boolean means).
TEMPLATE = ("{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}"
            "{% if enable_thinking is defined and enable_thinking %}"
            "think {{ reasoning_effort if reasoning_effort is defined else 'xhigh' }}"
            "{% else %}plain{% endif %}"
            "{% if add_generation_prompt %} assistant{% endif %}")
WORDS = ['[PAD]', '[EOS]', '[UNK]', 'example', 'selected', 'system', 'user', 'assistant', 'think', 'plain',
         'low', 'medium', 'high', 'xhigh', 'persona']

#: The agents, as the fields their files carry.
AGENTS = {
    'low': {'reasoningEffort': 'low'},
    'legacyTrue': {'qwenThinkingEnabled': True},
    'legacyFalse': {'qwenThinkingEnabled': False},
}
#: The level each agent's prompt is rendered at.
LEVEL = {'low': 'low', 'legacyTrue': 'xhigh', 'legacyFalse': 'off'}


def effort_llama():
    """A real one-layer Llama whose chat template renders each reasoning effort differently."""
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from steerlab_server.steering.hooks import HookedModel
    from steerlab_server.steering.model_loader import SteeredModel
    backend = Tokenizer(WordLevel({word: index for index, word in enumerate(WORDS)}, unk_token='[UNK]'))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='[PAD]', eos_token='[EOS]', unk_token='[UNK]')
    tokenizer.chat_template = TEMPLATE
    torch.manual_seed(3)
    lm = LlamaForCausalLM(LlamaConfig(vocab_size=len(WORDS), hidden_size=2, intermediate_size=4, num_hidden_layers=1,
                                      num_attention_heads=1, num_key_value_heads=1, max_position_embeddings=64,
                                      pad_token_id=0, eos_token_id=None)).eval()
    return SteeredModel(model=lm, tokenizer=tokenizer, hooked=HookedModel(lm), model_id=MODEL, revision=REVISION)


def agent(name, **changes):
    return ModelVariant.from_dict({'name': name, 'baseModelID': MODEL, 'baseRevision': REVISION,
                                   'promptMode': 'chatAssistant', **AGENTS[name], **changes})


def level_of(model, ids):
    """The level a rendered prompt's tokens carry, read back from the tokens themselves."""
    tokens = model.tokenizer.convert_ids_to_tokens([int(i) for i in ids])
    return tokens[tokens.index('think') + 1] if 'think' in tokens else 'off'


@pytest.fixture
def rendered(monkeypatch):
    """The token IDs of every prompt generation feeds the model, in order."""
    from steerlab_server.experiment import generate as generation
    seen, real = [], generation._stream_rendered

    def spy(model, prompt, **kwargs):
        seen.append([int(i) for i in prompt.input_ids])
        return real(model, prompt, **kwargs)

    monkeypatch.setattr(generation, '_stream_rendered', spy)
    return seen


def test_the_fixture_template_renders_each_level_as_its_own_token():
    model = effort_llama()
    record = prompt_render.capabilities_for(MODEL, tokenizer=model.tokenizer)
    assert record.is_probed and record.has_thinking_switch
    assert [record.effort_verdict(level) for level in prompt_render.REASONING_LEVELS] == [model_capabilities.ACCEPTED] * 4

    def ids(**inputs):
        return prompt_render.render(model.tokenizer, PROMPT, model_id=MODEL, **inputs).input_ids

    assert level_of(model, ids()) == 'off'
    assert level_of(model, ids(qwen_thinking_enabled=True)) == 'xhigh'
    for level in prompt_render.REASONING_LEVELS:
        assert level_of(model, ids(qwen_thinking_enabled=True, reasoning_effort=level)) == level
    # The legacy boolean and a declared xhigh are one prompt, token for token.
    assert ids(qwen_thinking_enabled=True) == ids(qwen_thinking_enabled=True, reasoning_effort='xhigh')
    assert len({tuple(ids(qwen_thinking_enabled=True, reasoning_effort=level))
                for level in prompt_render.REASONING_LEVELS}) == 4


# --- playground chat ---------------------------------------------------------------

def chat_request(form, **changes):
    fields = dict(variant_path='', max_tokens=2)
    fields.update({'text': PROMPT} if form == 'text' else {'messages': [{'role': 'user', 'content': PROMPT}]})
    fields.update(changes)
    return variant_chat.VariantChatRequest(**fields)


def chat(owner, model, variant, request):
    """One chat turn through one of the two owners; the synchronous owner's answer, or None."""
    if owner == 'streaming':
        list(variant_chat.stream_with_variant(model, variant, request))
        return None
    return variant_chat.generate_with_variant(model, variant, request)


def effective(model, variant, **study):
    """The agent's arm of an ordinary study on this model, as the run resolves it."""
    from steerlab_server.experiment.manifest import Manifest
    manifest = Manifest.from_dict({
        'name': 'example', 'modelID': MODEL, 'concepts': [], 'conditions': [], 'seeds': [0], 'maxTokens': 2,
        'temperature': 0.0, 'promptMode': 'chatAssistant',
        'variantConditions': [{'name': variant.name, 'artifactPath': 'runs/fit/agent.json', 'artifactHash': 'a' * 64,
                               'artifact': variant.to_dict()}], **study})
    [vc] = manifest.variant_conditions
    return manifest, condition_execution.effective_variant_condition(vc, manifest, model, None, wants_choice=False)


def study_arm(root, model, variant, prompts=(PROMPT,), **study):
    """Run the agent's arm through ``execute_condition``, the executor every study uses; its records."""
    from contextlib import closing
    from steerlab_server.experiment import resume
    manifest, eff = effective(model, variant, **study)
    directory = Path(root) / 'runs' / ('study-' + variant.name)
    directory.mkdir(parents=True, exist_ok=True)
    items = [{'id': f'item-{index}', 'prompt': text} for index, text in enumerate(prompts)]
    with closing(resume.GenerationWriter(str(directory))) as writer:
        condition_execution.execute_condition(
            model, eff, items, writer, name='example', manifest=manifest, experiment_hash='b' * 64,
            wants_choice=False, wants_sampled=True, reader_scorers=[], should_cancel=None, log=lambda _: None,
            root=str(root))
    return eff, [json.loads(line) for line in (directory / 'generations.jsonl').read_text().splitlines()]


@pytest.mark.parametrize('owner', ['streaming', 'synchronous'])
@pytest.mark.parametrize('form', ['text', 'messages'])
@pytest.mark.parametrize('name', list(AGENTS))
def test_chat_renders_the_agent_at_the_level_a_study_renders_it(owner, form, name, rendered, tmp_path):
    model = effort_llama()
    variant = agent(name)
    answer = chat(owner, model, variant, chat_request(form))
    study_arm(tmp_path, model, variant)
    in_chat, in_study = rendered
    assert level_of(model, in_chat) == LEVEL[name]
    assert in_chat == in_study
    if answer is not None:
        assert answer['reasoningEffort'] == LEVEL[name]


@pytest.mark.parametrize('owner', ['streaming', 'synchronous'])
@pytest.mark.parametrize('name', list(AGENTS))
def test_a_chat_without_the_agents_interventions_keeps_the_agents_level(owner, name, rendered):
    """Stripping removes what the agent does to the model, not how its prompt is written: the
    comparison a stripped turn is for differs from the agent's own turn only by the intervention."""
    model = effort_llama()
    chat(owner, model, agent(name), chat_request('messages', strip_interventions=True))
    [ids] = rendered
    assert level_of(model, ids) == LEVEL[name]


@pytest.mark.parametrize('owner', ['streaming', 'synchronous'])
@pytest.mark.parametrize('form', ['text', 'messages'])
@pytest.mark.parametrize('fields, handed', [
    ({'reasoningEffort': 'low'}, 'low'),
    ({'reasoningEffort': 'medium', 'qwenThinkingEnabled': True}, 'medium'),
    ({'reasoningEffort': 'high'}, 'high'),
    ({'reasoningEffort': 'on'}, 'on'),
    # These render alike with and without the level, so their call is the call it always was.
    ({'reasoningEffort': 'xhigh'}, None),
    ({'reasoningEffort': 'off'}, None),
    ({'qwenThinkingEnabled': True}, None),
    ({'qwenThinkingEnabled': False}, None),
    ({}, None),
])
def test_chat_hands_generation_the_level_exactly_when_a_study_does(owner, form, fields, handed, monkeypatch):
    calls = []

    def recorder(result):
        def fake(model, prompt, **kwargs):
            calls.append(kwargs)
            return result
        return fake

    for function in ('generate', 'generate_messages'):
        monkeypatch.setattr(variant_chat, function, recorder('an answer'))
    for function in ('stream_generate', 'stream_generate_messages'):
        monkeypatch.setattr(variant_chat, function, recorder(iter(['an answer'])))
    model = effort_llama()
    variant = ModelVariant.from_dict({'name': 'a', 'baseModelID': MODEL, 'baseRevision': REVISION,
                                      'systemPrompt': 'persona', 'temperature': 0.3, **fields})
    thinking = agent_identity.variant_reasoning_effort(variant) != 'off'
    # What the request can already override stays the request's.
    for request in (chat_request(form),
                    chat_request(form, strip_interventions=True),
                    chat_request(form, temperature=0.9, system_prompt='user', prompt_mode='rawCompletion')):
        calls.clear()
        chat(owner, model, variant, request)
        [kwargs] = calls
        expected = {'model_id': MODEL, 'max_tokens': 2,
                    'temperature': 0.3 if request.temperature is None else 0.9,
                    'injections': [],
                    'prompt_mode': request.prompt_mode or 'chatAssistant',
                    'system_prompt': request.system_prompt or 'persona',
                    'qwen_thinking_enabled': thinking}
        expected.update({'should_stop': None} if owner == 'streaming' else {'on_chunk': None})
        if form == 'messages':
            expected['continue_final_message'] = False
        if handed is not None:
            expected['reasoning_effort'] = handed
        assert kwargs == expected
        # The same condition a study arm with no reasoning budget applies.
        assert ('reasoning_effort' in kwargs) is agent_identity.effort_reaches_renderer(
            agent_identity.variant_reasoning_effort(variant), None)


# --- an ordinary study ---------------------------------------------------------------

def preflight_ids(model, eff, prompt=PROMPT):
    """The token IDs the span preflight resolves this arm's spans on."""
    return prompt_render.render(model.tokenizer, prompt, model_id=MODEL, **policy_spans.render_inputs(eff)).input_ids


@pytest.mark.parametrize('name', list(AGENTS))
def test_a_sampled_arm_generates_and_preflights_one_prompt(name, rendered, tmp_path):
    model = effort_llama()
    variant = agent(name)
    eff, records = study_arm(tmp_path, model, variant, seeds=[0, 1, 2], temperature=0.7)
    assert len(records) == 3 and len(rendered) == 3
    assert {level_of(model, ids) for ids in rendered} == {LEVEL[name]}
    # The preflight's inputs and the run's prompt-reading inputs render what generation read.
    assert all(ids == preflight_ids(model, eff) for ids in rendered)
    manifest, _ = effective(model, variant, seeds=[0, 1, 2], temperature=0.7)
    arm = condition_execution.run_arm_render_settings(manifest, None)[-1]
    assert arm == policy_spans.render_inputs(eff)
    # The stamp on every record names the level the prompt was rendered at.
    assert {record['agentReasoningEffort'] for record in records} == {LEVEL[name]}
    assert {record['condition'] for record in records} == {name}


def test_the_reasoning_keywords_are_one_rule_for_every_owner():
    """``execute_condition``, the span preflight, the prompt-reading record, and chat all read
    :func:`agent_identity.generation_reasoning_kwargs`."""
    keywords = agent_identity.generation_reasoning_kwargs
    # A reasoning budget is the study's: with one, the level and the budget go together.
    assert keywords('low', 64, agent_backed=True) == {'reasoning_effort': 'low', 'reasoning_max_tokens': 64}
    assert keywords('xhigh', 64, agent_backed=False) == {'reasoning_effort': 'xhigh', 'reasoning_max_tokens': 64}
    # Without one, only an agent's level that the legacy boolean cannot say.
    assert keywords('low', None, agent_backed=True) == {'reasoning_effort': 'low'}
    assert keywords('on', None, agent_backed=True) == {'reasoning_effort': 'on'}
    for effort in ('off', 'xhigh'):
        assert keywords(effort, None, agent_backed=True) == {}
    for effort in prompt_render.REASONING_EFFORTS:
        assert keywords(effort, None, agent_backed=False) == {}


def span_agent(root, model, name):
    """The agent, steered while the model reads a declared part of the user prompt."""
    settings = span_settings(root, model)
    settings['binding']['rendering'] = 'chatTemplate'
    return agent(name, interventionPolicies=[published(settings, root)])


@pytest.mark.parametrize('name', list(AGENTS))
def test_a_span_arm_resolves_its_span_on_the_prompt_generation_reads(name, rendered, tmp_path):
    model = effort_llama()
    eff, records = study_arm(tmp_path, model, span_agent(tmp_path, model, name))
    [ids] = rendered
    assert level_of(model, ids) == LEVEL[name]
    assert preflight_ids(model, eff) == ids
    [record] = records
    evidence.validate_record(record)
    [span] = record['interventionDecisions']['spans']
    assert span['promptTokensSHA256'] == policy_spans.token_ids_sha256(ids)
    # The span is the user's text, wherever the level's token falls after it.
    tokens = model.tokenizer.convert_ids_to_tokens(ids)
    [[start, end]] = span['tokenRanges']
    assert tokens[start:end] == ['selected', 'example']
    assert record['agentReasoningEffort'] == LEVEL[name]


def span_study(root, model, variant):
    """An agent-comparison study on disk whose one agent arm carries a span policy; its items file."""
    from steerlab_server.experiment import experiment_store as store
    store.create('spans', model_id=MODEL, revision=REVISION, root=str(root))
    raw = store.load_raw('spans', str(root))
    raw.update(studyType='agentComparison', seeds=[0], temperature=0.0, maxTokens=2,
               outcomeInstruments=['sampledText'], promptMode='chatAssistant',
               variantConditions=[{'name': variant.name, 'artifactPath': 'runs/fit/agent.json',
                                   'artifactHash': 'a' * 64, 'artifact': variant.to_dict()}])
    store.save_raw(raw, str(root))
    # The workspace's record of this model's chat template, as a probe leaves it: what the
    # checks before a run read to know the template takes the agent's level.
    model_capabilities.write_record(
        model_capabilities.probe_tokenizer(model.tokenizer, model_id=MODEL, revision=REVISION), str(root))
    path = Path(root) / 'prompts/tasks/items.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'id': 'item-0', 'prompt': PROMPT}) + '\n')
    return str(path)


@pytest.mark.parametrize('name', list(AGENTS))
def test_a_single_prompt_span_study_runs_on_the_prompt_its_preflight_resolved(name, rendered, tmp_path):
    """The whole run: the preflight resolves the span before any generation and writes the
    sidecar, then generation renders the same tokens, so the mismatch guard has nothing to refuse."""
    from steerlab_server.experiment import tasks

    @contextmanager
    def provider(model_id, revision=None):
        yield model

    model = effort_llama()
    prompts = span_study(tmp_path, model, span_agent(tmp_path, model, name))
    run = Path(tasks.run('spans', prompts, str(tmp_path), model_provider=provider, log=lambda *_: None))
    records = [json.loads(line) for line in (run / 'generations.jsonl').read_text().splitlines()]
    assert not any('error' in record for record in records)
    generated = {record['condition']: ids for record, ids in zip(records, rendered, strict=True)}
    assert set(generated) == {'baseline', name}
    assert level_of(model, generated[name]) == LEVEL[name] and level_of(model, generated['baseline']) == 'off'
    sidecar = json.loads((run / policy_spans.SIDECAR_FILENAME).read_text())
    [(identifier, resolved)] = sidecar['resolutions'].items()
    # What the preflight resolved is what generation read, and the record references it.
    assert resolved['promptTokensSHA256'] == policy_spans.token_ids_sha256(generated[name])
    [record] = [record for record in records if record['condition'] == name]
    evidence.validate_record(record)
    [span] = record['interventionDecisions']['spans']
    assert span['spanEvidenceSHA256'] == identifier == policy_spans.evidence_id(resolved)
    assert span['promptTokensSHA256'] == resolved['promptTokensSHA256']
    assert record['agentReasoningEffort'] == LEVEL[name]


def test_the_render_mismatch_guard_still_refuses_a_span_resolved_on_another_prompt():
    """The guard this fix leaves alone: a span resolved with other inputs than the prompt was
    rendered with is refused, never applied to the wrong tokens."""
    model = effort_llama()
    low = prompt_render.render(model.tokenizer, PROMPT, model_id=MODEL, qwen_thinking_enabled=True,
                               reasoning_effort='low')
    resolutions = policy_spans.SpanResolutions(model.tokenizer, MODEL)
    declaration = {'kind': 'substring', 'text': 'selected example', 'occurrence': 1}
    stale = {'prompt_mode': 'chatAssistant', 'system_prompt': None, 'qwen_thinking_enabled': True,
             'reasoning_effort': None}
    with pytest.raises(prompt_span.SpanRefusal) as raised:
        resolutions.resolve(declaration, prompt=PROMPT, render=stale, rendered=low)
    assert raised.value.code == prompt_span.RENDER_MISMATCH


# --- what the chat's answer says -------------------------------------------------------

def events(text):
    return [json.loads(line[5:]) for line in text.splitlines() if line.startswith('data:')]


def chat_client(tmp_path, monkeypatch, model):
    """The chat routes over a real registry whose loader hands back ``model``."""
    pytest.importorskip('fastapi')
    pytest.importorskip('httpx')
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from steerlab_server.api import model_registry
    from steerlab_server.api.routes import ServiceState, build_router
    monkeypatch.setenv('STEERLAB_JOBS_DB', str(tmp_path / 'jobs.sqlite'))
    monkeypatch.setenv('STEERLAB_ROOT', str(tmp_path))
    monkeypatch.setattr(model_registry.model_loader, 'available_devices', lambda: ['cpu'])
    monkeypatch.setattr(model_registry.model_loader, 'load',
                        lambda model_id, revision=None, dtype='auto', device=None: model)
    state = ServiceState()
    app = FastAPI()
    app.include_router(build_router(state))
    return TestClient(app), state


@pytest.mark.parametrize('name', list(AGENTS))
def test_the_chat_answer_names_the_effort_the_turn_used(name, rendered, tmp_path, monkeypatch):
    model = effort_llama()
    client, state = chat_client(tmp_path, monkeypatch, model)
    body = {'variant': agent(name).to_dict(), 'messages': [{'role': 'user', 'content': PROMPT}], 'maxTokens': 2}
    # The synchronous answer: a field of the body.
    answer = client.post('/api/variant/generate', json=body)
    assert answer.status_code == 200, answer.text
    assert answer.json()['reasoningEffort'] == LEVEL[name]
    # The stream: a field of the final event, on both forms of the route.
    for extra in ({}, {'requireLoaded': True}):
        stream = client.post('/api/variant/generate/stream', json={**body, **extra})
        assert stream.status_code == 200, stream.text
        done = events(stream.text)[-1]
        assert done['done'] is True and done['reasoningEffort'] == LEVEL[name]
    # And each of the three turns was rendered at the level its answer names.
    assert [level_of(model, ids) for ids in rendered] == [LEVEL[name]] * 3


def test_the_final_event_names_the_process_that_generated(tmp_path, monkeypatch):
    """Three stamps that can differ: the build this process started from, the commit on its
    disk now (a deploy moves it), and the build of whatever answers a client's capability read
    (a cluster's controller, where the worker generates). The final event carries the first,
    read in the process that ran the turn."""
    from steerlab_server import build_identity
    from steerlab_server.api import profile
    monkeypatch.setattr(build_identity, 'engine_version', lambda: 'steerlab-server 0.9.25+started')
    monkeypatch.setattr(build_identity, 'deployed_commit', lambda: 'ondisk')
    monkeypatch.setattr(profile, 'RUNNING_ENGINE_VERSION', 'steerlab-server 0.9.25+controller')
    monkeypatch.setenv('STEERLAB_SERVER_ROLE', 'workstation')
    model = effort_llama()
    client, state = chat_client(tmp_path, monkeypatch, model)
    answered = client.get('/api/capabilities').json()
    assert answered['deployedBuildCommit'] == 'ondisk'
    assert answered['runningEngineVersion'] == 'steerlab-server 0.9.25+controller'
    body = {'variant': agent('low').to_dict(), 'messages': [{'role': 'user', 'content': PROMPT}], 'maxTokens': 2}
    for extra in ({}, {'requireLoaded': True}):
        stream = client.post('/api/variant/generate/stream', json={**body, **extra})
        assert stream.status_code == 200, stream.text
        done = events(stream.text)[-1]
        assert done['generatedBy'] == {
            'engine': 'python-hf-transformers', 'version': 'steerlab-server 0.9.25+started',
            'role': 'workstation'}


def test_the_named_effort_is_the_one_the_template_renders():
    """As a study's ``agentReasoningEffort`` stamp does: a level on a template with no thinking
    switch is ``off``, since nothing of it reaches the prompt."""
    model = effort_llama()
    # A request that names no prompt mode: the turn renders in the agent's own, the chat template.
    request = chat_request('text')
    assert variant_chat.effective_reasoning_effort(model, agent('low'), request) == 'low'
    model.tokenizer.chat_template = "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}assistant"
    assert variant_chat.effective_reasoning_effort(model, agent('low'), request) == 'off'
    # A test double with no tokenizer answers from the model id, as every other reader does.
    double = SimpleNamespace(model_id='org/model', revision=None)
    assert variant_chat.effective_reasoning_effort(double, agent('legacyTrue'), request) == 'off'
