"""A sweep's memory check measures the prompts its objective reads.

A sweep whose objective is ``logprobShift`` reads its choice rows for the
baseline, every cell, and every matched control. The submission's memory
check measured prompts only for a run, so a sweep on a 100,000-token decision
item was sized for the 2,048-token allowance, answered "fits", and was sent
the default reading whatever the card. Now the check counts the declared
choice files as the sweep's objective renders them, sizes the card by the
longest, and plans the reading from it.

End to end through ``submit_study`` and ``submit_run_bundle`` (dry runs;
nothing reaches a scheduler), on the 27B hybrid of
``test_prompt_reading_submission.py``, whose stand-in tokenizer counts one
token per word.
"""
import json

from steerlab_server.api import submissions as sub
from steerlab_server.experiment import bundles
from steerlab_server.experiment import prompt_reading as pr
from steerlab_server.experiment.manifest import Manifest
from test_prompt_reading_submission import (LONG, SHORT, _edit, _jobs,
                                            _memory, _plan_in, _submit, site)  # noqa: F401 - fixture

CHOICES = "prompts/dev/choices.jsonl"
PACKET = 100_000


def _row(row_id, words, **extra):
    return json.dumps({"id": row_id, "prompt": " ".join(["w"] * words),
                       "options": ["A", "B"], "target": "A", **extra}) + "\n"


def _sweep(site, objective, files):
    """Give the study a sweep with this objective and write its files."""
    root = site["root"]
    for rel, text in {"prompts/dev/dev.jsonl": '{"text": "Write about the town."}\n',
                      "prompts/batteries/b.jsonl":
                          '{"prompt": "What is 1+1?", "answer": "2"}\n',
                      **files}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _edit(site, sweep={"layerFractions": [0.5], "alphas": [0.1],
                       "devPromptsFile": "prompts/dev/dev.jsonl",
                       "batteryFile": "prompts/batteries/b.jsonl",
                       "maxTokens": 80, "selection": {"objective": objective}})


def _logprob_shift(site, words=PACKET):
    _sweep(site, {"metric": "logprobShift", "choicePromptsFile": CHOICES},
           {CHOICES: _row("packet", words) + _row("note", 900)})


def test_a_sweep_is_sized_by_its_longest_choice_prompt(site):
    _logprob_shift(site)
    submission = _submit(site, verb="sweep")
    memory = _memory(submission)
    data = memory["data"]
    assert data["promptLengthMeasured"] is True
    assert data["promptsMeasured"] == "sweepChoicePrompts"
    # The 100,000-word packet, not the study's 217,230-token task prompts
    # (a sweep never reads those) and not the 2,048-token allowance.
    assert data["longestPromptTokens"] == PACKET
    # A choice readout generates nothing: the prompt and one option token,
    # not the prompt plus the study's 8,192-token maxTokens.
    assert data["longestOptionTokens"] == 1
    assert data["contextTokens"] == PACKET + 1
    assert (data["sweepSizedBy"], data["promptTokensBasis"]) == (
        "choiceReadout", "measured")
    assert "promptLengthNotMeasured" not in data
    assert ("Sized for the longest of the sweep's choice prompts "
            "(100,000 tokens)") in memory["message"]
    assert "was not measured" not in memory["message"]
    # The plan every job is sent was chosen for that length.
    plan = _plan_in(submission.command)
    assert plan["basis"]["longestPromptTokens"] == PACKET
    assert plan["basis"]["promptLengthMeasured"] is True


def test_a_choice_prompt_the_card_cannot_hold_refuses_before_the_queue(site):
    # 51.75 GiB of weights and 65,536 bytes of cache per token over
    # 217,230 + 1 tokens: 65.0 GiB, more than a 64 GB card.
    _logprob_shift(site, words=LONG)
    memory = _memory(_submit(site, verb="sweep", vram=64))
    assert memory["status"] == "fail"
    assert memory["data"]["memoryFit"] == "exceeds"
    assert memory["data"]["longestPromptTokens"] == LONG
    assert memory["data"]["contextTokens"] == LONG + 1


def test_a_short_choice_prompt_changes_nothing_about_the_price(site):
    """The sweep's generations still need what they needed: a choice prompt
    shorter than that is reported, and the card is sized as before."""
    _sweep(site, {"metric": "markerDensity"}, {})
    before = _memory(_submit(site, verb="sweep", vram=64))
    _logprob_shift(site, words=900)
    memory = _memory(_submit(site, verb="sweep", vram=64))
    data = memory["data"]
    assert memory["status"] == before["status"] != "fail"
    assert data["contextTokens"] == before["data"]["contextTokens"] == 2048 + 8192
    assert data["estimatedBytes"] == before["data"]["estimatedBytes"]
    assert (data["longestPromptTokens"], data["sweepSizedBy"],
            data["promptTokensBasis"]) == (900, "generationAllowance", "allowance")
    assert ("The sweep's longest choice prompt is 900 tokens, less than its "
            "generations need, so the cache is sized as before") in memory["message"]


def test_the_choice_prompt_and_the_generation_budget_are_never_added(site):
    """A choice readout reads its prompt and its options; a generation reads
    a development prompt and writes up to the budget. No pass holds both, so
    a large reasoning budget beside a long choice prompt must not refuse a
    sweep that the same card ran before."""
    _sweep(site, {"metric": "markerDensity"}, {})
    _edit(site, reasoningEffort="medium", reasoningMaxTokens=98_304)
    before = _memory(_submit(site, verb="sweep", vram=60))
    assert before["status"] != "fail"
    _logprob_shift(site)                      # a 100,000-token choice prompt
    memory = _memory(_submit(site, verb="sweep", vram=60))
    data = memory["data"]
    # 2,048 + 8,192 + 98,304 for a generation is more than 100,000 + 1.
    assert data["contextTokens"] == 2048 + 8192 + 98_304
    assert data["sweepSizedBy"] == "generationAllowance"
    assert data["certainBytes"] == before["data"]["certainBytes"]
    assert memory["status"] == before["status"]


def test_the_planner_steps_the_reading_down_for_a_long_choice_prompt(site):
    """What the measurement is for: on a card where the default chunk is
    estimated not to fit the longest prompt, the sweep is sent a smaller
    one, as a run of a study with that prompt is."""
    _logprob_shift(site, words=LONG)
    swept = _submit(site, verb="sweep", vram=74)
    _edit(site, sweep=None)
    run = _submit(site, vram=74)            # the task prompts' longest is LONG too
    assert pr.rule_of_plan(_plan_in(swept.command)) == \
        pr.rule_of_plan(_plan_in(run.command))
    assert pr.rule_of_plan(_plan_in(swept.command))["chunkTokens"] == 2048
    assert _plan_in(swept.command)["basis"]["steppedDownFrom"]["chunkTokens"] == 4096


def test_per_concept_choice_files_are_sized_by_the_longest_of_them(site):
    other = "prompts/dev/choices-fair.jsonl"
    _sweep(site, {"metric": "logprobShift", "choicePromptsFiles": {"fair": other}},
           {other: _row("a", 700) + _row("b", 60_000) + _row("c", 5)})
    data = _memory(_submit(site, verb="sweep"))["data"]
    assert (data["longestPromptTokens"], data["promptsMeasured"]) == (
        60_000, "sweepChoicePrompts")


def test_a_sweep_that_reads_no_choice_file_is_sized_as_before(site):
    _sweep(site, {"metric": "markerDensity"}, {})
    data = _memory(_submit(site, verb="sweep"))["data"]
    assert data["promptLengthMeasured"] is False
    assert "promptsMeasured" not in data
    assert data["contextTokens"] == 2048 + 8192
    assert data["promptLengthNotMeasured"] == \
        "the sweep step does not read the study's task prompts"


def test_a_choice_file_that_cannot_be_read_is_said_so_and_never_raises(site):
    """A missing choice file refuses at packaging, as any pinned input does.
    The measurement itself never raises: handed no text for a declared file
    (a bundle without that member, bytes that are not text), or rows it
    cannot read, it says so and the check keeps the allowance."""
    _logprob_shift(site)
    manifest = Manifest.load("long-study", str(site["root"]))
    unread = f"the sweep's choice prompts ({CHOICES}) could not be read here"
    for texts in (None, {}, {CHOICES: None}):
        assert sub._measure_prompts(manifest, None, "sweep",
                                    choice_texts=texts) == {
            "measured": False, "reason": unread}
    for text in ("", "not json\n", '["a row that is not an object"]\n',
                 '{"id": "no-prompt", "options": ["A", "B"]}\n'):
        assert sub._measure_prompts(manifest, None, "sweep",
                                    choice_texts={CHOICES: text}) == {
            "measured": False,
            "reason": "the sweep's choice prompt files have no readable rows"}
    # A row the loader would refuse beside one it reads: the readable one is
    # counted (the "text" spelling of the prompt included).
    mixed = 'not json\n' + json.dumps({"text": " ".join(["w"] * 40),
                                       "options": ["A", "B"]}) + "\n"
    measured = sub._measure_prompts(manifest, None, "sweep",
                                    choice_texts={CHOICES: mixed})
    assert (measured["measured"], measured["longestPromptTokens"],
            measured["promptCount"]) == (True, 40, 1)


def test_a_bundle_without_the_choice_file_is_sized_by_the_allowance(
        site, tmp_path):
    _logprob_shift(site)
    manifest = Manifest.load("long-study", str(site["root"]))
    for path in (str(tmp_path / "no-such-bundle.tar.gz"), str(site["path"])):
        assert sub._choice_texts_for_bundle(path, manifest, "sweep") == {
            CHOICES: None}
    assert sub._choice_texts_for_bundle("unused", manifest, "run") is None
    assert sub._choice_texts_for_study(manifest, str(site["root"]), "run") is None


def test_a_run_of_the_same_study_is_still_sized_by_its_task_prompts(site):
    _logprob_shift(site)
    data = _memory(_submit(site))["data"]
    assert data["longestPromptTokens"] == LONG
    assert "promptsMeasured" not in data


def test_a_bundled_sweep_is_sized_from_the_bundle_it_carries(site, tmp_path,
                                                             monkeypatch):
    _logprob_shift(site)
    meta = bundles.package_experiment("long-study", root=str(site["root"]))
    empty = tmp_path / "server-root"
    empty.mkdir()
    monkeypatch.setenv("STEERLAB_ROOT", str(empty))
    submission = sub.submit_run_bundle(
        meta["bundlePath"], verb="sweep", jobs=_jobs(tmp_path, "b.sqlite"),
        executor="slurm", dry_run=True,
        resources={"gres": "gpu:A100:1", "walltime": "10:00:00",
                   "gpuVram": {"A100": 80}})
    data = _memory(submission)["data"]
    assert (data["longestPromptTokens"], data["promptsMeasured"]) == (
        PACKET, "sweepChoicePrompts")
    assert _plan_in(submission.command)["basis"]["longestPromptTokens"] == PACKET
