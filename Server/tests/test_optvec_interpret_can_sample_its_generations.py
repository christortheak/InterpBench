"""``optvec-interpret`` can sample several generations per prompt (issue #24).

The generations stage decoded greedily and nothing else: one generation per
prompt and dose, and a closed config that refused a temperature. One greedy
decode cannot tell an answer that moved from a near-tie that tipped. With
``temperature`` above 0 and ``samplesPerPrompt`` N, each prompt gets N records
per dose, the unsteered dose included, each seeded the way a measured study
seeds a sampled record (``sampling.derive_seed``) and carrying its seed and
sample index, so the same plan gives the same records again.

Greedy stays the default. A config without the two fields writes the records
it always wrote, key for key.
"""
import json
import os

import pytest
import torch

from steerlab_server.experiment import optvec_interpret, sampling
from steerlab_server.experiment.optvec_eval import load_artifact, require_optvec

from tests.test_optvec_eval import write_optvec_artifact
from tests.test_optvec_interpret import PROBES, _config, tiny_model

ConfigError = optvec_interpret.OptVecInterpretConfigError

GREEDY_KEYS = {
    "alphaAbsolute", "alphaMultiple", "artifactReference",
    "artifactTensorSHA256", "condition", "distinct2", "doSample",
    "finishReason", "interventionState", "layer", "maxTokens", "modelID",
    "modelRevision", "output", "prompt", "promptID", "promptIndex",
    "promptMode", "systemPromptHash", "temperature", "topK", "topP",
    "wordCount",
}


def _target(tmp_path, monkeypatch):
    monkeypatch.setenv("STEERLAB_ROOT", str(tmp_path))
    reference = write_optvec_artifact(tmp_path / "v", "toy")
    return reference, require_optvec(load_artifact(reference))


def _sampled(tmp_path, monkeypatch, process_seed=None, **overrides):
    reference, target = _target(tmp_path, monkeypatch)
    settings = dict(temperature=1.0, samples_per_prompt=3,
                    alpha_multiples=(0.5, 2.0), max_tokens=6)
    settings.update(overrides)
    config = _config(reference, tmp_path, **settings)
    model = tiny_model()            # building it seeds the process itself
    if process_seed is not None:
        # Whatever else drew random numbers before this run began.
        torch.manual_seed(process_seed)
        torch.rand(17)
    records, summary = optvec_interpret.probe_generations(
        model, target, PROBES, config)
    return config, target, records, summary


# ------------------------------------------------------------------ the config


def test_the_config_reads_a_temperature_and_a_sample_count(tmp_path):
    config = optvec_interpret.OptVecInterpretConfig.from_dict({
        "vectorArtifact": "vectors/toy", "temperature": 0.7,
        "samplesPerPrompt": 5})
    assert config.temperature == 0.7 and config.samples_per_prompt == 5
    assert config.to_dict()["temperature"] == 0.7
    assert config.to_dict()["samplesPerPrompt"] == 5


def test_greedy_is_the_default(tmp_path):
    config = optvec_interpret.OptVecInterpretConfig.from_dict(
        {"vectorArtifact": "vectors/toy"})
    assert config.temperature == 0.0 and config.samples_per_prompt == 1


@pytest.mark.parametrize("payload, says", [
    ({"temperature": -0.1}, "temperature"),
    ({"temperature": float("nan")}, "temperature"),
    ({"temperature": float("inf")}, "temperature"),
    ({"temperature": True}, "temperature"),
    ({"temperature": "warm"}, "temperature"),
    ({"temperature": 0.7, "samplesPerPrompt": 0}, "samplesPerPrompt"),
    ({"temperature": 0.7, "samplesPerPrompt": 2.5}, "samplesPerPrompt"),
    ({"temperature": 0.7, "samplesPerPrompt": True}, "samplesPerPrompt"),
    ({"temperature": 0.7, "samplesPerPrompt": "3"}, "samplesPerPrompt"),
])
def test_a_setting_that_is_not_one_is_refused(payload, says):
    with pytest.raises(ConfigError) as refusal:
        optvec_interpret.OptVecInterpretConfig.from_dict(
            {"vectorArtifact": "vectors/toy", **payload})
    assert says in str(refusal.value)


@pytest.mark.parametrize("payload", [
    {"samplesPerPrompt": 4},
    {"temperature": 0, "samplesPerPrompt": 2},
])
def test_several_samples_at_temperature_0_are_refused(payload):
    """Greedy decoding draws nothing: N samples would be N copies of one
    response, counted as N observations (the rule of issue #9)."""
    with pytest.raises(ConfigError) as refusal:
        optvec_interpret.OptVecInterpretConfig.from_dict(
            {"vectorArtifact": "vectors/toy", **payload})
    text = str(refusal.value)
    assert "temperature 0" in text and "samplesPerPrompt" in text
    assert "same response" in text


def test_other_unknown_keys_are_still_refused():
    for key in ("topP", "topK", "seedPolicy", "samples"):
        with pytest.raises(ConfigError):
            optvec_interpret.OptVecInterpretConfig.from_dict(
                {"vectorArtifact": "vectors/toy", key: 1})


# ------------------------------------------------------------------ the records


def test_n_records_per_prompt_and_dose_each_with_its_seed_and_index(
        tmp_path, monkeypatch):
    config, target, records, summary = _sampled(tmp_path, monkeypatch)
    doses = (0.0, 0.5, 2.0)
    assert len(records) == len(PROBES) * len(doses) * 3 == summary["recordCount"]
    for multiple in doses:
        for index in range(len(PROBES)):
            cell = [r for r in records if r["alphaMultiple"] == multiple
                    and r["promptIndex"] == index]
            assert [r["sampleIndex"] for r in cell] == [0, 1, 2]
            assert len({r["seed"] for r in cell}) == 3
    for record in records:
        assert record["seedPolicy"] == sampling.DERIVED_SHA256
        assert record["temperature"] == 1.0 and record["doSample"] is True
        assert set(record) == GREEDY_KEYS | {"sampleIndex", "seed", "seedPolicy"}
    # The unsteered dose is sampled like every other.
    assert {r["interventionState"] for r in records
            if r["alphaMultiple"] == 0.0} == {"baseline"}


def test_a_seed_is_derived_as_a_study_derives_it(tmp_path, monkeypatch):
    """From the run's identity, the dose, the prompt, and the sample index:
    anyone holding the stage summary can work a record's seed out again."""
    config, target, records, summary = _sampled(tmp_path, monkeypatch)
    identity = summary["seedIdentity"]
    assert identity == optvec_interpret.seed_identity(
        summary["seedIdentityInputs"])
    for record in records:
        assert record["seed"] == sampling.derive_seed(
            identity, record["condition"], record["promptID"],
            record["sampleIndex"])
    inputs = summary["seedIdentityInputs"]
    assert inputs["artifactTensorSHA256"] == target.artifact.tensor_sha256
    assert inputs["modelID"] == "test/tiny"
    assert inputs["modelRevision"] == "rev-tiny"
    assert inputs["seed"] == config.seed
    assert inputs["temperature"] == 1.0
    assert summary["seedPolicy"] == sampling.DERIVED_SHA256
    assert summary["samplesPerPrompt"] == 3 and summary["temperature"] == 1.0


def test_the_same_plan_gives_the_same_records_again(tmp_path, monkeypatch):
    _c, _t, first, _s = _sampled(tmp_path, monkeypatch, process_seed=1234)
    _c, _t, second, _s = _sampled(tmp_path, monkeypatch, process_seed=987654)
    assert first == second
    # …and they are draws: a prompt's samples are not all one response.
    varied = [
        len({r["output"] for r in first if r["condition"] == condition
             and r["promptIndex"] == index}) > 1
        for condition in {r["condition"] for r in first}
        for index in range(len(PROBES))]
    assert any(varied)


def test_sampling_leaves_the_process_random_state_as_it_found_it(
        tmp_path, monkeypatch):
    reference, target = _target(tmp_path, monkeypatch)
    config = _config(reference, tmp_path, temperature=1.0, samples_per_prompt=3)
    model = tiny_model()            # building it seeds the process itself
    torch.manual_seed(31)
    before = torch.random.get_rng_state().clone()
    records, _summary = optvec_interpret.probe_generations(
        model, target, PROBES, config)
    assert len(records) == len(PROBES) * 2 * 3
    assert torch.equal(torch.random.get_rng_state(), before)


def test_the_configs_seed_draws_another_set(tmp_path, monkeypatch):
    _c, _t, one, s1 = _sampled(tmp_path, monkeypatch, seed=5)
    _c, _t, two, s2 = _sampled(tmp_path, monkeypatch, seed=6)
    assert s1["seedIdentity"] != s2["seedIdentity"]
    assert [r["seed"] for r in one] != [r["seed"] for r in two]


def test_more_samples_or_doses_keep_the_records_already_drawn(
        tmp_path, monkeypatch):
    """The identity does not count draws or doses, so asking for more leaves
    the ones already made as they were."""
    _c, _t, few, _s = _sampled(tmp_path, monkeypatch, samples_per_prompt=2,
                               alpha_multiples=(0.5,))
    _c, _t, more, _s = _sampled(tmp_path, monkeypatch, samples_per_prompt=4,
                                alpha_multiples=(0.5, 2.0))
    key = lambda r: (r["condition"], r["promptIndex"], r["sampleIndex"])  # noqa: E731
    again = {key(r): r for r in more}
    assert all(again[key(r)] == r for r in few)


def test_another_token_cap_keeps_each_records_seed(tmp_path, monkeypatch):
    _c, _t, short, _s = _sampled(tmp_path, monkeypatch, max_tokens=3)
    _c, _t, longer, _s = _sampled(tmp_path, monkeypatch, max_tokens=8)
    assert [r["seed"] for r in short] == [r["seed"] for r in longer]
    assert {r["maxTokens"] for r in short} == {3}
    assert {r["maxTokens"] for r in longer} == {8}


def test_a_record_is_the_draw_its_seed_names(tmp_path, monkeypatch):
    """Replayed from the record alone: its seed, through the study's own
    seeded scope, gives its output again."""
    from steerlab_server.experiment.generate import generate
    from steerlab_server.experiment.optvec_eval import cell_injection
    from steerlab_server.experiment.prompt_render import RAW_COMPLETION
    config, target, records, _s = _sampled(tmp_path, monkeypatch)
    model = tiny_model()
    # The test tokenizer numbers a word when it first meets it, so it meets
    # the prompts in the order the run did.
    for prompt in PROBES:
        model.tokenizer(prompt)
    # Last record first, from another process state: only the record's own
    # seed can give its output again.
    torch.manual_seed(2468)
    torch.rand(5)
    for record in reversed(records):
        injections = (None if record["alphaMultiple"] == 0.0
                      else [cell_injection(target, record["alphaMultiple"])])
        with sampling.seeded_generation(record["temperature"], record["seed"]):
            again = generate(model, record["prompt"], model_id="test/tiny",
                             max_tokens=record["maxTokens"],
                             temperature=record["temperature"],
                             injections=injections,
                             prompt_mode=RAW_COMPLETION)
        assert again == record["output"]


@pytest.mark.parametrize("multiples", [[1.0, 1.0], [1.0, 1.0000001],
                                       [0.5, 2, 2.0]])
def test_two_doses_under_one_name_are_refused_when_sampling(multiples):
    """Their seeds would be the same, so one set of draws would be written
    twice and read as two."""
    with pytest.raises(ConfigError) as refusal:
        optvec_interpret.OptVecInterpretConfig.from_dict(
            {"vectorArtifact": "vectors/toy", "temperature": 0.7,
             "alphaMultiples": multiples})
    assert "same samples" in str(refusal.value)
    # Greedy doses were never checked, and are not now.
    optvec_interpret.OptVecInterpretConfig.from_dict(
        {"vectorArtifact": "vectors/toy", "alphaMultiples": multiples})


@pytest.mark.parametrize("digits", [400, 5000])
def test_a_whole_number_too_large_for_a_float_is_refused_as_a_setting(digits):
    """…and one too long to print, which the message must not try to."""
    with pytest.raises(ConfigError):
        optvec_interpret.OptVecInterpretConfig.from_dict(
            {"vectorArtifact": "vectors/toy", "temperature": 10 ** digits})


def test_the_refusal_shows_a_number_as_a_number():
    with pytest.raises(ConfigError) as refusal:
        optvec_interpret.OptVecInterpretConfig.from_dict(
            {"vectorArtifact": "vectors/toy", "temperature": -0.1})
    assert str(refusal.value).endswith("got -0.1")
    with pytest.raises(ConfigError) as refusal:
        optvec_interpret.OptVecInterpretConfig.from_dict(
            {"vectorArtifact": "vectors/toy", "temperature": "-0.1"})
    assert str(refusal.value).endswith("got '-0.1'")


def test_a_whole_number_temperature_and_a_negative_zero_are_read():
    read = optvec_interpret.OptVecInterpretConfig.from_dict
    one = read({"vectorArtifact": "vectors/toy", "temperature": 1})
    assert one.temperature == 1.0 and isinstance(one.temperature, float)
    zero = read({"vectorArtifact": "vectors/toy", "temperature": -0.0})
    assert str(zero.temperature) == "0.0"


def test_a_temperature_with_no_probe_prompts_samples_nothing_and_says_so(
        tmp_path, monkeypatch):
    monkeypatch.setenv("STEERLAB_ROOT", str(tmp_path))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    reference = write_optvec_artifact(tmp_path / "v", "toy")
    config = _config(reference, tmp_path, probe_prompts=None,
                     temperature=0.9, samples_per_prompt=4)
    result = optvec_interpret.interpret(config, model=tiny_model(),
                                        root=str(tmp_path))
    run = result["runDirectory"]
    assert "were not used" in result["stages"]["generations"]["skipped"]
    stamp = json.load(open(os.path.join(run, "config.json")))
    assert stamp["temperature"] == 0.0
    assert stamp["samplesPerItem"] is None and stamp["seedPolicy"] is None


def test_the_same_request_writes_the_same_file_again(tmp_path, monkeypatch):
    monkeypatch.setenv("STEERLAB_ROOT", str(tmp_path))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    reference = write_optvec_artifact(tmp_path / "v", "toy")
    config = _config(reference, tmp_path, temperature=0.9, samples_per_prompt=3)
    files = []
    for process_seed in (3, 4):
        model = tiny_model()
        torch.manual_seed(process_seed)
        run = optvec_interpret.interpret(config, model=model,
                                         root=str(tmp_path))["runDirectory"]
        files.append(open(os.path.join(run, optvec_interpret.GENERATIONS),
                          "rb").read())
    assert files[0] == files[1] and files[0]


def test_one_sample_above_temperature_0_is_a_seeded_draw(tmp_path, monkeypatch):
    _c, _t, records, summary = _sampled(tmp_path, monkeypatch,
                                        samples_per_prompt=1)
    assert len(records) == len(PROBES) * 3
    assert {r["sampleIndex"] for r in records} == {0}
    assert all(isinstance(r["seed"], int) for r in records)


def test_sampled_records_say_the_top_p_and_top_k_in_effect(tmp_path, monkeypatch):
    """What a study records: the checkpoint's own values, never left implicit."""
    reference, target = _target(tmp_path, monkeypatch)
    model = tiny_model()
    model.model.generation_config.top_p = 0.9
    model.model.generation_config.top_k = 40
    config = _config(reference, tmp_path, temperature=0.8, samples_per_prompt=2)
    records, _summary = optvec_interpret.probe_generations(
        model, target, PROBES, config)
    assert {(r["topP"], r["topK"]) for r in records} == {(0.9, 40)}


def test_generation_is_asked_for_at_the_configs_temperature(tmp_path, monkeypatch):
    reference, target = _target(tmp_path, monkeypatch)
    seen = []
    real = optvec_interpret.generate

    def spy(model, prompt, **kwargs):
        seen.append(kwargs["temperature"])
        return real(model, prompt, **kwargs)

    monkeypatch.setattr(optvec_interpret, "generate", spy)
    config = _config(reference, tmp_path, temperature=0.6, samples_per_prompt=2)
    optvec_interpret.probe_generations(tiny_model(), target, PROBES, config)
    assert seen == [0.6] * (len(PROBES) * 2 * 2)


def test_the_summary_does_not_count_changed_transcripts_when_sampling(
        tmp_path, monkeypatch):
    """Two draws differ whether or not the vector did anything, so the greedy
    count of prompts whose transcript changed would say nothing."""
    _c, _t, records, summary = _sampled(tmp_path, monkeypatch)
    for dose in summary["doses"]:
        assert dose["changedFromBaselineCount"] is None
        assert dose["promptCount"] == len(PROBES)
        assert dose["recordCount"] == len(PROBES) * 3
    assert "sampl" in summary["changedFromBaselineNote"]
    assert "sampled" in summary["instrument"]


# --------------------------------------------------------------- greedy, as before


def test_a_config_without_the_new_fields_writes_the_records_it_always_wrote(
        tmp_path, monkeypatch):
    reference, target = _target(tmp_path, monkeypatch)
    seen = []
    real = optvec_interpret.generate

    def spy(model, prompt, **kwargs):
        seen.append(kwargs["temperature"])
        return real(model, prompt, **kwargs)

    monkeypatch.setattr(optvec_interpret, "generate", spy)
    config = _config(reference, tmp_path, alpha_multiples=(100.0,))
    records, summary = optvec_interpret.probe_generations(
        tiny_model(), target, PROBES, config)
    assert seen == [0.0] * (len(PROBES) * 2)
    assert len(records) == len(PROBES) * 2
    for record in records:
        assert set(record) == GREEDY_KEYS
        assert record["temperature"] == 0.0 and record["doSample"] is False
        assert record["topP"] is None and record["topK"] is None
    assert set(summary) == {"promptCount", "recordCount", "instrument", "doses"}
    assert summary["instrument"].startswith("greedy generation")
    for dose in summary["doses"]:
        assert set(dose) == {"alphaMultiple", "alphaAbsolute", "condition",
                             "promptCount", "meanWordCount", "meanDistinct2",
                             "changedFromBaselineCount"}
    assert summary["doses"][0]["changedFromBaselineCount"] == 0


def test_a_sampled_run_is_written_whole(tmp_path, monkeypatch):
    monkeypatch.setenv("STEERLAB_ROOT", str(tmp_path))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    reference = write_optvec_artifact(tmp_path / "v", "toy")
    config = _config(reference, tmp_path, temperature=0.9, samples_per_prompt=4)
    result = optvec_interpret.interpret(config, model=tiny_model(),
                                        root=str(tmp_path))
    run = result["runDirectory"]
    records = [json.loads(line) for line in
               open(os.path.join(run, optvec_interpret.GENERATIONS))
               if line.strip()]
    assert len(records) == len(PROBES) * 2 * 4
    readout = json.load(open(os.path.join(run, optvec_interpret.INTERPRET_JSON)))
    assert readout["config"]["temperature"] == 0.9
    assert readout["config"]["samplesPerPrompt"] == 4
    assert readout["stages"]["generations"]["samplesPerPrompt"] == 4
    # The self-explanation is still read greedily.
    assert readout["stages"]["selfExplanation"]["temperature"] == 0.0
    stamp = json.load(open(os.path.join(run, "config.json")))
    assert stamp["temperature"] == 0.9
    assert stamp["samplesPerItem"] == 4
    assert stamp["seedPolicy"] == sampling.DERIVED_SHA256


def test_a_greedy_runs_stamp_is_as_it_was(tmp_path, monkeypatch):
    monkeypatch.setenv("STEERLAB_ROOT", str(tmp_path))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    reference = write_optvec_artifact(tmp_path / "v", "toy")
    result = optvec_interpret.interpret(
        _config(reference, tmp_path), model=tiny_model(), root=str(tmp_path))
    stamp = json.load(open(os.path.join(result["runDirectory"], "config.json")))
    assert stamp["temperature"] == 0.0
    assert stamp["samplesPerItem"] is None and stamp["seedPolicy"] is None


# ------------------------------------------------------------------ the interview


def test_the_interview_asks_for_the_two_settings(tmp_path):
    from steerlab_server.experiment import method_authoring
    fields = {f["id"]: f for f in
              method_authoring.interview("optvec-interpret")["fields"]}
    assert fields["temperature"]["kind"] == "number"
    assert fields["samplesPerPrompt"]["kind"] == "integer"
    for name in ("temperature", "samplesPerPrompt"):
        assert fields[name]["required"] is False and fields[name]["help"]
        # No form default: a request that leaves them blank is the request it
        # was before the fields existed, key for key.
        assert "default" not in fields[name]


def _draft(tmp_path, **fields):
    from steerlab_server.experiment import method_authoring
    from test_interview_validation import interview_answers
    answers = interview_answers("optvec-interpret", tmp_path)
    answers["fields"].update(fields)
    review = method_authoring.draft("optvec-interpret", answers, tmp_path)
    return review["request"]["parameters"]["config"]


def test_a_drafted_request_carries_the_settings_to_the_owner(tmp_path):
    from steerlab_server.experiment import managed_methods
    config = _draft(tmp_path, temperature="0.7", samplesPerPrompt="5")
    assert config["temperature"] == 0.7 and config["samplesPerPrompt"] == 5
    parsed = managed_methods.validate("optvec-interpret", config, tmp_path)
    assert parsed.temperature == 0.7 and parsed.samples_per_prompt == 5


def test_a_drafted_request_that_leaves_them_blank_is_the_one_it_was(tmp_path):
    from steerlab_server.experiment import managed_methods
    config = _draft(tmp_path)
    assert "temperature" not in config and "samplesPerPrompt" not in config
    parsed = managed_methods.validate("optvec-interpret", config, tmp_path)
    assert parsed.temperature == 0.0 and parsed.samples_per_prompt == 1


def test_several_samples_at_temperature_0_are_refused_before_anything_runs(
        tmp_path):
    """At validation, which the plan and the submission both pass through."""
    from steerlab_server.experiment import managed_methods
    config = _draft(tmp_path, samplesPerPrompt="4")
    with pytest.raises(Exception) as refusal:
        managed_methods.validate("optvec-interpret", config, tmp_path)
    assert "same response" in str(refusal.value)
