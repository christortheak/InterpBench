"""A branch that moved is not the model a sweep measured.

A draft may name its model revision as a branch. The loader records the name
it was given, so a sweep on ``main``, a branch that then moved, and a later
extraction on ``main`` left two vectors of one recipe, one name, and two
models. Promotion took the newest and cited the sweep of the other, with no
word said (review of 2026-12-22, B1). A vector now also records the commit its
model was read from (``resolvedRevision``), the comparison with the sweep asks
that (``recipe_since_sweep``), and the agent carries the vector the sweep
scored.

The real loader and extraction over two small local snapshots, offline
(``moving_branch_workspace``); scripted replies.
"""
from __future__ import annotations

import json
import os
import re
import shlex

import pytest

import moving_branch_workspace as moving
import recipe_sweep_workspace as w
from moving_branch_workspace import A, B, SHORT
from steerlab_server import cli, client_cli
from steerlab_server.experiment import command_vocabulary as vocabulary
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import paths
from steerlab_server.experiment import promote as promote_mod
from steerlab_server.experiment import recipe_since_sweep
from steerlab_server.experiment.manifest_errors import ExperimentStoreError
from steerlab_server.steering import model_loader

from test_a_held_sweep_recommendation_is_not_used_automatically import (
    _pin_task_prompts, _validated)

EITHER = ("the study and sweep run '{run}' both name model revision 'main', and a branch "
          "name, a tag, or a shortened commit cannot show which commit either vector was "
          "built on")
NOW_B, THEN_A = f"main at {B[:12]}…", f"main at {A[:12]}…"


@pytest.fixture
def study(tmp_path, monkeypatch):
    def make(revision="main"):
        branch = moving.Branch(tmp_path / "workspace", tmp_path / "hub", monkeypatch,
                               revision=revision)
        _pin_task_prompts(branch.root, "s")
        return branch
    return make


def _card(branch, run):
    with open(os.path.join(branch.root, "runs", run, "fear.json"), encoding="utf-8") as handle:
        return json.load(handle)


def _edit_card(branch, run, **changes):
    card = {**_card(branch, run), **changes}
    with open(os.path.join(branch.root, "runs", run, "fear.json"), "w",
              encoding="utf-8") as handle:
        json.dump({k: v for k, v in card.items() if v is not None}, handle)


def _promote(branch, **kwargs):
    return promote_mod.promote("s", "fear", root=branch.root, log=w.quiet, **kwargs)


def _refused(branch, **kwargs):
    with pytest.raises(promote_mod.PromoteError) as refused:
        _promote(branch, **kwargs)
    assert not _agents(branch)
    assert refused.value.gate == "promotionEvidence"
    return refused.value


def _agents(branch):
    return [n for n in os.listdir(os.path.join(branch.root, "runs")) if "variant" in n]


def _direction(branch, run):
    return w.swept_direction(branch.root, run)


def _injected(branch, out):
    return w.injected(branch.root, out["path"])


def _carries_the_scored_vector(branch, out, run):
    promotion = out["variant"]["promotion"]
    assert out["variant"]["injections"][0]["vectorArtifactID"] == f"runs/{run}/fear"
    assert _injected(branch, out) == _direction(branch, run)
    assert promotion["promotedBy"] == "criterion" and promotion["metrics"]
    assert promotion["sweepRun"] == run and "recipeChangedSinceSweep" not in promotion


def _freeze_gates(branch):
    """The gates that refuse the draft, and what they say."""
    _validated(branch.root, "s")
    with pytest.raises(ExperimentStoreError) as refused:
        es.freeze("s", root=branch.root)
    return refused.value.gates, str(refused.value)


def _freezes(branch):
    _validated(branch.root, "s")
    frozen = es.freeze("s", root=branch.root)
    assert frozen["status"] == "frozen" and "freezeForced" not in frozen


# --- what a load records --------------------------------------------------------------


def test_a_load_says_which_snapshot_it_read(study):
    branch = study()
    for asked, name, commit in (("main", "main", A), (SHORT, SHORT, A), (A, A, A),
                                (B, B, B), (None, A, A)):
        with branch.provider(moving.MODEL, asked) as model:
            assert branch.loaded[-1] == commit
            assert model.revision == name  # its meaning is unchanged
            assert model.resolved_revision == commit
            assert model.resolved_tokenizer_revision == commit


def test_the_vector_records_the_commit_and_its_identity_does_not_move(study):
    branch = study()
    first = branch.sweep()
    branch.point(B)
    second = branch.extract()
    assert branch.loaded == [A, B]
    assert _direction(branch, first) != _direction(branch, second)
    cards = _card(branch, first), _card(branch, second)
    assert [c["revision"] for c in cards] == ["main", "main"]
    assert [c["resolvedRevision"] for c in cards] == [A, B]
    assert not any("resolvedTokenizerRevision" in c for c in cards)
    assert cards[0]["recipeIdentityHash"] == cards[1]["recipeIdentityHash"]


SPLIT = (f"the sweep read the model at commit {B[:12]}… and the tokenizer at commit "
         f"{A[:12]}…, which is not one snapshot")


@pytest.fixture
def split(study, monkeypatch):
    """A study and its sweep, whose branch moved between the two reads of the
    sweep's load, and then what every later load of ``main`` reads."""
    def make(revision=None):
        branch = study(revision)
        run = branch.split_sweep(monkeypatch)
        assert branch.loaded == [B]
        card = _card(branch, run)
        assert (card["resolvedRevision"], card["resolvedTokenizerRevision"]) == (B, A)
        return branch, run
    return make


def _by_hand(branch, repair, monkeypatch, capsys, run):
    """The printed promotion by hand, as printed: none of the old scores."""
    [printed] = re.findall(r"steerlab-server (experiment promote s fear --cell .*)$", repair)
    monkeypatch.setenv("STEERLAB_ROOT", branch.root)
    assert cli.main([*shlex.split(printed), "--root", branch.root]) == 0
    capsys.readouterr()
    [made] = _agents(branch)
    with open(os.path.join(branch.root, "runs", made, "s-fear-agent.json"),
              encoding="utf-8") as handle:
        promotion = json.load(handle)["promotion"]
    assert promotion["promotedBy"] == "manualOverride"
    assert "metrics" not in promotion and "control" not in promotion
    assert promotion["recipeChangedSinceSweep"] == (
        f"the scores of sweep run '{run}' for 'fear' were not earned on one revision of the "
        f"model: {SPLIT}")


@pytest.mark.parametrize("extracted", [False, True])
def test_a_load_split_between_two_commits_is_not_the_commit_it_was_pinned_to(
        split, extracted, monkeypatch, capsys):
    """The study was unpinned, and the engine pinned the model's commit: study
    and sweep then name one whole commit (review of 4ea86c11, R4)."""
    branch, run = split()
    assert es.load_raw("s", branch.root)["modelRevision"] == B
    if extracted:
        new = branch.extract()
        assert "resolvedTokenizerRevision" not in _card(branch, new)
        named = _refused(branch, pins=_pins(run, f"runs/{new}/fear"))
        assert SPLIT in str(named) and "without naming a copy" not in named.repair_action
    refusal = _refused(branch)
    assert str(refusal) == (
        f"promote: the scores of sweep run '{run}' for 'fear' were not earned on one revision "
        f"of the model: {SPLIT}. A run reads both from the commit its study pins, so an agent "
        "promoted by the criterion would carry scores that were not earned on the model it "
        "runs on")
    again = ("sweep again, so the model and the tokenizer are read from the one commit the "
             "study pins: steerlab-server experiment sweep s; or (b) ")
    assert refusal.repair_action.startswith("choose one: (a) " + again)
    gates, said = _freeze_gates(branch)
    assert gates == ("selectionEvidence",)
    assert ("condition 'fear-recommended' is a sweep's recommendation for 'fear' (L2 α0.4), "
            f"and the scores of sweep run '{run}'") in said and SPLIT in said
    [(code, note)] = recipe_since_sweep.verify_advisories(
        "s", es.load_raw("s", branch.root), branch.root)
    assert SPLIT in note and again in note
    _by_hand(branch, refusal.repair_action, monkeypatch, capsys, run)

    fresh = branch.sweep()  # the way printed first
    out = _promote(branch, agent_name="again")
    assert "notes" not in out
    _carries_the_scored_vector(branch, out, fresh)
    assert es.freeze("s", root=branch.root)["status"] == "frozen"


def test_a_split_sweep_of_a_branch_is_pinned_before_it_is_swept_again(
        split, monkeypatch, capsys):
    branch, run = split("main")
    refusal = _refused(branch)
    assert SPLIT in str(refusal)
    [printed] = re.findall(r"\(a\) pin the study to one commit \(.*?(?<![\w-])steerlab "
                           r"(experiment pin-revision s [0-9a-f]{40}) .*?\), then sweep again",
                           refusal.repair_action)
    assert printed.endswith(B)
    monkeypatch.setenv("STEERLAB_ROOT", branch.root)
    assert client_cli.main([*printed.split(), "--root", branch.root]) == 0
    capsys.readouterr()
    assert SPLIT in str(_refused(branch))  # the pin alone settles nothing
    fresh = branch.sweep()
    _carries_the_scored_vector(branch, _promote(branch), fresh)


def test_a_pinned_sweep_that_records_no_split_says_nothing(study):
    """The control: whole commit throughout, recorded, named for both, or from
    before either was recorded."""
    branch = study(A)
    run = branch.sweep()
    assert "resolvedTokenizerRevision" not in _card(branch, run)
    for number, changes in enumerate(({}, {"resolvedTokenizerRevision": A},
                                      {"resolvedRevision": None,
                                       "resolvedTokenizerRevision": None})):
        _edit_card(branch, run, **changes)
        d = es.load_raw("s", branch.root)
        assert recipe_since_sweep.verify_advisories("s", d, branch.root) == []
        out = _promote(branch, agent_name=f"agent{number}")
        assert "notes" not in out
        _carries_the_scored_vector(branch, out, run)
    _freezes(branch)


@pytest.mark.parametrize("asked", [None, "main"])
def test_an_unpinned_study_is_pinned_to_the_commit_that_was_loaded(study, monkeypatch, asked):
    """The branch moves once the weights are read, before the pin is written.
    A revision the study names is left as it is."""
    branch = study(asked)
    real = model_loader.HookedModel

    def moved(model):
        branch.point(B)
        return real(model)

    monkeypatch.setattr(model_loader, "HookedModel", moved)
    run = branch.extract()
    assert branch.loaded == [A]
    assert es.load_raw("s", branch.root)["modelRevision"] == (asked or A)
    assert _card(branch, run)["revision"] == (asked or A)
    assert _card(branch, run)["resolvedRevision"] == A


# --- the branch moved, and the study still names it -----------------------------------


@pytest.fixture
def moved(study):
    branch = study()
    run = branch.sweep()
    branch.point(B)
    return branch, run, branch.extract()


def test_a_moved_branch_is_another_recipe(moved):
    branch, run, _ = moved
    refusal = _refused(branch)
    line = (f"the recipe of 'fear' changed after sweep run '{run}', whose scores were "
            f"earned by a different vector: revision (now: {NOW_B}, in the sweep: {THEN_A})")
    assert line in str(refusal)
    assert _freeze_gates(branch)[0] == ("revision", "selectionEvidence")
    said, _ = recipe_since_sweep.freeze_selection(
        "s", es.load_raw("s", branch.root), branch.root)
    assert line in said


def _pinning(command_text):
    """The arguments of the ``steerlab`` pin-revision command in a repair."""
    printed = re.findall(r"(?<![\w-])steerlab experiment (pin-revision s [0-9a-f]+)",
                         command_text)
    assert printed == [f"pin-revision s {A}"]
    return ["experiment", *shlex.split(printed[0])]


@pytest.mark.parametrize("asked_of", ["promotion", "a promotion naming a copy", "freeze"])
@pytest.mark.parametrize("speaker", vocabulary.SURFACES)
def test_the_printed_pin_keeps_the_sweeps_scores(moved, monkeypatch, capsys, speaker,
                                                 asked_of):
    branch, run, new = moved
    with vocabulary.speaking_as(speaker):
        if asked_of == "freeze":
            _, repair = recipe_since_sweep.freeze_selection(
                "s", es.load_raw("s", branch.root), branch.root)
        else:
            repair = _refused(branch, **({} if asked_of == "promotion" else
                              {"pins": _pins(run, f"runs/{new}/fear")})).repair_action
    assert "choose one: (a) pin the study to the commit the sweep ran on, which keeps the " \
        "sweep's scores: " in repair
    mac = f"steerlab-cli experiment pin-revision s {A}"
    client = f"steerlab experiment pin-revision s {A}"
    assert (mac in repair, client in repair) == {
        vocabulary.ENGINE: (True, True), vocabulary.MAC: (True, False),
        vocabulary.CLIENT: (False, True)}[speaker]
    if speaker == vocabulary.MAC:  # run by the Mac's own test
        return
    monkeypatch.setenv("STEERLAB_ROOT", branch.root)
    assert client_cli.main([*_pinning(repair), "--root", branch.root]) == 0
    capsys.readouterr()
    assert es.load_raw("s", branch.root)["modelRevision"] == A
    if asked_of != "freeze":
        [printed] = re.findall(r"then promote without naming [a-z ]+: "
                               r"steerlab-server (experiment promote s fear);", repair)
        assert cli.main([*printed.split(), "--root", branch.root]) == 0
        capsys.readouterr()
    out = _promote(branch)  # after a printed promotion, the agent it made
    assert "notes" not in out
    assert len(_agents(branch)) == 1
    _carries_the_scored_vector(branch, out, run)
    _freezes(branch)


def test_no_pin_is_offered_where_it_would_not_settle_it(moved):
    branch, run, _ = moved

    def repair():
        return recipe_since_sweep.freeze_selection(
            "s", es.load_raw("s", branch.root), branch.root)[1]

    assert "pin-revision" in repair()
    # No one commit describes the sweep's load: a pin comes before another
    # sweep, and is not said to keep the scores.
    _edit_card(branch, run, resolvedTokenizerRevision=B)
    assert "keeps the sweep's scores" not in repair()
    assert "then sweep again" in repair()
    _edit_card(branch, run, resolvedTokenizerRevision=None)
    assert "pin-revision" in repair()
    # Something else changed too.
    es.attach("s", ["fear"], method="lat", root=branch.root)
    assert "pin-revision" not in repair()


def test_by_hand_the_moved_branchs_vector_carries_no_old_score(moved):
    branch, run, new = moved
    out = _promote(branch, cell=(2, 0.4), override_reason="a first look")
    promotion = out["variant"]["promotion"]
    assert "metrics" not in promotion and "control" not in promotion
    assert f"revision (now: {NOW_B}, in the sweep: {THEN_A})" \
        in promotion["recipeChangedSinceSweep"]
    assert _injected(branch, out) == _direction(branch, new) != _direction(branch, run)


def test_pinning_the_commit_the_sweep_ran_on_settles_it(moved):
    """The scored direction, though a newer copy of the moved branch exists."""
    branch, run, _ = moved
    branch.pin(A)
    out = _promote(branch)
    assert "notes" not in out
    _carries_the_scored_vector(branch, out, run)
    _freezes(branch)


@pytest.mark.parametrize("extracted", [False, True])
def test_a_branch_that_did_not_move_is_the_same(study, extracted):
    branch = study()
    run = branch.sweep()
    if extracted:
        branch.extract()
        assert branch.loaded == [A, A]
    out = _promote(branch)
    assert "notes" not in out
    _carries_the_scored_vector(branch, out, run)


@pytest.mark.parametrize("method", ["lat", "designatedReference", "emotionGrandMean"])
def test_every_extraction_method_is_settled_alike(study, method):
    branch = study()
    folder = paths.concept_directory("fear", branch.root)
    for concept, pole in (("fear", "positive"), ("joy", "negative")):
        [source] = [n for n in os.listdir(folder) if n.startswith(pole)]
        with open(os.path.join(folder, source), encoding="utf-8") as handle:
            rows = handle.read()
        stories = os.path.join(branch.root, "prompts", "emotions", concept)
        os.makedirs(stories, exist_ok=True)
        with open(os.path.join(stories, "stories.jsonl"), "w", encoding="utf-8") as handle:
            handle.write(rows)
    extra = {"lat": {}, "designatedReference": {"reference": "joy"},
             "emotionGrandMean": {"corpus_concepts": ["joy"]}}[method]
    es.attach("s", ["fear"], method=method, root=branch.root,
              reading_position="last token", **extra)
    run = branch.sweep()
    same = branch.extract()
    assert _card(branch, same)["extractionMethod"] == method
    _carries_the_scored_vector(branch, _promote(branch), run)
    branch.point(B)
    branch.extract()
    with pytest.raises(promote_mod.PromoteError, match="main at " + B[:12]):
        _promote(branch, agent_name="again")


# --- another spelling after the sweep -------------------------------------------------


@pytest.mark.parametrize("extracted", [False, True])
@pytest.mark.parametrize("pin", [A, SHORT], ids=["commit", "short commit"])
def test_the_commit_the_branch_was_is_the_same(study, pin, extracted):
    branch = study()
    run = branch.sweep()
    branch.point(B)
    branch.pin(pin)
    if extracted:
        branch.extract()
        assert branch.loaded == [A, A]
    out = _promote(branch)
    assert "notes" not in out
    _carries_the_scored_vector(branch, out, run)
    if pin == A:
        _freezes(branch)


def test_another_commit_is_another_recipe(study):
    branch = study()
    run = branch.sweep()
    branch.pin(B)
    new = branch.extract()
    assert f"revision (now: {B[:12]}…, in the sweep: {A[:12]}…)" in str(_refused(branch))
    gates, said = _freeze_gates(branch)
    assert gates == ("selectionEvidence",) and A[:12] in said and B[:12] in said
    out = _promote(branch, cell=(2, 0.4), override_reason="a first look")
    assert "metrics" not in out["variant"]["promotion"]
    assert _injected(branch, out) == _direction(branch, new) != _direction(branch, run)


@pytest.mark.parametrize("revision", [SHORT, A], ids=["short pin", "full pin"])
def test_a_pin_throughout_is_the_same(study, revision):
    branch = study(revision)
    run = branch.sweep()
    branch.point(B)
    branch.extract()
    assert branch.loaded == [A, A]
    assert _card(branch, run)["revision"] == revision
    out = _promote(branch)
    assert "notes" not in out
    _carries_the_scored_vector(branch, out, run)


@pytest.mark.parametrize("today", [A, B])
def test_a_cleared_pin_is_settled_by_the_next_load(study, today):
    """Clearing the pin says nothing about the weights; the next load pins the
    commit it read, and that is compared."""
    branch = study()
    run = branch.sweep()
    branch.point(today)
    branch.pin(None)
    branch.extract()
    assert es.load_raw("s", branch.root)["modelRevision"] == today
    if today == A:
        out = _promote(branch)
        assert "notes" not in out
        _carries_the_scored_vector(branch, out, run)
    else:
        assert A[:12] in str(_refused(branch))


# --- a vector from before the commit was recorded -------------------------------------


@pytest.mark.parametrize("extracted", [False, True])
def test_an_unrecorded_commit_cannot_be_told(study, extracted):
    """A note, and still the vector the scores belong to, whatever was
    extracted since."""
    branch = study()
    run = branch.sweep()
    _edit_card(branch, run, resolvedRevision=None)
    if extracted:
        branch.point(B)
        branch.extract()
    out = _promote(branch)
    [note] = out["notes"]
    assert note == ("whether the recipe of 'fear' is still the one the sweep measured is not "
                    "known: " + EITHER.format(run=run))
    _carries_the_scored_vector(branch, out, run)


def test_an_unrecorded_commit_then_another_pin_keeps_the_scored_vector(study):
    """The certificate's identity is the carried vector's own: nothing shows
    that it is the study's."""
    branch = study()
    run = branch.sweep()
    _edit_card(branch, run, resolvedRevision=None)
    branch.pin(B)
    branch.extract()
    out = _promote(branch)
    assert "no vector of 'fear' in the run shows whether they are the same commit" \
        in out["notes"][0]
    _carries_the_scored_vector(branch, out, run)
    assert out["variant"]["promotion"]["recipeIdentityHash"] \
        == _card(branch, run)["recipeIdentityHash"]


@pytest.mark.parametrize("revision", ["main", A])
def test_a_run_that_kept_no_vector_is_said(study, revision):
    branch = study(revision)
    run = branch.sweep()
    new = branch.extract()
    for suffix in ("json", "safetensors"):
        os.remove(os.path.join(branch.root, "runs", run, f"fear.{suffix}"))
    out = _promote(branch)
    *unknown, note = out["notes"]
    assert note == (f"sweep run '{run}' holds no vector of 'fear' that can be read, so "
                    "the vector it scored could not be checked against the one this agent carries, "
                    f"'runs/{new}/fear'")
    if revision == A:
        assert not unknown
    else:
        [first] = unknown
        assert first.endswith(EITHER.format(run=run)
                              + "; the run holds no vector of 'fear' to check")
    assert _injected(branch, out) == _direction(branch, new)


# --- a copy the promotion names -------------------------------------------------------


def _pins(run, artifact=None):
    return promote_mod.PromotionPins(sweep_run=run, vector_artifact_id=artifact)


def test_a_named_copy_with_the_scored_numbers_is_accepted(study):
    branch = study(A)
    run = branch.sweep()
    named = f"runs/{branch.extract()}/fear"
    out = _promote(branch, pins=_pins(run, named))
    assert out["variant"]["injections"][0]["vectorArtifactID"] == named
    assert _injected(branch, out) == _direction(branch, run)
    assert "notes" not in out and out["variant"]["promotion"]["metrics"]


def test_a_named_copy_with_other_numbers_is_another_vector(study, capsys, monkeypatch):
    """By content: this copy's sidecar says what the sweep's does. Both
    printed ways forward run as printed."""
    from steerlab_server.steering import vector_store
    branch = study(A)
    run = branch.sweep()
    folder = os.path.join(branch.root, "runs", branch.extract())
    vectors, card = vector_store.load(folder, "fear")
    vectors.per_layer = [[-x for x in row] for row in vectors.per_layer]
    vector_store.save(vectors, card, folder, "fear")
    named = f"runs/{os.path.basename(folder)}/fear"
    refusal = _refused(branch, pins=_pins(run, named))
    assert "a different vector: vector tensors (now: " in str(refusal)
    plain = f"steerlab-server experiment promote s fear --sweep-run {run}"
    by_hand = ("steerlab-server experiment promote s fear --cell 2:0.4 --reason "
               '"<why this strength, given the recipe changed>" '
               f"--sweep-run {run} --expect-artifact {named}")
    assert refusal.repair_action == (
        "choose one: (a) promote without naming a copy, and the agent takes the vector the "
        f"sweep scored: {plain}; or (b) promote the named copy by hand, with your reason, "
        f"and the agent carries none of the old scores: {by_hand}")

    monkeypatch.setenv("STEERLAB_ROOT", branch.root)
    for command, scored in ((plain, True), (by_hand, False)):
        before = set(_agents(branch))
        assert cli.main(shlex.split(command)[1:] + ["--root", branch.root]) == 0
        capsys.readouterr()
        [new] = set(_agents(branch)) - before
        path = os.path.join(branch.root, "runs", new, "s-fear-agent.json")
        with open(path, encoding="utf-8") as handle:
            promotion = json.load(handle)["promotion"]
        sign = 1 if scored else -1
        assert w.injected(branch.root, path) == [sign * x for x in _direction(branch, run)]
        assert ("metrics" in promotion) == scored


def test_a_named_copy_of_a_moved_branch_is_refused_with_both_commits(moved):
    branch, run, new = moved
    refusal = _refused(branch, pins=_pins(run, f"runs/{new}/fear"))
    assert NOW_B in str(refusal) and THEN_A in str(refusal)
    assert "sweep again" in refusal.repair_action


# --- another copy than the sweep's own, which is not usable here ----------------------

UNUSABLE = {"another substrate": {"substrate": "swift-mlx"},
            "an unproved identity": {"recipeIdentityHash": None, "readingPosition": None},
            "a stamp that contradicts its fields": {"recipeIdentityHash": "0" * 64}}


def _turned(branch, run):
    """The vector of ``run``, with its numbers negated and its sidecar kept."""
    from steerlab_server.steering import vector_store
    folder = os.path.join(branch.root, "runs", run)
    vectors, card = vector_store.load(folder, "fear")
    vectors.per_layer = [[-x for x in row] for row in vectors.per_layer]
    vector_store.save(vectors, card, folder, "fear")


@pytest.mark.parametrize("why", UNUSABLE)
def test_a_copy_that_is_not_the_sweeps_is_held_to_its_numbers(study, why):
    branch = study(A)
    run = branch.sweep()
    new = branch.extract()
    _edit_card(branch, run, **UNUSABLE[why])
    out = _promote(branch)
    assert "notes" not in out and out["variant"]["promotion"]["metrics"]
    assert out["variant"]["injections"][0]["vectorArtifactID"] == f"runs/{new}/fear"
    assert _injected(branch, out) == _direction(branch, run)

    _turned(branch, new)
    with pytest.raises(promote_mod.PromoteError) as refused:
        _promote(branch, agent_name="again")
    assert refused.value.gate == "promotionEvidence"
    assert "a different vector: vector tensors (now: " in str(refused.value)
    assert "pin-revision" not in refused.value.repair_action
    out = _promote(branch, agent_name="mine", cell=(2, 0.4), override_reason="a first look")
    promotion = out["variant"]["promotion"]
    assert "metrics" not in promotion and "control" not in promotion
    assert "vector tensors (now: " in promotion["recipeChangedSinceSweep"]
    assert _injected(branch, out) == _direction(branch, new)


def _damage(branch, run):
    with open(os.path.join(branch.root, "runs", run, "fear.safetensors"), "wb") as handle:
        handle.write(b"not tensors")


def test_a_scored_vector_that_cannot_be_read_is_said_as_that(study):
    branch = study(A)
    run = branch.sweep()
    _damage(branch, run)
    [note] = _promote(branch)["notes"]
    assert note == (f"sweep run '{run}' holds no vector of 'fear' that can be read, so the "
                    "vector it scored could not be checked against the one this agent "
                    f"carries, 'runs/{run}/fear'")


def test_a_carried_copy_that_cannot_be_read_is_said_as_that(study):
    branch = study(A)
    run = branch.sweep()
    new = branch.extract()
    _edit_card(branch, run, substrate="swift-mlx")
    _damage(branch, new)
    [note] = _promote(branch)["notes"]
    assert note == (f"the vector this agent carries, 'runs/{new}/fear', cannot be read, so it "
                    f"could not be checked against the one sweep run '{run}' scored")


# --- the same, where the sweep's vector does not record its commit either --------------
# (review of 4ea86c11, R3)


def _unknown_commit(study, why, today):
    """A sweep from before commits were recorded, whose own vector is not
    usable here, and a newer copy built on ``today``."""
    branch = study()
    run = branch.sweep()
    branch.point(today)
    new = branch.extract()
    _edit_card(branch, run, resolvedRevision=None, **UNUSABLE[why])
    return branch, run, new


@pytest.mark.parametrize("why", UNUSABLE)
def test_a_known_difference_outranks_an_unknown_commit(study, why, capsys, monkeypatch):
    branch, run, new = _unknown_commit(study, why, B)
    assert _direction(branch, new) != _direction(branch, run)
    refusal = _refused(branch)
    assert (f"the recipe of 'fear' changed after sweep run '{run}', whose scores were earned "
            "by a different vector: vector tensors (now: ") in str(refusal)
    by_hand = ("steerlab-server experiment promote s fear --cell 2:0.4 --reason "
               '"<why this strength, given the recipe changed>"')
    assert refusal.repair_action == (
        "choose one: (a) sweep again, so the scores are the new vector's: "
        "steerlab-server experiment sweep s; or (b) promote the cell by hand, with your "
        f"reason, and the agent carries none of the old scores: {by_hand}")

    # The transfer by hand, as printed.
    monkeypatch.setenv("STEERLAB_ROOT", branch.root)
    assert cli.main(shlex.split(by_hand)[1:] + ["--root", branch.root]) == 0
    capsys.readouterr()
    [made] = _agents(branch)
    path = os.path.join(branch.root, "runs", made, "s-fear-agent.json")
    with open(path, encoding="utf-8") as handle:
        promotion = json.load(handle)["promotion"]
    assert promotion["promotedBy"] == "manualOverride"
    assert "metrics" not in promotion and "control" not in promotion
    assert "vector tensors (now: " in promotion["recipeChangedSinceSweep"]
    assert w.injected(branch.root, path) == _direction(branch, new)

    # Another sweep, the other way printed, earns the criterion's agent.
    again = branch.sweep()
    _carries_the_scored_vector(branch, _promote(branch, agent_name="again"), again)


@pytest.mark.parametrize("why", UNUSABLE)
def test_equal_numbers_keep_the_note_that_the_commit_is_unknown(study, why):
    branch, run, new = _unknown_commit(study, why, A)
    out = _promote(branch)
    [note] = out["notes"]
    assert note.endswith("is not known: " + EITHER.format(run=run))
    promotion = out["variant"]["promotion"]
    assert promotion["promotedBy"] == "criterion" and promotion["metrics"]
    assert "recipeChangedSinceSweep" not in promotion
    assert out["variant"]["injections"][0]["vectorArtifactID"] == f"runs/{new}/fear"
    assert _injected(branch, out) == _direction(branch, run)


@pytest.mark.parametrize("unread", ["scored", "carried"])
def test_an_unknown_commit_and_numbers_that_cannot_be_compared(study, unread):
    branch, run, new = _unknown_commit(study, "another substrate", B)
    _damage(branch, run if unread == "scored" else new)
    first, second = _promote(branch)["notes"]
    assert first.endswith("is not known: " + EITHER.format(run=run))
    assert second == {
        "scored": f"sweep run '{run}' holds no vector of 'fear' that can be read, so the "
                  "vector it scored could not be checked against the one this agent carries, "
                  f"'runs/{new}/fear'",
        "carried": f"the vector this agent carries, 'runs/{new}/fear', cannot be read, so it "
                   f"could not be checked against the one sweep run '{run}' scored"}[unread]


def test_a_named_copy_is_not_sent_to_another_that_would_be_refused(study):
    """With the sweep's own vector unusable, promoting without a name would
    take the same copy: that is not offered."""
    branch, run, new = _unknown_commit(study, "another substrate", B)
    refusal = _refused(branch, pins=_pins(run, f"runs/{new}/fear"))
    assert "vector tensors (now: " in str(refusal)
    assert refusal.repair_action.startswith("choose one: (a) sweep again")
    assert "without naming a copy" not in refusal.repair_action


# --- what verify and freeze say where they cannot tell --------------------------------

BRING = "To check, bring the sweep's results into runs/ and verify again"


def _advice(branch):
    d = es.load_raw("s", branch.root)
    [note] = recipe_since_sweep.freeze_advisories(d, branch.root)
    assert [n for _, n in recipe_since_sweep.verify_advisories("s", d, branch.root)] == [note]
    return note.split(". Freeze does not refuse it for this. ")[1]


def test_the_advice_for_a_vector_that_records_no_commit_works(study):
    branch = study()
    run = branch.sweep()
    _edit_card(branch, run, resolvedRevision=None)
    assert _advice(branch) == (
        "The sweep's vector was written before loaded commits were recorded. To settle it, "
        "sweep again: steerlab-server experiment sweep s")
    branch.sweep()
    assert recipe_since_sweep.verify_advisories(
        "s", es.load_raw("s", branch.root), branch.root) == []


def test_the_advice_for_a_newer_copy_that_records_no_commit(study):
    """The sweep's own vector does record it, so nothing is said of its age."""
    branch = study()
    branch.sweep()
    _edit_card(branch, branch.extract(), resolvedRevision=None)
    assert _advice(branch) == "To settle it, sweep again: steerlab-server experiment sweep s"


@pytest.mark.parametrize("missing", ["the vector", "the run"])
def test_the_advice_for_results_that_are_not_here(study, missing):
    branch = study()
    run = os.path.join(branch.root, "runs", branch.sweep())
    source = run if missing == "the run" else os.path.join(run, "fear.json")
    aside = os.path.join(branch.root, "aside")
    os.rename(source, aside)
    assert _advice(branch) == BRING
    os.rename(aside, source)
    assert recipe_since_sweep.verify_advisories(
        "s", es.load_raw("s", branch.root), branch.root) == []
