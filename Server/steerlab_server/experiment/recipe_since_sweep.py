"""Is a concept's recipe still the one a sweep measured?

A sweep scores one direction, built by one recipe. Attaching the concept again
with another method, stimulus set, reading position, or pinned artifact builds
another direction, and the sweep's scores say nothing about it. One comparison
(:func:`compare`) answers for every consumer:

- promotion by the criterion refuses on :data:`DIFFERENT`, whichever way the
  sweep was found (``promote._mint``);
- promotion by hand goes ahead, without the old sweep's scores, and the
  agent's certificate says so (:data:`CERTIFICATE_KEY`);
- freeze's ``selectionEvidence`` gate refuses a draft condition that rests on
  such a sweep, and ``verify`` says that it will.

The sweep-time recipe is read from the sweep run's own ``experiment.json``,
which every sweep of either engine has written. Only the fields of the
concept's recipe (:mod:`recipe_identity`) and, for a concept pinned to an
artifact, the two hashes of the pin are compared: a change to the sampling,
the prompts, or the presentation is no change here. Where the record is
missing or does not say, the answer is :data:`CANNOT_TELL`, which is said and
never refused.

A model revision may be a branch, which is a name for weights that change. Two
equal names settle nothing, so the commits the two vectors were built on do
(``resolvedRevision`` in a vector's sidecar): the one the sweep kept, and the
one the study's recipe builds now, which is the newest copy of it, or the copy
the promotion names.

One load can also read the model from one commit and the tokenizer from
another, when a branch moves between the two. The sweep's vector records both,
and that is read whatever the study's revision is: such a sweep did not run on
the model of any one revision, so no study's recipe is the one it measured.

Swift twin: ``RecipeSinceSweep``; shared cases:
``Tests/Fixtures/cross-engine/recipe-since-sweep.json``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass

from . import command_vocabulary as vocabulary
from . import recipe_identity

SAME = "same"
DIFFERENT = "different"
CANNOT_TELL = "cannotTell"

#: The certificate field (cross-engine): one plain sentence.
CERTIFICATE_KEY = "recipeChangedSinceSweep"

#: How :func:`compare` begins the difference of a sweep whose model and
#: tokenizer were two commits. It is a statement about the sweep, not a field
#: that changed, so the sentences built from it differ.
SPLIT = "the sweep read the model at commit "

#: What a person writes in place of the reason a promotion by hand asks for.
REASON_PLACEHOLDER = "<why this strength, given the recipe changed>"

#: The two hashes that name a pinned artifact.
PIN_HASHES = ("sha256SidecarHash", "sha256TensorHash")


@dataclass(frozen=True)
class Comparison:
    """``differences`` are the changed fields with both values, for
    :data:`DIFFERENT`; ``reason`` says why, for :data:`CANNOT_TELL`."""
    outcome: str
    differences: tuple[str, ...] = ()
    reason: str | None = None


def _cannot_tell(reason: str) -> Comparison:
    return Comparison(CANNOT_TELL, reason=reason)


def _read_object(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as handle:
            found = json.load(handle)
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def pinned_source(ref) -> dict | None:
    """The two hashes of a pinned concept's source, or None for a concept
    whose recipe builds its own direction."""
    if not ref.options.method.is_pinned_artifact:
        return None
    block = ref.vector_artifact or {}
    return {key: block.get(key) for key in PIN_HASHES}


def _reworded(difference: str) -> str:
    """``diff_fields``' wording, with the two sides this module compares."""
    return difference.replace("(manifest: ", "(now: ", 1).replace(
        ", artifact: ", ", in the sweep: ", 1)


def _commit(value, shortest: int = 7) -> bool:
    """Whether ``value`` is spelled as a commit: ``shortest`` to 40 lowercase
    hexadecimal characters. A branch or a tag is not."""
    return isinstance(value, str) and re.fullmatch(
        "[0-9a-f]{%d,40}" % shortest, value) is not None


def _built_on(card) -> tuple[str, str] | None:
    """The commits a vector's sidecar records its model and its tokenizer were
    read from, or None where it does not record the model's. The tokenizer's
    is recorded only where it was another. A revision that is itself a whole
    commit is one."""
    card = card or {}
    model = card.get("resolvedRevision")
    if not _commit(model, 40):
        named = card.get("revision")
        return (named, named) if _commit(named, 40) else None
    tokenizer = card.get("resolvedTokenizerRevision")
    return model, tokenizer if _commit(tokenizer, 40) else model


def _split(card) -> str | None:
    """The difference of a sweep whose kept vector, of sidecar ``card``,
    records its model and its tokenizer at two commits; else None."""
    built = _built_on(card)
    if built is None or built[0] == built[1]:
        return None
    return "{}{} and the tokenizer at commit {}, which is not one snapshot".format(
        SPLIT, *_told_apart(*built))


def _is_a_name(now, then) -> bool:
    """Whether only the vectors can say what the study's revision ``now`` is:
    a branch or a tag, or any name but a whole commit that the sweep used
    too."""
    return now is not None and not _commit(now, 40) and (now == then or not _commit(now))


def _settle_revision(now, then, kept, current) -> tuple[str, str | None]:
    """Whether the model revision ``now`` is the one the sweep ran on, where
    the study at the sweep said ``then``, ``kept`` is the sidecar of the
    vector the sweep kept, and ``current`` that of the vector the study's
    recipe builds now; and, for :data:`DIFFERENT`, the revision the sweep ran
    on.

    Equal whole commits are the same. A name (:func:`_is_a_name`) is settled
    by the commits the two vectors record, and by nothing else. A commit is
    settled by the vector the sweep kept: the same when it was built on
    ``now`` (a commit may be shortened), different when it was built on
    another commit. A vector that records no commit, or no vector, settles
    nothing, unless both spellings are whole commits. The model's commit is
    what is compared: a sweep whose tokenizer was another is
    :func:`_split`'s."""
    if now == then and (now is None or _commit(now, 40)):
        return SAME, None
    built = _built_on(kept)
    if _is_a_name(now, then):
        today = _built_on(current)
        if built is None or today is None:
            return CANNOT_TELL, None
        if built[0] != today[0]:
            return DIFFERENT, built[0]
        return (SAME if built == today else CANNOT_TELL), None
    recorded = built[0] if built else (kept or {}).get("revision")
    if isinstance(recorded, str) and recorded:
        if now is None:  # no longer pinned: the sweep ran on the commit it pinned
            return (SAME if recorded == then and _commit(then) else CANNOT_TELL), None
        if _commit(recorded) and (recorded.startswith(now) or now.startswith(recorded)):
            return SAME, None
        if _commit(recorded, 40):
            return DIFFERENT, recorded
    if _commit(now, 40) and _commit(then, 40):
        return DIFFERENT, then
    return CANNOT_TELL, None


def _told_apart(a: str, b: str) -> tuple[str, str]:
    """Two different revisions, shortened as every hash is, and further only
    as far as they still read differently."""
    shown = recipe_identity._display(a), recipe_identity._display(b)
    if shown[0] != shown[1]:
        return shown
    keep = len(os.path.commonprefix([a, b])) + 4
    return tuple(v if len(v) <= keep else v[:keep] + "…" for v in (a, b))


def _at(name: str, commit: str) -> str:
    """A revision as it was named, and the commit it stood for."""
    return commit if _commit(name, 40) else f"{recipe_identity._display(name)} at {commit}"


def names_a_run(sweep_run) -> bool:
    """Whether ``sweep_run`` is the plain name of a folder in ``runs/``."""
    return isinstance(sweep_run, str) and sweep_run not in ("", ".", "..") \
        and os.path.basename(sweep_run) == sweep_run


def kept_vector(run_dir: str, concept: str):
    """The vector of ``concept`` the sweep in ``run_dir`` kept, loaded with its
    sidecar, or None where the run holds none that can be read."""
    from ..steering import vector_store
    try:
        return vector_store.load(run_dir, concept)
    except Exception:  # noqa: BLE001 — absent and unreadable are one answer here
        return None


def _tensor_differences(kept, other) -> list[str]:
    """How the vector ``other`` (loaded, or None where it cannot be read)
    differs from the one the sweep kept, by content: the directions, and the
    residual norms that turn a strength into a dose. No label is read."""
    def digest(rows) -> str:
        import numpy as np
        return hashlib.sha256(b"".join(
            np.asarray(row, dtype="<f4").tobytes() for row in rows)).hexdigest()

    differences = []
    for label, rows in (
            ("vector tensors", lambda v: v[0].per_layer),
            ("residual norms", lambda v: [v[1].residualNormPerLayer or []])):
        a = digest(rows(other)) if other is not None else None
        b = digest(rows(kept))
        if a != b:
            now = recipe_identity._display(a) if a else "not readable"
            differences.append(
                f"{label} (now: {now}, in the sweep: {recipe_identity._display(b)})")
    return differences


def compare(manifest, concept: str, sweep_run, root, pins=None) -> Comparison:
    """``concept``'s recipe in ``manifest`` (and its pinned source) against
    the study as the sweep run ``sweep_run`` recorded it.

    ``pins`` (``promote.PromotionPins``) may name the copy of the vector to
    promote. Of a concept whose recipe builds its direction, another copy than
    the sweep's own must hold the same numbers."""
    from . import paths
    from .manifest import Manifest
    if not names_a_run(sweep_run):
        return _cannot_tell("the recommendation names no sweep run")
    run_dir = os.path.join(paths.runs_directory(root), sweep_run)
    raw = _read_object(os.path.join(run_dir, "experiment.json"))
    if raw is None:
        return _cannot_tell(f"sweep run '{sweep_run}' has no readable experiment.json "
                            "in this workspace's runs/ folder")
    now = next((c for c in manifest.concepts if c.name == concept), None)
    if now is None:
        return _cannot_tell(f"concept '{concept}' is not attached to the study")
    try:
        then_manifest = Manifest.from_dict(raw)
        then = next((c for c in then_manifest.concepts if c.name == concept), None)
        if then is None:
            return _cannot_tell(f"the experiment.json of sweep run '{sweep_run}' does "
                                f"not describe concept '{concept}'")
        required = recipe_identity.required_identity(manifest, now)
        swept = recipe_identity.required_identity(then_manifest, then)
    except Exception:  # noqa: BLE001 — a record that does not load proves nothing
        return _cannot_tell(f"the recipe of '{concept}' cannot be read from the study "
                            f"and the experiment.json of sweep run '{sweep_run}'")

    # A revision is a name for the weights, not the weights: a study may pin
    # the commit its `main` was after the sweep, or pin one it never named.
    # The vector the sweep kept says which revision it was built on.
    unsettled = None
    now_revision, then_revision = required.get("revision"), swept.get("revision")
    named = getattr(pins, "vector_artifact_id", None)
    by_name = _is_a_name(now_revision, then_revision)
    current = _current_vector(manifest, now, root, pins) if by_name or named else None
    kept = _read_object(os.path.join(run_dir, f"{concept}.json"))
    card = _read_object(current.id + ".json") if current is not None else None
    settled, measured = _settle_revision(now_revision, then_revision, kept, card)
    if settled == CANNOT_TELL:
        if now_revision == then_revision:
            unsettled = (f"the study and sweep run '{sweep_run}' both name model revision "
                         f"'{recipe_identity._display(now_revision)}', and a branch name, a "
                         "tag, or a shortened commit cannot show which commit either "
                         "vector was built on"
                         + ("" if kept is not None else
                            f"; the run holds no vector of '{concept}' to check"))
        elif None in (now_revision, then_revision) and not _commit(
                now_revision or then_revision):
            unsettled = (f"only one of the study and sweep run '{sweep_run}' names a model "
                         f"revision, '{recipe_identity._display(now_revision or then_revision)}'"
                         ", and a branch name or a tag cannot show which commit it was")
        elif None in (now_revision, then_revision):
            unsettled = (f"the model revision is pinned in only one of the study and "
                         f"sweep run '{sweep_run}', and the run holds no vector of "
                         f"'{concept}' that records revision "
                         f"{(now_revision or then_revision)[:12]}…")
        else:
            unsettled = (f"the study names model revision "
                         f"'{recipe_identity._display(now_revision)}' and sweep run "
                         f"'{sweep_run}' names "
                         f"'{recipe_identity._display(then_revision)}', and no vector of "
                         f"'{concept}' in the run shows whether they are the same commit")
    swept = {**swept, "revision": measured if settled == DIFFERENT else now_revision}

    revisions = None
    if settled == DIFFERENT:
        shown = _told_apart(_built_on(card)[0] if by_name else now_revision, measured)
        if by_name:
            shown = _at(now_revision, shown[0]), _at(then_revision, shown[1])
        revisions = "revision (now: {}, in the sweep: {})".format(*shown)
    differences = [
        revisions if revisions is not None and d.startswith("revision (") else _reworded(d)
        for d in recipe_identity.diff_fields(required, swept)]
    split = _split(kept)
    if split is not None:
        differences.insert(0, split)
    source_now, source_then = pinned_source(now), pinned_source(then)
    unhashed = False
    if source_now is not None and source_then is not None:
        for key in PIN_HASHES:
            if not source_now[key] or not source_then[key]:
                unhashed = True
            elif source_now[key] != source_then[key]:
                differences.append(
                    f"vectorArtifact.{key} (now: {recipe_identity._display(source_now[key])}, "
                    f"in the sweep: {recipe_identity._display(source_then[key])})")
    if named and current is not None and source_now is None \
            and os.path.normpath(current.runDirectory) != os.path.normpath(run_dir):
        scored = kept_vector(run_dir, concept)
        if scored is not None:
            differences += _tensor_differences(
                scored, kept_vector(current.runDirectory, current.name))
    if differences:
        return Comparison(DIFFERENT, differences=tuple(differences))
    if unhashed:
        return _cannot_tell(f"the study or sweep run '{sweep_run}' does not record "
                            f"which artifact '{concept}' was pinned to")
    if unsettled is not None:
        return _cannot_tell(unsettled)
    return Comparison(SAME)


def _current_vector(manifest, ref, root, pins):
    """The vector the study's recipe builds now: the copy ``pins`` names, or
    the newest one. None where there is none, whatever the reason, which
    promotion itself reports."""
    from . import promote
    try:
        return promote._matching_vector_artifact(manifest, ref, root, pins=pins)[0]
    except Exception:  # noqa: BLE001
        return None


def held_to_the_scored(since: Comparison, concept: str, sweep_run: str, artifact,
                       root) -> tuple[Comparison, str | None]:
    """A promotion whose recipe is not known to be another than the sweep's
    (``since``: :data:`SAME` or :data:`CANNOT_TELL`) and that would carry
    ``artifact``: the comparison once its numbers are held to those of the
    vector the sweep kept, and a note where one of the two cannot be read."""
    from . import paths
    run_dir = os.path.join(paths.runs_directory(root), sweep_run)
    shown = os.path.relpath(artifact.id, paths.project_root() if root is None else root)
    scored = kept_vector(run_dir, concept)
    if scored is None:
        return since, (
            f"sweep run '{sweep_run}' holds no vector of '{concept}' that can be read, so "
            "the vector it scored could not be checked against the one this agent "
            f"carries, '{shown}'")
    if os.path.normpath(artifact.runDirectory) == os.path.normpath(run_dir):
        return since, None
    carried = kept_vector(artifact.runDirectory, artifact.name)
    if carried is None:
        return since, (
            f"the vector this agent carries, '{shown}', cannot be read, so it could not be "
            f"checked against the one sweep run '{sweep_run}' scored")
    differences = _tensor_differences(scored, carried)
    return (Comparison(DIFFERENT, differences=tuple(differences)) if differences
            else since), None


def settling_commit(manifest, concept: str, sweep_run, comparison: Comparison,
                    root) -> str | None:
    """The commit to pin the study to, where that alone makes its recipe the
    sweep's again and so keeps the sweep's scores: the model revision is all
    that differs, and the vector the sweep kept records one whole commit. None
    otherwise, and for a study that is not a draft, whose pin cannot move."""
    from . import paths
    from .manifest import Manifest
    if comparison.outcome != DIFFERENT or manifest.status != "draft" \
            or len(comparison.differences) != 1 \
            or not comparison.differences[0].startswith("revision ("):
        return None
    built = _built_on(_read_object(os.path.join(
        paths.runs_directory(root), sweep_run, f"{concept}.json")))
    if built is None or built[0] != built[1]:
        return None
    pinned = Manifest.from_dict({**manifest.raw, "modelRevision": built[0]})
    return built[0] if compare(pinned, concept, sweep_run, root).outcome == SAME else None


# --- what is said ----------------------------------------------------------------


def _is_split(comparison: Comparison) -> bool:
    return bool(comparison.differences) and comparison.differences[0].startswith(SPLIT)


def changed_sentence(concept: str, sweep_run: str, comparison: Comparison) -> str:
    """The certificate's sentence, and the core of every refusal."""
    if _is_split(comparison):
        split, *others = comparison.differences
        return (f"the scores of sweep run '{sweep_run}' for '{concept}' were not earned on "
                f"one revision of the model: {split}"
                + (f"; and the recipe of '{concept}' changed after it: " + ", ".join(others)
                   if others else ""))
    return (f"the recipe of '{concept}' changed after sweep run '{sweep_run}', whose "
            "scores were earned by a different vector: "
            + ", ".join(comparison.differences))


def cannot_tell_note(concept: str, comparison: Comparison) -> str:
    """The line a promotion's notes carry when the check could not be made."""
    return (f"whether the recipe of '{concept}' is still the one the sweep measured "
            f"is not known: {comparison.reason}")


def _by_hand(name: str, concept: str, layer, alpha) -> str:
    from . import held_sweep_conditions as held
    return held.promote_by_hand(name, concept, layer, alpha).replace(
        held.REASON_PLACEHOLDER, REASON_PLACEHOLDER)


def promotion_refusal(concept: str, sweep_run: str, comparison: Comparison) -> str:
    if _is_split(comparison):
        return (f"promote: {changed_sentence(concept, sweep_run, comparison)}. A run reads "
                "both from the commit its study pins, so an agent promoted by the criterion "
                "would carry scores that were not earned on the model it runs on")
    return (f"promote: {changed_sentence(concept, sweep_run, comparison)}. An agent "
            "promoted by the criterion would carry that sweep's scores with a vector "
            "the sweep never measured")


def needs_extraction(manifest, concept: str, sweep_run, root) -> bool:
    """Whether a promotion by hand of ``concept`` would find no vector of
    today's recipe: asked of the matcher that promotion itself uses."""
    from . import promote
    ref = next((c for c in manifest.concepts if c.name == concept), None)
    try:
        promote._matching_vector_artifact(manifest, ref, root, sweep_run=sweep_run)
    except Exception:  # noqa: BLE001 — no usable vector, whatever the reason
        return True
    return False


def _extract_first(name: str) -> str:
    return ("extract the new vector, which is not in this workspace yet "
            f"({vocabulary.study_verb('extract', name)}), then ")


def _pin_first(name: str, commit: str) -> str:
    return ("pin the study to the commit the sweep ran on, which keeps the sweep's "
            "scores: " + vocabulary.authoring(f"experiment pin-revision {name} {commit}"))


def consistent_sweep(manifest, concept: str, sweep_run, comparison: Comparison,
                     root) -> str | None:
    """Sweeping again, for a sweep whose model and tokenizer were two commits:
    at the whole commit the study pins, and for a draft that pins none, once
    it is pinned to the one the sweep read the model at. None for a sweep on
    one snapshot, which :func:`held_sweep_conditions.sweep_again` serves."""
    from . import held_sweep_conditions as held
    from . import paths
    if not _is_split(comparison):
        return None
    first, revision = "", manifest.model_revision
    if manifest.status == "draft" and not _commit(revision, 40):
        built = _built_on(_read_object(os.path.join(
            paths.runs_directory(root), sweep_run, f"{concept}.json")))
        first = ("pin the study to one commit ("
                 + vocabulary.authoring(
                     f"experiment pin-revision {manifest.name} {built[0]}") + "), then ")
    return (first + "sweep again, so the model and the tokenizer are read from the one "
            "commit the study pins: " + held.sweep_again(manifest.name))


def _choose(*ways: str) -> str:
    lettered = [f"({letter}) {way}" for letter, way in zip("abc", ways)]
    return "choose one: " + "; ".join(lettered[:-1]) + "; or " + lettered[-1]


def named_copy_repair(name: str, concept: str, layer, alpha, sweep_run: str,
                      artifact: str, unnamed: Comparison,
                      commit: str | None = None, again: str | None = None) -> str:
    """The ways forward where the promotion names a copy the sweep did not
    measure. ``unnamed`` is the same comparison with no copy named: unless
    that differs too, promoting without the name takes the sweep's own.
    ``commit`` and ``again``: :func:`settling_commit` and
    :func:`consistent_sweep` of ``unnamed``."""
    import shlex
    from . import held_sweep_conditions as held
    program = f"{vocabulary.ENGINE_PROGRAM} experiment promote {name} {concept}"
    pinned = f" --sweep-run {sweep_run} --expect-artifact {shlex.quote(artifact)}"
    first = (again or "sweep again, so the scores are the new vector's: "
             + held.sweep_again(name)
             if unnamed.outcome == DIFFERENT else
             "promote without naming a copy, and the agent takes the vector the sweep "
             f"scored: {program} --sweep-run {sweep_run}")
    ways = [first, "promote the named copy by hand, with your reason, and the agent "
            "carries none of the old scores: "
            + _by_hand(name, concept, layer, alpha) + pinned]
    if commit is not None:
        ways.insert(0, _pin_first(name, commit)
                    + f", then promote without naming a copy: {program}")
    return _choose(*ways)


def promotion_repair(name: str, concept: str, layer, alpha,
                     extract_first: bool = False, commit: str | None = None,
                     again: str | None = None) -> str:
    """The ways forward. ``extract_first``: :func:`needs_extraction`;
    ``commit``: :func:`settling_commit`; ``again``: :func:`consistent_sweep`."""
    from . import held_sweep_conditions as held
    ways = [again or "sweep again, so the scores are the new vector's: "
            + held.sweep_again(name),
            (_extract_first(name) if extract_first else "")
            + "promote the cell by hand, with your reason, and the agent "
            "carries none of the old scores: " + _by_hand(name, concept, layer, alpha)]
    if commit is not None:
        # By a promotion that names no run: one that names it is refused,
        # since the run was made before the pin.
        program = vocabulary.MAC_PROGRAM if vocabulary.surface() == vocabulary.MAC \
            else vocabulary.ENGINE_PROGRAM
        ways.insert(0, _pin_first(name, commit) + ", then promote without naming the sweep "
                    f"run: {program} experiment promote {name} {concept}")
    return _choose(*ways)


@dataclass(frozen=True)
class DraftFinding:
    """One condition the draft runs that rests on a sweep of another recipe
    (:data:`DIFFERENT`), or that could not be checked."""
    condition: str
    concept: str
    layer: object
    alpha: object
    sweep_run: str
    comparison: Comparison
    #: :func:`settling_commit`.
    commit: str | None = None
    #: :func:`consistent_sweep`.
    again: str | None = None
    #: :func:`selection_inputs.compare`, where ``commit`` keeps the sweep's
    #: scores: they may have been earned on other files too.
    files: object = None


def draft_findings(d: dict, root) -> list[DraftFinding]:
    """Every condition of the DRAFT ``d`` that the study runs, carries a
    sweep's ``selection`` block, and is not known to rest on today's recipe,
    in manifest order. Empty for a study that is not a draft."""
    if not isinstance(d, dict) or (d.get("status") or "draft") != "draft":
        return []
    from . import held_sweep_conditions as held
    from . import selection_inputs
    from .manifest import Manifest
    executed = held._executed_conditions(d)
    if not executed:
        return []
    manifest = Manifest.from_dict(d)
    attached = {c.name for c in manifest.concepts}
    findings: list[DraftFinding] = []
    for condition in d.get("conditions") or []:
        if not isinstance(condition, dict) or condition.get("name") not in executed:
            continue
        selection = condition.get("selection")
        run = selection.get("sweepRun") if isinstance(selection, dict) else None
        if not isinstance(run, str) or not run:
            continue
        concept, layer, alpha = held._condition_cell(condition, selection)
        if concept not in attached:  # verify's own violation
            continue
        found = compare(manifest, concept, run, root)
        if found.outcome != SAME:
            commit = settling_commit(manifest, concept, run, found, root)
            findings.append(DraftFinding(
                condition=str(condition["name"]), concept=concept, layer=layer,
                alpha=alpha, sweep_run=run, comparison=found,
                commit=commit,
                again=consistent_sweep(manifest, concept, run, found, root),
                files=None if commit is None
                else selection_inputs.compare(d, concept, selection, root)))
    return findings


def draft_sentence(finding: DraftFinding) -> str:
    from . import held_sweep_conditions as held
    return (f"condition '{finding.condition}' is a sweep's recommendation for "
            f"'{finding.concept}' ({held._cell(finding.layer, finding.alpha)}), and "
            + ("" if _is_split(finding.comparison)
               else "it was earned by a different recipe: ")
            + changed_sentence(finding.concept, finding.sweep_run, finding.comparison))


def draft_choices(name: str, finding: DraftFinding) -> str:
    """The ways forward for one condition."""
    from . import held_sweep_conditions as held
    ways = [finding.again or "sweep again, so the recommendation is the new vector's: "
            + held.sweep_again(name),
            "declare the strength as your own condition under the same name, "
            "which replaces the sweep's condition and its selection: "
            + held.declare_own(name, finding.concept, finding.layer, finding.alpha)]
    if finding.commit is not None:
        from . import selection_inputs
        ways.insert(0, _pin_first(name, finding.commit)
                    + selection_inputs.also_changed(name, finding.files))
    return f"for condition '{finding.condition}', " + _choose(*ways)


def _held_and_changed_choices(name: str, d: dict, kept, finding: DraftFinding,
                              root) -> str:
    """The ways forward for a condition the answer rules hold back whose
    recipe also changed: the held one's, which answer both. Promoting by hand
    needs the new vector, so where there is none yet, extracting comes first."""
    from . import held_sweep_conditions as held
    from .manifest import Manifest
    ways = held.choices(name, kept)
    if needs_extraction(Manifest.from_dict(d), finding.concept, finding.sweep_run, root):
        # The command up to its cell: a conflict's choices name several cells.
        by_hand = held.promote_by_hand(
            name, kept.concept, kept.layer, kept.alpha).split("--cell ")[0]
        ways = ways.replace(by_hand, _extract_first(name) + by_hand)
    return ways


def freeze_selection(name: str, d: dict, root) -> tuple[str, str] | None:
    """Freeze's ``selectionEvidence`` evidence, ``(refusal, repair)``: the
    conditions the answer rules hold back, and those whose recipe changed
    since their sweep. A condition that is both gets one list of choices. So
    does one whose sweep was scored on other files than the study's
    (:mod:`selection_inputs`)."""
    from . import held_sweep_conditions as held
    from . import selection_inputs
    d = selection_inputs.as_saved(name, d, root)
    kept_back = [f for f in held.draft_findings(d, root) if f.outcome in held.REFUSED]
    changed = {f.condition: f for f in draft_findings(d, root)
               if f.comparison.outcome == DIFFERENT}
    files = [f for f in selection_inputs.draft_findings(d, root)
             if f.comparison.outcome == selection_inputs.DIFFERENT]
    if not changed and not files:
        return (held.refusal(name, kept_back), held.repair(name, kept_back)) \
            if kept_back else None
    said = [held.held_sentence(f) for f in kept_back] + [
        draft_sentence(f) for f in changed.values()] + [
        selection_inputs.draft_sentence(f) for f in files]
    both = {f.condition for f in kept_back}
    ways = [_held_and_changed_choices(name, d, f, changed[f.condition], root)
            if f.condition in changed else held.choices(name, f) for f in kept_back] + [
        draft_choices(name, f) for f in changed.values() if f.condition not in both] + [
        selection_inputs.draft_choices(name, f) for f in files
        if f.condition not in both and f.condition not in changed]
    freeze_again = vocabulary.authoring(f"experiment freeze {name}")
    return (f"cannot freeze '{name}': " + "; ".join(said),
            "; and ".join(ways) + f". Then {freeze_again}. Freezing with --force "
            "instead records in the frozen study, permanently, that this check was "
            "skipped")


def unchecked_advisory(name: str, finding: DraftFinding, root) -> str:
    """What ``verify`` and freeze say where the check could not be made, and
    what would settle it: the sweep's results where they are not here, and
    another sweep where they are and do not say."""
    from . import held_sweep_conditions as held
    from . import paths
    run_dir = os.path.join(paths.runs_directory(root), finding.sweep_run)
    card = _read_object(os.path.join(run_dir, f"{finding.concept}.json"))
    if card is None or _read_object(os.path.join(run_dir, "experiment.json")) is None:
        settle = "To check, bring the sweep's results into runs/ and verify again"
    else:
        settle = ("The sweep's vector was written before loaded commits were recorded. "
                  if _built_on(card) is None else "") \
            + f"To settle it, sweep again: {held.sweep_again(name)}"
    return (f"condition '{finding.condition}' is a sweep's recommendation, and "
            + cannot_tell_note(finding.concept, finding.comparison)
            + f". Freeze does not refuse it for this. {settle}")


def verify_advisories(name: str, d: dict, root) -> list[tuple[str, str]]:
    """``(code, note)`` for each condition of a draft that rests on a sweep the
    answer rules hold back or could not check
    (:func:`held_sweep_conditions.verify_advisories`), or whose recipe changed
    since or is not known not to have: never a refusal there (freeze is where
    the condition is refused). A condition that is both held and changed is
    one note, with one list of choices; and where the answer rules' check
    already says that the sweep's folder is not here, that is said once. The
    files the sweep was scored on join those notes
    (:func:`selection_inputs.joined`)."""
    from . import held_sweep_conditions as held
    from . import selection_inputs
    recipe = {f.condition: f for f in draft_findings(d, root)}
    refuses = f". Freeze refuses it (gate '{held.GATE}'): "
    out: list[tuple[str, str]] = []
    for kept in held.draft_findings(d, root):
        found = recipe.get(kept.condition)
        outcome = found.comparison.outcome if found is not None else None
        if kept.outcome == held.UNCHECKED:
            out.append((held.UNCHECKED_ADVISORY, held.unchecked_advisory(name, kept)))
            if outcome == CANNOT_TELL:
                del recipe[kept.condition]
        elif outcome == DIFFERENT:
            out.append((held.HELD_ADVISORY, held.held_sentence(kept) + "; "
                        + draft_sentence(found) + refuses
                        + _held_and_changed_choices(name, d, kept, found, root)))
            del recipe[kept.condition]
        else:
            out.append((held.HELD_ADVISORY, held.verify_advisory(name, kept)))
    for found in recipe.values():
        if found.comparison.outcome == DIFFERENT:
            out.append((held.HELD_ADVISORY,
                        draft_sentence(found) + refuses + draft_choices(name, found)))
        else:
            out.append((held.UNCHECKED_ADVISORY, unchecked_advisory(name, found, root)))
    return selection_inputs.joined(name, d, root, out)


def freeze_advisories(d: dict, root) -> list[str]:
    """What freeze says of a condition it could not check: ``verify``'s notes,
    without those the gate refuses."""
    from . import held_sweep_conditions as held
    return [note for code, note in verify_advisories(str(d.get("name") or "?"), d, root)
            if code == held.UNCHECKED_ADVISORY]
