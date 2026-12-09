"""Which layer a steering injection, or a condition's steering slot, is
centred on.

A steering injection names one layer, and the engine widens it by the agent's
band. A layer the vector does not have is refused, never moved. Until
2026-12-08 both engines moved it to the vector's last layer and ran: the run
completed and reported as steered at a layer nobody declared. ``verify`` and
``freeze`` already refused such an agent on both clients
(:func:`agent_identity` and ``ModelVariantArtifact.injectionProblems``), so
the move was reached only where nothing had checked the agent against the
vector (a saved agent in a Playground turn on this engine, a study whose
vector has fewer layers on the engine that runs it), which is where nobody is
watching.

A study CONDITION that sets a direction and layer on a slot of its own, with
no agent, has the same rule (:func:`slot_center`). There the engines did not
even agree: this one moved the layer to the nearest end, and the Swift engine
left it where it was declared, steered whatever part of the band still
overlapped the vector, and ended the process when none did. Swift twin:
``ExperimentManifest.Condition.Slot.steeringLayerProblem``.

Not covered, and still moved to the nearest layer: steering in the Mac app's
Playground, which copies a saved agent's layer into its own slot.

A study run stops at either refusal, on both engines. For an agent that is
the backstop: a study's agents are checked against their vectors' sidecars at
submission and at run start (``study_admission.agent_arm_refusal``, and the
Swift engine's ``loadVerified``), so such an agent is ordinarily refused
before anything is measured. Where that check did not see it, this engine's
run loop used to treat the refusal as it treats an agent it cannot load: an
error record for that agent's condition, and on to the next. It is its own
class (:class:`Refusal`) so the loop can tell the two apart and stop
(``run_workflow``), as the Swift engine does. A condition's slot is met
before the run too (:mod:`.condition_slot_layers`): where it is written, at
``verify`` and ``freeze``, at submission, and at run start, the last against
the run's own vectors before anything is measured. :func:`slot_center` in the
run loop is the backstop behind those.

One rule and one sentence on both engines. Swift twin:
``ModelVariantArtifact.InjectionRef.steeringLayerProblem``. An ablating
injection has its own rule (:mod:`.ablation_layers`): its ``layer`` is not
where it acts.
"""

from __future__ import annotations

import json


def whole_layer(value) -> int | None:
    """``value`` as a layer number, or None when it does not state one.

    A layer is a whole number. The spellings this engine has always read as
    one still are: an integer, a float with no fractional part (``7.0``), and
    a string ``int()`` reads (``"7"``). Anything else is no layer: a
    fraction, a Boolean, null, a list. ``int()`` alone, which every reader
    of a layer used to call, read ``-0.5`` as layer 0, ``1.75`` as layer 1,
    and JSON ``true`` as layer 1, so a document that named no layer of the
    model was stored, verified, and steered at one. Whether a whole layer is
    one the vector HAS is the range rule's question (:func:`problem`,
    :func:`slot_problem`), not this one's.

    The Swift engine cannot decode a study or an agent file whose layer is
    not an integer, so it has no twin of this: there the file does not load."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def written(value) -> str:
    """A value as the document spells it (``true``, ``1.75``, ``"two"``)."""
    try:
        return json.dumps(value)
    except (TypeError, ValueError):
        return repr(value)


def not_whole_problem(concept, value) -> str:
    """What is wrong with an agent's steering injection whose layer is not a
    whole number."""
    return (f"its injection of '{concept}' names layer {written(value)}, "
            "which is not a whole number")


def no_layer_problem(concept) -> str:
    """What is wrong with a steering injection that has no ``layer`` at all.
    Said where an agent's file is checked, where ``confirm`` copies its
    layer, and where the injection is run (:func:`injection_center`)."""
    return f"its injection of '{concept}' names no layer"


def slot_not_whole_problem(concept, value) -> str:
    """The same, for a condition's own slot."""
    return (f"its slot for '{concept}' names layer {written(value)}, which "
            "is not a whole number")


#: What to do about an injection whose layer is not a whole number.
NOT_WHOLE_REPAIR = (
    "set the injection's layer to a whole number, one of the vector's layers; "
    "in a frozen study, save the corrected agent as a new agent, duplicate the "
    "study, attach the new agent to the copy, then validate and freeze it")

#: What to do about it, said after the problem wherever a run refuses.
REPAIR = (
    "set the injection's layer to one the vector has; in a frozen study, save "
    "the corrected agent as a new agent, duplicate the study, attach the new "
    "agent to the copy, then validate and freeze it")


class Refusal(ValueError):
    """An agent's steering injection names a layer its vector does not have,
    one that is not a whole number, or no layer at all.

    A ``ValueError``, so every caller that already answers one reads it as
    before (the routes map it to a 400, a battery to its own refusal). Its
    own class so a study's run loop can tell a declared layer that cannot
    run from an agent it could not load, and stop."""


def problem(concept, layer: int, layer_count: int) -> str | None:
    """Why a steering injection at ``layer`` cannot run on a vector of
    ``layer_count`` layers, or None when it can."""
    if 0 <= layer < layer_count:
        return None
    return (
        f"its injection of '{concept}' is at layer {layer}, which its vector "
        f"does not have (layers 0 to {layer_count - 1})")


def center(variant: str, concept, layer, layer_count: int) -> int:
    """The layer a steering injection of ``variant`` is centred on. Raises
    :class:`Refusal`, a ``ValueError`` (which the routes map to a 400), when
    the vector does not have it.

    ``layer`` is read by :func:`whole_layer`: a stored ``"7"`` or ``7.0`` is
    layer 7, as before. A value that states no whole number is refused the
    same way; it used to be rounded toward zero and steered there (``-0.5``
    at layer 0), or to raise whatever ``int()`` raised."""
    declared = whole_layer(layer)
    if declared is None:
        raise Refusal(f"variant '{variant}': {not_whole_problem(concept, layer)}; "
                      f"{NOT_WHOLE_REPAIR}")
    found = problem(concept, declared, layer_count)
    if found:
        raise Refusal(f"variant '{variant}': {found}; {REPAIR}")
    return declared


def injection_center(variant: str, injection: dict, layer_count: int) -> int:
    """:func:`center` for a stored injection, which may name no layer at all.
    That is refused in the same words; it used to end the run with a
    ``KeyError``. An injection that names a layer is :func:`center`'s, with
    the same arguments as before."""
    if "layer" not in injection:
        # Named as the agent's file check names it: by its concept, or by its
        # vector when it states none.
        named = injection.get("concept") or injection.get("vectorArtifactID")
        raise Refusal(f"variant '{variant}': {no_layer_problem(named)}; "
                      f"{NOT_WHOLE_REPAIR}")
    return center(variant, injection.get("concept"), injection["layer"],
                  layer_count)


#: The same, for a condition's own slot: there is no agent to save anew.
SLOT_REPAIR = (
    "set the slot's layer to one the vector has; in a frozen study, duplicate "
    "the study, correct the condition in the copy, then validate and freeze it")


def slot_problem(concept, layer: int, layer_count: int) -> str | None:
    """Why a condition's steering slot at ``layer`` cannot run on a vector of
    ``layer_count`` layers, or None when it can."""
    if 0 <= layer < layer_count:
        return None
    return (
        f"its slot for '{concept}' is at layer {layer}, which its vector "
        f"does not have (layers 0 to {layer_count - 1})")


def slot_center(condition: str, concept, layer: int, layer_count: int) -> int:
    """The layer a steering slot of ``condition`` is centred on. Raises
    ``RuntimeError``, as the condition path's other refusals do, when the
    vector does not have it."""
    found = slot_problem(concept, layer, layer_count)
    if found:
        raise RuntimeError(f"condition '{condition}': {found}; {SLOT_REPAIR}")
    return layer
