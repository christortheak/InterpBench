"""Which layer an agent's steering injection is centred on.

A steering injection names one layer, and the engine widens it by the agent's
band. A layer the vector does not have is refused, never moved. Until
2026-12-08 both engines moved it to the vector's last layer and ran: the run
completed and reported as steered at a layer nobody declared. ``verify`` and
``freeze`` already refused such an agent on both clients
(:func:`agent_identity` and ``ModelVariantArtifact.injectionProblems``), so
the move was reached only where nothing had checked the agent against the
vector (a saved agent in a Playground turn, a study whose vector has fewer
layers on the engine that runs it), which is where nobody is watching.

One rule and one sentence on both engines. Swift twin:
``ModelVariantArtifact.InjectionRef.steeringLayerProblem``. An ablating
injection has its own rule (:mod:`.ablation_layers`): its ``layer`` is not
where it acts.
"""

from __future__ import annotations

#: What to do about it, said after the problem wherever a run refuses.
REPAIR = (
    "set the injection's layer to one the vector has; in a frozen study, save "
    "the corrected agent as a new agent, duplicate the study, attach the new "
    "agent to the copy, then validate and freeze it")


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
    ``ValueError`` (which the routes map to a 400) when the vector does not
    have it."""
    declared = int(layer)
    found = problem(concept, declared, layer_count)
    if found:
        raise ValueError(f"variant '{variant}': {found}; {REPAIR}")
    return declared
