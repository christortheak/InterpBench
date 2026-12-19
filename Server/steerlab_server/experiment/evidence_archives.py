"""Which of a run's evidence archives is its evidence.

A run directory can hold more than one evidence archive. The packager
writes ``<run>.evidence-bundle.tar.gz``. A repair that finds that archive
stale never replaces it: it publishes a corrected one beside it, as
``<run>.repaired-<n>.evidence-bundle.tar.gz``, and the run's record names
the corrected one (``api.jobs``, external review 2026-12-18, R3). A stage
that failed leaves ``<run>.partial.evidence-bundle.tar.gz``.

THE RULE, stated here and nowhere else in the engine:

    A run's evidence is its complete archive of the highest generation.
    The packager's own archive is generation 0, and ``repaired-<n>`` is
    generation n. Every complete archive of the same run and a lower
    generation is superseded: it stays on disk untouched, and is offered
    as the run's evidence nowhere. A partial archive is a failure's
    record: it is what the run has only where there is no complete
    archive, and it is neither superseded nor does it supersede.

    Whatever its generation, an archive is an archive of ``<run>``: the
    run's id never carries ``.repaired-<n>``.

A new archive always takes a generation above every one present
(:func:`next_archive_name`), so the highest is the newest and is the one
the record names.

Everything that picks an archive by its name follows this: the housekeeping
list of archives (``api.housekeeping``), a run's own file listing
(``catalog.list_runs``), and the app's two readers, which hold the same
rule in ``EvidenceArchiveName.swift``. All of them are held to one set of
cases, ``Tests/ExperimentKitTests/Fixtures/evidence-archives/``. A reader
that has the run's record needs none of it: the record names the archive.

Standard library only: the run listing imports this, and stays light.
"""
from __future__ import annotations

import re
from typing import Iterable

SUFFIX = ".evidence-bundle.tar.gz"
_PARTIAL = ".partial"
#: ``repaired-1`` and up, written without a leading zero: exactly what
#: :func:`next_archive_name` writes, so no other name is read as one.
_REPAIRED = re.compile(r"^(?P<run>.+)\.repaired-(?P<generation>[1-9][0-9]*)$")


def evidence_archive_name(name: str) -> dict | None:
    """What an evidence archive's file name says: ``{"runId", "partial",
    "generation"}``. None for a name that is not an evidence archive's."""
    if not name.endswith(SUFFIX) or len(name) == len(SUFFIX):
        return None
    stem = name[:-len(SUFFIX)]
    if stem.endswith(_PARTIAL) and len(stem) > len(_PARTIAL):
        return {"runId": stem[:-len(_PARTIAL)], "partial": True,
                "generation": 0}
    repaired = _REPAIRED.match(stem)
    if repaired is not None:
        return {"runId": repaired.group("run"), "partial": False,
                "generation": int(repaired.group("generation"))}
    return {"runId": stem, "partial": False, "generation": 0}


def is_archive_file(name: str) -> bool:
    """Whether a file in a run directory is an evidence archive, or belongs
    to the publication of one: no such file is a file of the run, and none
    is a member of the run's archive."""
    return name.endswith(SUFFIX)


def _complete(names: Iterable[str]) -> list[tuple[int, str]]:
    found = []
    for name in names:
        said = evidence_archive_name(name)
        if said is not None and not said["partial"]:
            found.append((said["generation"], name))
    return sorted(found)


def run_evidence_archive(names: Iterable[str]) -> str | None:
    """Of the file names in ONE run directory, the archive that is the
    run's evidence, or None when it has none. See the rule above."""
    names = list(names)
    complete = _complete(names)
    if complete:
        # The highest generation; of two with the same one (which the
        # publisher never makes), the first by name.
        highest = complete[-1][0]
        return min(name for generation, name in complete
                   if generation == highest)
    partial = sorted(name for name in names
                     if (evidence_archive_name(name) or {}).get("partial"))
    return partial[0] if partial else None


def superseded_evidence_archives(names: Iterable[str]) -> list[str]:
    """The complete archives in one directory that a later one OF THE SAME
    RUN supersedes, sorted by name. Archives of different runs that happen
    to share a directory say nothing about one another."""
    highest: dict[str, int] = {}
    complete = []
    for name in names:
        said = evidence_archive_name(name)
        if said is None or said["partial"]:
            continue
        complete.append((name, said))
        highest[said["runId"]] = max(highest.get(said["runId"], 0),
                                     said["generation"])
    return sorted(name for name, said in complete
                  if said["generation"] < highest[said["runId"]])


def next_archive_name(run_id: str, names: Iterable[str]) -> str:
    """The name for a new complete archive of ``run_id`` in a directory
    that holds ``names``: the packager's own where there is no complete
    archive, else one generation above the highest there."""
    complete = _complete(names)
    if not complete:
        return f"{run_id}{SUFFIX}"
    return f"{run_id}.repaired-{complete[-1][0] + 1}{SUFFIX}"
