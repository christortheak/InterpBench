"""Multi-GPU sharded study runs: shard planning, shard.json, and the merge.

The enabling fact (test-pinned): every generation record of a study run is
independent — ``derive_seed(experimentHash, condition, promptID, sampleIndex)``
has no cross-record state, and greedy records never touch the RNG at all — so
ANY partition of a run's record set produces byte-identical outputs. Sharding
collects that payoff: the full record set of a run is the executor's existing
deterministic iteration order (condition × prompt × sampleIndex, instrument
readouts included), K shards are K contiguous balanced ranges of that order,
and the merge concatenates shard partials back into one ordinary immutable
run directory whose ``generations.jsonl`` is byte-identical to a single-job
run.

Hard rules enforced here:

- ``parallelJobs`` is execution logistics: it NEVER enters the manifest or
  the content hash. Shard provenance lives in ``shard.json`` (per partial)
  and in the merged ``report.json``'s ``sharded`` block — never as a key of
  ``config.json`` (closed contract) and never in the manifest. What the
  shards STATED about how they ran is another matter: the merged
  ``config.json`` carries it, in its fields and its ``notes``
  (``_prove_one_execution_stamp``).
- The merge REFUSES on incompleteness: every expected (condition, promptID,
  sampleIndex) cell must be present exactly once across shards. Missing or
  duplicated cells refuse loudly and leave the shard partials intact for
  resume — the merge re-runs once the incomplete shard completes.
- Runs stay immutable: the merge writes a NEW run directory assembled from
  the partials; it never mutates a shard partial.
- The merged run appears ATOMICALLY: it is assembled under
  ``runs/.merge-staging/<name>/`` and renamed onto its reserved name only
  once every file (``report.json`` last) is in place, so no reader ever sees
  a run-shaped directory with records and no report. A merged run found in
  that state anyway (an interrupted pre-staging merge) is COMPLETED in place
  by the reconciler — adding only the missing files, never rewriting one
  (``complete_merged_run``).

This module is deliberately light on imports at module scope (stdlib +
``resume``) so tests and the job reconciler can import it without paying the
torch import tax; everything model/manifest-shaped is imported lazily inside
the functions that need it.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass

from ..memory_diagnostic import FILENAME as _MEMORY_DIAGNOSTIC_FILENAME
from . import evidence_archives
from . import resume as resume_mod
from . import run_status
from . import voice_lint
from .lifecycle_gates import MANIFEST_EPOCH, LifecycleRefusalMixin

SHARD_FILENAME = "shard.json"
SHARD_SCHEMA = 1

#: Loud upper bound on the fan-out. A typo'd parallelJobs of 300 should be a
#: refusal at submit time, not 300 sbatch calls.
MAX_PARALLEL_JOBS = 64

#: Files that are PER-SHARD by construction and therefore never copied from a
#: shard partial into the merged run directory (the merge writes or rebuilds
#: its own). Everything else in a shard partial is a deterministic run
#: artifact (vectors, advisories.txt) that must be byte-identical across
#: shards — verified, then copied once. Two exceptions
#: (:func:`_copy_invariant_artifacts`): ``substrate.json`` may differ in
#: where the shards ran, which :func:`_shard_environment` judges, and
#: ``advisories.txt`` is notes, merged line by line.
_PER_SHARD_FILES = frozenset({
    "generations.jsonl", "battery.jsonl", "jlens-readout.jsonl",
    "metrics.csv", "summaries.csv",
    # A panel shard's voice-lint roll-up covers only the transcripts that
    # shard ran, so two shards' copies differ by construction. Rebuilt below
    # over the merged records, exactly like metrics.csv.
    voice_lint.VOICE_LINT_FILENAME,
    "report.json", SHARD_FILENAME, resume_mod.RESUME_STATE_FILENAME,
    "experiment.json", "experiment-hash.txt", "task.txt", "config.json",
    # Peak device memory, measured per generation on each shard's own card:
    # rebuilt over every shard below, never compared.
    "device-memory.json", "device-memory.jsonl",
    # The memory diagnostic (``STEERLAB_MEMORY_DIAGNOSTIC``): one line per
    # record of that shard's own process, its memory and counters measured
    # from that process's start. No two shards' copies are alike, and a line
    # means nothing beside another process's, so it stays in the shard's
    # partial: not compared, and not carried into the merged run. Unlisted,
    # every fan-out made with the diagnostic on was refused as "cross-shard
    # nondeterminism".
    _MEMORY_DIAGNOSTIC_FILENAME,
    # A shard's own failure/progress record, timestamped and shard-local by
    # nature. Nothing writes it on the success path a merge consumes, so
    # this is not a bug being fixed — it is the class of file that must
    # never be cross-shard compared, listed before it can become one
    # (external review round 4, finding 3).
    run_status.STATUS_FILENAME, run_status.FAILURE_NOTE_FILENAME,
})


class ShardError(ValueError):
    """A shard specification that cannot be honored (parse/range errors)."""


class ShardMergeError(RuntimeError):
    """A merge refusal: the message is the actionable, plain-language text."""


class ShardMergeRefusal(LifecycleRefusalMixin, ShardMergeError):
    """A :class:`ShardMergeError` that carries its lifecycle gate and an
    executable repair. Every ``except ShardMergeError`` still catches it."""


class ShardEnvironmentHeld(ShardMergeError):
    """The shards did not all run under one environment, and the merge waits
    for the researcher to accept that (:func:`_held_unless_accepted`). Not a
    fault in the partials: each shard's records are sound and all are kept.

    ``differences`` is ``{what: [{"shards": [...], "value": ...}, ...]}``,
    ``needs_acceptance`` the names among them the merge asks about,
    ``shard_conditions`` which conditions each shard ran,
    ``repair_action`` the command that merges them with the difference
    accepted, and ``review`` the name of what is shown here
    (:func:`review_of`), which an acceptance is given for. Every
    ``except ShardMergeError`` still catches it."""

    def __init__(self, message: str, *, differences: dict,
                 needs_acceptance: list[str], shard_conditions: list[dict],
                 repair: str, review: str) -> None:
        super().__init__(message)
        self.differences = differences
        self.needs_acceptance = needs_acceptance
        self.shard_conditions = shard_conditions
        self.repair_action = repair
        self.review = review


@dataclass(frozen=True)
class ShardSpec:
    """One shard's identity: 0-based ``index`` of ``count`` total shards."""
    index: int
    count: int

    def __post_init__(self):
        if self.count < 1:
            raise ShardError(f"shard count must be >= 1, got {self.count}")
        if self.count > MAX_PARALLEL_JOBS:
            raise ShardError(
                f"shard count {self.count} exceeds the fan-out cap "
                f"({MAX_PARALLEL_JOBS})")
        if not 0 <= self.index < self.count:
            raise ShardError(
                f"shard index must be in [0, {self.count}), got {self.index}")

    @property
    def label(self) -> str:
        return f"{self.index}/{self.count}"


def parse_shard(text: str) -> ShardSpec:
    """Parse the CLI's ``--shard k/K`` (0-based k)."""
    head, sep, tail = (text or "").strip().partition("/")
    if not sep or not head.lstrip("-").isdigit() or not tail.isdigit():
        raise ShardError(
            f"--shard must be k/K with 0-based k (e.g. 0/3), got {text!r}")
    return ShardSpec(index=int(head), count=int(tail))


def shard_bounds(total: int, index: int, count: int) -> tuple[int, int]:
    """Balanced contiguous [start, end) over ``total`` records: the first
    ``total % count`` shards carry one extra record. The union over all
    indices partitions [0, total) exactly."""
    base, remainder = divmod(total, count)
    start = index * base + min(index, remainder)
    return start, start + base + (1 if index < remainder else 0)


def expected_record_keys(*, condition_names: list[str], prompts: list[dict],
                         wants_choice: bool, wants_sampled: bool,
                         sample_count: int,
                         instrument_scope: dict | None = None) -> list[tuple]:
    """The FULL expected record-key list of a run, in the executor's exact
    emission order (``tasks._execute_condition``): per condition, per prompt,
    one instrument readout when the choice instrument applies to the item,
    then one sampled record per sample index. Keys use the resume module's
    canonical record-key vocabulary, so shard membership, resume skipping,
    and merge completeness all speak the same identity.

    ``instrument_scope`` is the manifest's ``outcomeInstrumentScope``, and it
    MUST be threaded through whenever the manifest declares one: the executor
    declines to measure out-of-scope items (``response_format.scope_includes``
    — declining is the whole point of declaring a scope), so an expected-key
    list built without it counts instrument records nothing will ever emit.
    Observed live 2026-08-04 (`test-compare-2-2`): 24 option-bearing items,
    scope covering 12 — every shard stamp expected 12 phantom instrument
    readouts per condition and the merge refused a run whose shards had all
    succeeded, with a message blaming an incomplete shard. Resubmits can
    never converge on such a plan; the fix is that the planner and the
    executor apply the SAME scope rule."""
    from . import response_format
    keys: list[tuple] = []
    for condition in condition_names:
        for prompt_index, prompt in enumerate(prompts):
            in_scope = response_format.scope_includes(
                instrument_scope,
                {"id": prompt.get("id"), "hasOptions": True,
                 "format": prompt.get("responseFormat")})
            if wants_choice and prompt.get("options") and in_scope:
                keys.append(resume_mod.make_key(
                    condition, prompt_index, prompt["id"], None,
                    resume_mod.KIND_INSTRUMENT))
            if wants_sampled:
                for sample_index in range(sample_count):
                    keys.append(resume_mod.make_key(
                        condition, prompt_index, prompt["id"], sample_index,
                        resume_mod.KIND_SAMPLED))
    return keys


@dataclass(frozen=True)
class ShardPlan:
    """One shard's resolved slice of a run: its allowed record keys, and the
    conditions this shard OWNS for condition-level work (the capability
    battery and variant-failure error records) — ownership is the shard
    containing the condition's FIRST expected record, so each condition's
    battery runs exactly once across the fleet."""
    spec: ShardSpec
    total_records: int
    record_range: tuple[int, int]
    keys: tuple
    owned_conditions: tuple

    @property
    def allowed_keys(self) -> set:
        return set(self.keys)

    def owns_condition(self, name: str) -> bool:
        return name in self.owned_conditions

    def condition_participates(self, name: str) -> bool:
        """Whether this shard has ANY work for the condition (records to
        generate, or condition-level ownership)."""
        return name in self.owned_conditions or any(
            key[0] == name for key in self.keys)


def plan_shard(spec: ShardSpec, *, all_keys: list[tuple],
               condition_names: list[str]) -> ShardPlan:
    start, end = shard_bounds(len(all_keys), spec.index, spec.count)
    keys = tuple(all_keys[start:end])
    owned: list[str] = []
    for name in condition_names:
        first = next((i for i, key in enumerate(all_keys) if key[0] == name),
                     None)
        if first is None:
            # A condition with no expected records (e.g. choice-only
            # instruments and no option-bearing items): deterministically
            # owned by the shard whose range contains the position it WOULD
            # occupy, clamped to the last shard.
            position = min(
                _condition_start_position(all_keys, condition_names, name),
                max(0, len(all_keys) - 1))
            owner = _owner_of_index(position, len(all_keys), spec.count)
        else:
            owner = _owner_of_index(first, len(all_keys), spec.count)
        if owner == spec.index:
            owned.append(name)
    return ShardPlan(spec=spec, total_records=len(all_keys),
                     record_range=(start, end), keys=keys,
                     owned_conditions=tuple(owned))


def plan_panel_shard(spec: ShardSpec, *, condition_names: list[str],
                    replicates: int, turn_ids: list[str]) -> ShardPlan:
    """Shard a PANEL study over transcripts while speaking the ordinary
    record-key vocabulary.

    Two constraints have to hold at once. Turns within a transcript are
    ordered — turn k is conditioned on 1..k-1 — so a transcript can never be
    split across workers. But the merge proves completeness over per-RECORD
    keys, so the stamp must list every record, not every transcript. So the
    split is computed on the transcript list and then expanded to that
    slice's record keys.

    ``sampleIndex`` carries the replicate: a panel's replicate IS its sample
    axis (``samplesPerItem`` drives it), so the existing 5-tuple identity
    works unchanged and ``resume.record_key`` needs no panel special case.
    """
    transcripts = [(condition, replicate)
                   for condition in condition_names
                   for replicate in range(max(1, replicates))]
    start, end = shard_bounds(len(transcripts), spec.index, spec.count)
    owned_transcripts = transcripts[start:end]

    def keys_for(condition: str, replicate: int) -> list[tuple]:
        return [resume_mod.make_key(condition, index, turn_id, replicate,
                                    resume_mod.KIND_SAMPLED)
                for index, turn_id in enumerate(turn_ids)]

    all_keys = [key for condition, replicate in transcripts
                for key in keys_for(condition, replicate)]
    owned_keys = [key for condition, replicate in owned_transcripts
                  for key in keys_for(condition, replicate)]

    per_transcript = len(turn_ids)
    record_range = (start * per_transcript, end * per_transcript)
    # Same ownership rule as the record planner: the shard holding a
    # condition's FIRST record owns its condition-level work.
    owned_conditions = []
    for name in condition_names:
        first = next((i for i, (c, _) in enumerate(transcripts) if c == name), None)
        if first is not None and start <= first < end:
            owned_conditions.append(name)
    return ShardPlan(spec=spec, total_records=len(all_keys),
                     record_range=record_range, keys=tuple(owned_keys),
                     owned_conditions=tuple(owned_conditions))


def _condition_start_position(all_keys: list[tuple],
                              condition_names: list[str], name: str) -> int:
    """Where a zero-record condition would sit in the emission order: after
    every record of every earlier condition."""
    earlier = set(condition_names[:condition_names.index(name)])
    return sum(1 for key in all_keys if key[0] in earlier)


def _owner_of_index(index: int, total: int, count: int) -> int:
    if total <= 0:
        return 0
    index = min(max(0, index), total - 1)
    for shard in range(count):
        start, end = shard_bounds(total, shard, count)
        if start <= index < end:
            return shard
    return count - 1


# --- shard.json ----------------------------------------------------------------

def shard_path(run_directory: str) -> str:
    return os.path.join(run_directory, SHARD_FILENAME)


def write_shard_stamp(run_directory: str, plan: ShardPlan,
                      experiment_hash: str) -> None:
    """Deterministic shard provenance for the partial run directory (no
    timestamps — the merge byte-compares nothing here, but determinism keeps
    re-executions honest)."""
    payload = {
        "schemaVersion": SHARD_SCHEMA,
        "shardIndex": plan.spec.index,
        "shardCount": plan.spec.count,
        "recordRange": [plan.record_range[0], plan.record_range[1]],
        "expectedRecords": len(plan.keys),
        "totalRecords": plan.total_records,
        "expectedKeys": [list(key) for key in plan.keys],
        "ownedConditions": list(plan.owned_conditions),
        "experimentHash": experiment_hash,
    }
    with open(shard_path(run_directory), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def read_shard_stamp(run_directory: str) -> dict | None:
    try:
        with open(shard_path(run_directory), encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


# --- the merge -----------------------------------------------------------------

def _parse_records(blob: bytes, *, where: str) -> list[dict]:
    records = []
    for line_number, line in enumerate(blob.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ShardMergeError(
                f"shard merge refused: {where} line {line_number} is not "
                f"valid JSON ({type(exc).__name__}) — the shard partial is "
                "torn; resume or re-run that shard") from exc
    return records


def _key_from_list(raw: list) -> tuple:
    return tuple(raw)


#: Where the merge ASSEMBLES a run before it becomes visible: a hidden
#: sibling of the run directories, ``runs/.merge-staging/<final name>/``. Every
#: reader of ``runs/`` — the app's catalog, ``_latest_run``, the Mac's
#: ``cluster import``, a researcher's ``ls`` — sees a merged run only once
#: every one of its files is in place, because the last step of a merge is one
#: atomic ``rename(2)`` of the finished staging directory onto its reserved
#: name. Before 2026-09-05 the merge wrote straight into the final directory,
#: and a controller ``scancel`` (SIGTERM, no handler) 30 s into a merge left a
#: parent with a complete ``generations.jsonl`` and no ``report.json`` that
#: every reader took for a run.
#:
#: The staging directory carries the FINAL basename (``config.json`` stamps
#: ``runId`` from it), which is why the final name is reserved first.
MERGE_STAGING_DIRNAME = ".merge-staging"

#: A staging directory older than this is the residue of a merge whose process
#: died mid-assembly. Generous on purpose: a live panel merge copies
#: transcripts for minutes at most, and the sweep only ever runs from a later
#: merge or reconcile pass — never against a merge in flight in this process,
#: which the reconciler's merge lock serialises.
STALE_STAGING_AGE_SECONDS = 3600.0

#: How often scratch that is being worked in is touched, so the sweep, which
#: goes by age, leaves it (:func:`kept_from_the_sweep`).
STAGING_KEPT_FRESH_EVERY_SECONDS = STALE_STAGING_AGE_SECONDS / 6


#: The chat-template facts a run's ``notes.modelCapabilities`` states: what
#: its prompts were rendered under. Shards must agree on each one both state.
_CAPABILITY_FACTS = ("templateSha256", "systemRole", "thinkingSwitch",
                     "thinkOpenInPrompt", "effortVariableRead", "effortLevels",
                     "overrides")

#: Which record said so, rather than what was said. ``recordHash`` covers the
#: time a record was probed, and ``record`` is a path: two shards started
#: together on a workspace with no record each probe the same template and
#: write their own, and state the same facts under two hashes. Never
#: compared; named in the merged run only where every shard names the same.
_CAPABILITY_RECORD_KEYS = ("source", "record", "recordHash")

#: A field a shard's ``config.json`` does not state, as distinct from one it
#: states as null.
_UNSTATED = object()

#: What a run's ``config.json`` says of the software that wrote it, and the
#: JSON type each is stated in.
_SOFTWARE_FIELDS = (("appVersion", str), ("platform", str),
                    ("pythonEnvironment", dict))


def _shard_software(stamps: list[dict], configs: list[dict]) -> dict:
    """The merged run's ``notes.shardSoftware``: the engine build, platform,
    and Python libraries each shard's own ``config.json`` names.

    The merge generates nothing, and its own process (on the controller,
    possibly another build on another machine) is what the merged run's
    top-level ``appVersion``, ``platform``, and ``pythonEnvironment`` state.
    Those were exported as the software that made the run.

    Each field is the value every shard states, or null. Where the shards do
    not all state one value, ``mixed`` lists who stated what, a shard that
    states none included (``"value": null``); with no ``mixed`` entry, a null
    means no shard stated the field. Nothing is refused here: this block
    records. Whether shards run under different software are merged at all
    is :func:`_held_unless_accepted`'s question (held until the researcher
    accepts; maintainer's ruling, 2026-12-09)."""
    block: dict = {}
    mixed: dict = {}
    for field, kind in _SOFTWARE_FIELDS:
        groups: dict[str, dict] = {}
        for stamp, config in zip(stamps, configs):
            value = config.get(field)
            value = value if isinstance(value, kind) and value else None
            groups.setdefault(json.dumps(value, sort_keys=True),
                              {"shards": [], "value": value})["shards"].append(
                                  int(stamp["shardIndex"]))
        if len(groups) == 1:
            block[field] = next(iter(groups.values()))["value"]
        else:
            block[field] = None
            mixed[field] = sorted(groups.values(), key=lambda group: group["shards"])
    if mixed:
        block["mixed"] = mixed
    return block


#: The ``substrate.json`` keys that say WHERE a shard ran. Every other key
#: says what it ran (the engine kind, the model and its revision, the
#: precision, the device kind, the sampling settings), and shards that differ
#: there are refused whatever is accepted.
_SUBSTRATE_ENVIRONMENT = ("python", "torch", "transformers", "cuda", "gpu",
                          "visibleGPUs", "platform")
#: The one difference a merge records without asking. ``platform.platform()``
#: carries the kernel's build, which two nodes of one cluster can differ in.
OS_BUILD = "operating-system build"
#: ``substrate.json`` key → the name a difference is given. ``gpu`` is the
#: card a study's model ran on, and ``visibleGPUs`` every card the shard
#: could see, which is all a panel states
#: (``execution_reporting.write_substrate``).
_SUBSTRATE_NAMES = {"python": "Python (as loaded)", "torch": "torch (as loaded)",
                    "transformers": "transformers (as loaded)", "cuda": "CUDA",
                    "gpu": "card", "visibleGPUs": "visible cards",
                    "platform": OS_BUILD}
#: A difference that is dropped where another already tells the same shards
#: apart. The three "as loaded" ones are also in a shard's stamp
#: (``pythonEnvironment``); shards whose models ran on different cards saw
#: different cards.
_ALSO_IN_THE_STAMP = {"Python (as loaded)": "Python",
                      "torch (as loaded)": "library torch",
                      "transformers (as loaded)": "library transformers",
                      "visible cards": "card"}


def _read_json_object(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _what_a_shard_ran(substrate: dict) -> dict:
    return {key: value for key, value in substrate.items()
            if key not in _SUBSTRATE_ENVIRONMENT}


def _environment_facts(config: dict, substrate: dict | None) -> dict:
    """``{name: value}`` for everything a shard's own files say about the
    software and hardware it ran under. A value is None where the shard does
    not say."""
    def text(value):
        return value if isinstance(value, str) and value else None

    facts = {"engine build": text(config.get("appVersion")),
             "platform": text(config.get("platform"))}
    environment = config.get("pythonEnvironment")
    environment = environment if isinstance(environment, dict) else {}
    facts["Python"] = text(environment.get("python"))
    for key in sorted(environment):
        if key not in ("python", "packages"):
            facts[f"Python {key}"] = environment[key]
    packages = environment.get("packages")
    for name in sorted(packages if isinstance(packages, dict) else {}):
        facts[f"library {name}"] = packages[name]
    for key, name in _SUBSTRATE_NAMES.items():
        facts[name] = (substrate or {}).get(key)
    return facts


def _differing(stamps: list[dict], values: list) -> list[dict] | None:
    """Which shards state what, or None when they all state one thing."""
    groups: dict[str, dict] = {}
    for stamp, value in zip(stamps, values):
        groups.setdefault(json.dumps(value, sort_keys=True),
                          {"shards": [], "value": value})["shards"].append(
                              int(stamp["shardIndex"]))
    return (None if len(groups) == 1
            else sorted(groups.values(), key=lambda group: group["shards"]))


def _shown(value) -> str:
    if value is None:
        return "not recorded"
    return value if isinstance(value, str) else json.dumps(
        value, sort_keys=True, ensure_ascii=False)


def _shard_environment(stamps: list[dict],
                       shard_records: list[list[dict]]) -> dict | None:
    """What differs in where the shards ran: the merged run's
    ``notes.shardEnvironment`` before any acceptance, or None when the
    shards ran under one environment. :func:`_held_unless_accepted` then
    holds the merge on it, after every refusal.

    A fan-out gives each shard a consecutive slice of the run's records, and
    the records are in condition order (:func:`plan_shard`,
    :func:`plan_panel_shard`). A difference between two shards therefore
    falls on whatever is compared across them: two conditions where the
    boundary lies between conditions, two parts of one condition where it
    lies inside one. A line saying "mixed" in the methods does not say
    which records ran under what. Maintainer's ruling,
    2026-12-09: the merge waits for the researcher. It names what differs and
    which conditions each shard ran, and keeps every partial; with the
    difference accepted it merges and records all three in the run.

    What is compared is everything a shard's own ``config.json`` and
    ``substrate.json`` say about where it ran (:func:`_environment_facts`). A
    shard that does not say what another does is a difference. Only the
    operating system's build string is recorded without asking.

    First, and whatever is accepted: shards whose ``substrate.json`` files
    say they ran different things are refused, as they always were."""
    configs = [_read_json_object(os.path.join(stamp["_dir"], "config.json")) or {}
               for stamp in stamps]
    substrates = [_read_json_object(os.path.join(stamp["_dir"], "substrate.json"))
                  for stamp in stamps]
    stated = [(stamp, substrate) for stamp, substrate in zip(stamps, substrates)
              if substrate is not None]
    for stamp, substrate in stated[1:]:
        first_stamp, first = stated[0]
        if _what_a_shard_ran(substrate) != _what_a_shard_ran(first):
            fields = ", ".join(
                f"{key} ({json.dumps(first.get(key))} vs "
                f"{json.dumps(substrate.get(key))})"
                for key in sorted(set(first) | set(substrate))
                if key not in _SUBSTRATE_ENVIRONMENT
                and first.get(key) != substrate.get(key))
            raise ShardMergeError(
                "shard merge refused: shared artifact 'substrate.json' "
                f"differs between shard {first_stamp['shardIndex']} and shard "
                f"{stamp['shardIndex']} in {fields} — the shards did not run "
                "the same thing, which no acceptance changes; do not merge "
                "these partials")

    facts = [_environment_facts(config, substrate)
             for config, substrate in zip(configs, substrates)]
    differs: dict[str, list[dict]] = {}
    for fact in dict.fromkeys(key for found in facts for key in found):
        groups = _differing(stamps, [found.get(fact) for found in facts])
        if groups is not None:
            differs[fact] = groups
    for loaded, in_the_stamp in _ALSO_IN_THE_STAMP.items():
        if loaded in differs and in_the_stamp in differs and (
                [group["shards"] for group in differs[loaded]]
                == [group["shards"] for group in differs[in_the_stamp]]):
            del differs[loaded]
    if not differs:
        return None

    shard_conditions = []
    for stamp, records in zip(stamps, shard_records):
        counts: dict[str, int] = {}
        for record in records:
            condition = str(record.get("condition"))
            counts[condition] = counts.get(condition, 0) + 1
        shard_conditions.append({
            "shard": int(stamp["shardIndex"]),
            "conditions": [{"condition": condition, "records": count}
                           for condition, count in counts.items()]})
    return {"differs": differs,
            "needsAcceptance": [fact for fact in differs if fact != OS_BUILD],
            "shardConditions": shard_conditions}


def review_of(differences, needs_acceptance, shard_conditions) -> str:
    """One name for what a held merge shows its reader: which shards state
    what, under each name the merge asks about, and which conditions each
    shard ran. A SHA-256 over those, in one canonical form.

    An acceptance is given for this and no other. It used to keep the names
    alone ("card"), so a shard that ran again on another card, or two shards
    whose cards changed places, was merged on an acceptance of values nobody
    had been shown.

    What the merge records without asking (the operating system's build) is
    no part of it. It reads a job record's ``result.mergeHeld`` as well as
    the proof's own values, so no shape of either can make it raise."""
    differences = differences if isinstance(differences, dict) else {}
    names = sorted({name for name in needs_acceptance if isinstance(name, str)}
                   ) if isinstance(needs_acceptance, list) else []
    shown = {"differences": {name: differences.get(name) for name in names},
             "shardConditions": shard_conditions}
    return hashlib.sha256(json.dumps(
        shown, sort_keys=True, ensure_ascii=True, default=repr).encode("utf-8")).hexdigest()


def _held_unless_accepted(name: str, note: dict | None, *, accepted,
                          job_id: str | None) -> dict | None:
    """Held, unless accepted: shards that ran under different software or
    hardware (``note``, from :func:`_shard_environment`). Returns the note,
    with the acceptance where one was needed.

    The last step of the proof: a merge that asks for an acceptance is one
    that an acceptance completes.

    ``accepted`` is false, true (accepted now), or an acceptance given
    earlier. One given earlier must name what differs, and must have been
    given for what the shards show now (its ``review``, :func:`review_of`):
    the same names over other values, or over the same values on other
    shards, were not what was accepted. An acceptance that carries no
    ``review`` is one recorded before there was one, and is held to the
    names alone."""
    if note is None or not note["needsAcceptance"]:
        return note
    differs, needs = note["differs"], note["needsAcceptance"]
    shard_conditions = note["shardConditions"]
    review = review_of(differs, needs, shard_conditions)
    if isinstance(accepted, dict):
        covered = accepted.get("differences")
        if (isinstance(covered, list) and set(needs) <= set(covered)
                and accepted.get("review", review) == review):
            return {**note, "accepted": accepted}
        accepted = False
    if accepted:
        return {**note, "accepted": {
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "differences": needs, "review": review}}

    job = job_id or "<job-id>"
    # Each command names the review this sentence shows, so running one
    # accepts this and nothing the merge may come to wait on later.
    accept = f"{ACCEPT_FLAG} {REVIEW_FLAG} {review}"
    repair = f"steerlab-server jobs merge {job} {accept}"
    raise ShardEnvironmentHeld(
        "shard merge held for the researcher's acceptance: the shards of "
        f"'{name}' did not all run under one environment — "
        f"{held_account(differs, needs, shard_conditions)} Each shard's own "
        "records are sound, and the shard partials are kept. To merge them, "
        "with what differed and your acceptance recorded in the run and its "
        "methods, accept the mixed environment on this run's job: in the "
        "app, on the job under Server Jobs; on the Mac command line, "
        f"steerlab-cli remote merge {job} {accept} --site <id>; with "
        f"the Python client, steerlab runner merge {job} {accept} "
        "--runner <url>; on the engine itself, "
        f"{repair}. To avoid the difference, run the study again with every "
        "shard under one environment.",
        differences=differs, needs_acceptance=needs,
        shard_conditions=shard_conditions, repair=repair, review=review)


#: The two flags of an acceptance on a command line. ``--review`` carries
#: the name of what a preview showed (:func:`review_of`), and an acceptance
#: that carries one is for that review only.
ACCEPT_FLAG = "--accept-mixed-environment"
REVIEW_FLAG = "--review"


def is_review(value) -> bool:
    """Whether ``value`` has the form of a review's name: the 64 lowercase
    hexadecimal digits :func:`review_of` gives."""
    return (isinstance(value, str) and len(value) == 64
            and all(digit in "0123456789abcdef" for digit in value))


def review_named(held) -> str:
    """The review a held merge's record (``result.mergeHeld``) names, or, for
    a record from before reviews were named, the name of what it shows.
    Never raises."""
    review = held.get("review") if isinstance(held, dict) else None
    if isinstance(review, str) and review:
        return review
    held = held if isinstance(held, dict) else {}
    return review_of(held.get("differences"), needs_named(held),
                     held.get("shardConditions"))


REVIEW_UNUSABLE = ("--review takes the review a merge's preview printed in "
                   "its accept command (64 hexadecimal digits)")
REVIEW_GIVEN_TWICE = ("--review is given once: an acceptance is for one "
                      "review")


def accept_flags(held) -> str:
    """The flags of the accept command for what a held record shows: the
    accept flag and the review the record names. A record whose own review
    has not the form of one (another engine wrote it) gets the flag alone,
    since ``--review`` would refuse that name: a printed command is one
    that can be run."""
    named = review_named(held)
    return (f"{ACCEPT_FLAG} {REVIEW_FLAG} {named}" if is_review(named)
            else ACCEPT_FLAG)


def review_changed_account(job, asked: str, held) -> str:
    """What a command line answers when the review its command names is not
    what the merge waits on now. One wording for the engine's command and
    the Python client."""
    return (f"what the merge of job {job} waits on is not what was reviewed "
            f"({REVIEW_FLAG} {asked[:12]}…): it has changed since. It now "
            "waits on this: "
            + held_account(held.get("differences") if isinstance(held, dict) else None,
                           needs_named(held),
                           held.get("shardConditions") if isinstance(held, dict) else None))


def needs_named(held) -> list[str]:
    """The names a held merge's record (``result.mergeHeld``) says an
    acceptance covers. Never raises: a record is read in whatever shape it
    has, and what is not a name is not one."""
    needs = held.get("needsAcceptance") if isinstance(held, dict) else None
    return ([name for name in needs if isinstance(name, str)]
            if isinstance(needs, list) else [])


def held_account(differences, needs_acceptance, shard_conditions) -> str:
    """What a held merge waits on, in sentences: what differs, which
    conditions each shard ran, and what that touches. One wording for the
    refusal, the engine's command, and the Python client; it reads a job
    record's ``result.mergeHeld`` as well as the proof's own values, so no
    shape of either can make it raise."""
    def shards_said(shards) -> str:
        shards = [shard for shard in shards if isinstance(shard, int)] if isinstance(
            shards, list) else []
        return (("shard " if len(shards) == 1 else "shards ")
                + ", ".join(str(shard) for shard in shards))

    def objects(value) -> list[dict]:
        return [item for item in value if isinstance(item, dict)] if isinstance(
            value, list) else []

    differences = differences if isinstance(differences, dict) else {}
    names = [name for name in needs_acceptance
             if isinstance(name, str)] if isinstance(needs_acceptance, list) else []
    what = "; ".join(
        f"{name}: " + ", ".join(
            f"{_shown(group.get('value'))} ({shards_said(group.get('shards'))})"
            for group in objects(differences.get(name)))
        for name in names)
    who = "; ".join(
        f"shard {entry.get('shard')} ran " + ", ".join(
            f"{ran.get('condition')} ({ran.get('records')} "
            f"record{'' if ran.get('records') == 1 else 's'})"
            for ran in objects(entry.get("conditions")))
        for entry in objects(shard_conditions))
    # Which comparison the difference touches is the allocation's to say, and
    # this sentence does not say it for it: a shard boundary can fall between
    # two conditions or inside one.
    return (f"{what}. Shards are consecutive slices of the run, in condition "
            f"order: {who}. Results made under different software or hardware "
            "can differ in their numbers, so a comparison that sets one "
            "shard's records against another's carries that difference, "
            "whether the two shards ran different conditions or parts of one.")


def _merged_substrate(stamps: list[dict],
                      payloads: list[bytes | None]) -> bytes | None:
    """The merged run's ``substrate.json`` when its shards' copies differ in
    where they ran and in nothing else: the first one written, with each
    differing key null and ``mixed`` saying which shards ran under what.
    None when that is not the case, and the ordinary rule for a shared
    artifact applies.

    A shard that wrote no copy (None) says nothing, which is a difference
    from one that does: a panel's fan-out begun before panels wrote the
    file. That is so only of a copy that names no model. A study's copy says
    what its shard ran, and a study shard without one is not held to that,
    so the ordinary rule refuses it."""
    try:
        parsed = [None if payload is None else json.loads(payload.decode("utf-8"))
                  for payload in payloads]
    except (UnicodeDecodeError, ValueError):
        return None
    stated = [found for found in parsed if found is not None]
    if not stated or not all(isinstance(found, dict) for found in stated) or any(
            _what_a_shard_ran(found) != _what_a_shard_ran(stated[0])
            for found in stated[1:]):
        return None
    if len(stated) < len(parsed) and any("modelID" in found for found in stated):
        return None
    merged, mixed = dict(stated[0]), {}
    for key in _SUBSTRATE_ENVIRONMENT:
        groups = _differing(stamps, [(found or {}).get(key) for found in parsed])
        if groups is not None:
            merged[key], mixed[key] = None, groups
    if not mixed:
        return None
    merged["mixed"] = mixed
    return (json.dumps(merged, indent=2, sort_keys=True)).encode("utf-8")


def _hold_stamp_to_shards(merged_dir: str, proven: "_ProvenShards", log) -> None:
    """Before a half-written merge is marked complete: its ``config.json``
    must not say the run ran under something its shards contradict.

    A merge by an earlier release asked the workspace for the seed policy
    and the model's capabilities, and such a directory may state what its
    shards did not run under. The completion rebuilds and compares the
    derived files, and the stamp is not one of them, so it was marked
    complete as it stood. Run directories are immutable: the stamp is never
    rewritten. A definite contradiction refuses, by field, and a fresh merge
    of the intact shards is the repair. A field the stamp does not state
    (written before a merge carried it) is not a contradiction: the
    directory is finished and the log says what it does not state. A stamp
    that states what the shards do not establish is left alone, and so is a
    directory with no readable ``config.json``, which the log names."""
    try:
        with open(os.path.join(merged_dir, "config.json"),
                  encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, ValueError):
        config = None
    if not isinstance(config, dict):
        # Nothing to hold to the shards. The directory is finished as it
        # always was, and now the log says the stamp was not compared.
        log(f"merge completion: {os.path.basename(os.path.normpath(merged_dir))} "
            "has no readable config.json, so its stamp was not compared with "
            "its shards")
        return
    statements = proven.statements
    notes = config.get("notes") if isinstance(config.get("notes"), dict) else {}

    def stated(value):
        # An empty value states nothing, as it does in a shard's own stamp.
        return _UNSTATED if value is None or value == "" else value

    # (field, what the stamp states, what the shards establish)
    claims = [("seedPolicy", stated(config.get("seedPolicy")),
               stated(statements.seed_policy)),
              ("dtype", stated(config.get("dtype")), stated(statements.dtype))]
    if statements.capabilities is not None:
        note = notes.get("modelCapabilities")
        if not isinstance(note, dict):
            claims.append(("notes.modelCapabilities", _UNSTATED,
                           statements.capabilities))
        else:
            claims += [(f"notes.modelCapabilities.{fact}",
                        note[fact] if fact in note else _UNSTATED,
                        statements.capabilities[fact])
                       for fact in _CAPABILITY_FACTS
                       if fact in statements.capabilities]
    claims.append(("notes.shardSoftware", stated(notes.get("shardSoftware")),
                   stated(statements.software)))
    claims.append(("notes.shardEnvironment", stated(notes.get("shardEnvironment")),
                   stated(statements.environment)))

    def show(value) -> str:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)

    not_stated = []
    for field, has, established in claims:
        if established is _UNSTATED:
            continue
        if has is _UNSTATED:
            not_stated.append(
                f"{field} (the shards state {show(established)})"
                if isinstance(established, str) else field)
        elif has != established:
            raise ShardMergeError(
                f"merge completion refused: {merged_dir} states {field} "
                f"{show(has)} in its config.json, but its shards ran under "
                f"{show(established)} — the stamp was not written from these "
                "shards, and finishing the directory would mark complete a "
                "run that says otherwise. Nothing in it was changed and it "
                "is not marked complete; the shard partials are intact: "
                "merge the shard partials afresh into a new run, which is "
                "stamped with what they ran under")
    if not_stated:
        log(f"merge completion: {os.path.basename(os.path.normpath(merged_dir))} "
            "was stamped before a merge carried these from its shards, and its "
            "config.json is left as it was written: "
            + ", ".join(not_stated)
            + ". A fresh merge of the shard partials states them")


@dataclass
class _ProvenShards:
    """A shard set that has passed every completeness proof — the only input
    the write phase (and the in-place completion of a half-written merge) is
    allowed to consume. Everything here is derived from the partials and the
    live manifest; nothing is written to produce it."""
    stamps: list[dict]
    count: int
    experiment_hash: str
    #: Each shard's ``generations.jsonl`` bytes, in shard order — the merged
    #: file is exactly their concatenation.
    shard_blobs: list[bytes]
    merged_records: list[dict]
    battery_blobs: list[bytes]
    battery_records: list[dict]
    manifest: object
    #: What the shards stated about how they ran
    #: (``run_artifacts.ShardStatements``), for the merged run's stamp.
    statements: object = None
    #: The answer parser the shards' reports name, or None
    #: (:func:`_prove_one_parser_stamp`).
    parser_stamp: dict | None = None
    #: The shards' J-lens traces that hold rows, in shard order
    #: (:func:`_prove_one_trace`). The merged trace is exactly their
    #: concatenation. Paths, not bytes: a trace can run to gigabytes.
    trace_paths: tuple = ()

    @property
    def shard_runs(self) -> list[str]:
        return [os.path.basename(s["_dir"].rstrip(os.sep)) for s in self.stamps]

    def sharded_block(self, shard_job_ids: list[str] | None) -> dict:
        block = {"shardCount": self.count, "shardRuns": self.shard_runs}
        if shard_job_ids:
            block["shardJobIDs"] = list(shard_job_ids)
        return block


def merge_shard_runs(name: str, shard_dirs: list[str], *, root: str,
                     shard_job_ids: list[str] | None = None,
                     job_id: str | None = None,
                     log=None,
                     accept_mixed_environment: bool | dict = False) -> str:
    """Assemble one ordinary immutable run directory from K shard partials.

    Shards that did not all run under one environment are merged only with
    ``accept_mixed_environment``; without it the merge raises
    :class:`ShardEnvironmentHeld` (:func:`_held_unless_accepted`). True is
    an acceptance given now. A record of one given earlier,
    ``{"at": ..., "differences": [...]}``, is carried into the run as it is,
    and must name everything the merge would ask about.

    Completeness is proved BEFORE anything is written: every expected cell
    present exactly once across shards (an errored variant condition — one
    error record instead of generations, same as a single-job run — excuses
    its own cells), no cross-shard duplicates, every shard complete. The
    merged ``generations.jsonl`` is the byte concatenation in shard order
    (= global record order), ``report.json`` is rebuilt over the merged
    records through the SAME report-building code the single-job path uses,
    and ``config.json`` (schema 2, closed contract) is written once by the
    merge. Shard provenance goes into ``report.json`` as the ``sharded``
    block; what the shards' own stamps state is carried into the merged
    stamp's fields and notes (``notes.shardSoftware`` names shards by index
    where they differ).

    The assembly is ATOMIC from a reader's point of view: the final run name
    is reserved (an empty directory, the same ``mkdir(2)`` exclusivity every
    run relies on), every file is written into
    ``runs/.merge-staging/<that name>/``, and the finished staging directory
    is renamed onto the reservation in one step. A process that dies mid-way
    leaves a hidden staging directory and an empty reservation — never a
    run-shaped directory with records and no report — and a later merge or
    reconcile pass sweeps both (:func:`sweep_stale_merge_staging`). A merge
    that REFUSES after the reservation (a shared-artifact mismatch) discards
    its own staging and the empty reservation itself.

    Shard partials are KEPT after a successful merge (deliberate): the runs
    area is immutable by contract and automated deletion of run directories
    is exactly the class of destructive act this instrument avoids — the
    merged report's ``sharded`` block names the partials so a researcher can
    archive or remove them by hand.
    """
    _log = log or (lambda *_: None)
    proven = _prove_shards(name, shard_dirs, root=root,
                           accept_mixed_environment=(
                               accept_mixed_environment
                               if isinstance(accept_mixed_environment, dict)
                               else accept_mixed_environment is True),
                           job_id=job_id)
    sweep_stale_merge_staging(root, log=_log)

    from . import paths
    # Reserve the NAME first — config.json stamps ``runId`` from the
    # directory's basename, so the staging twin must carry the final name.
    merged_dir = paths.make_unique_run_directory(f"exp-{name}-run", root)
    staging = _staging_path_for(merged_dir)
    try:
        os.makedirs(os.path.dirname(staging), exist_ok=True)
        os.mkdir(staging)
    except OSError:
        _rmdir_if_empty(merged_dir)
        raise
    _log(f"shard merge: assembling {len(proven.merged_records)} records from "
         f"{proven.count} shard(s) → {merged_dir}")
    try:
        _assemble(name, proven, staging, root=root, shard_job_ids=shard_job_ids,
                  job_id=job_id, log=_log)
        # One atomic step: rename(2) replaces the EMPTY reservation with the
        # finished tree. A non-empty target would refuse (ENOTEMPTY), which
        # is the immutability rule enforced by the kernel.
        os.rename(staging, merged_dir)
    except BaseException:
        # SystemExit/KeyboardInterrupt included: whatever ends this merge
        # must not leave a run-shaped directory behind. A SIGKILL cannot be
        # caught; that case is the sweep's.
        shutil.rmtree(staging, ignore_errors=True)
        _rmdir_if_empty(merged_dir)
        raise
    _log(f"shard merge complete → {merged_dir} (shard partials kept: "
         + ", ".join(proven.shard_runs) + ")")
    return merged_dir


class NothingToComplete(ShardMergeError):
    """A merge completion found no stream of the merged run to complete:
    the run LACKS the file, which its parts do not contradict. What the run
    is held to is then what its record says (``api.jobs``): an empty stage
    directory was called "not what its retained parts rebuild", and its
    pipeline unconfirmed, while the archive its record names held every
    file of it (a second independent review, 2026-12-19)."""


class NotAsVerified(ShardMergeError):
    """A merge completion would add a file whose rebuilt bytes are not the
    ones the caller says were verified (``complete_merged_run``,
    ``expected``). Nothing was added."""


def complete_merged_run(name: str, merged_dir: str, shard_dirs: list[str], *,
                        root: str, shard_job_ids: list[str] | None = None,
                        log=None, even_if_complete: bool = False,
                        proved: set | None = None,
                        expected: dict | None = None,
                        only: set | None = None) -> list[str]:
    """Finish a merged run directory that an interrupted merge left without
    ``report.json``, the completion marker, or that lost it afterwards.

    This is the repair for a directory the PRE-staging merge half-wrote
    (records in, report never written), and for any later loss of a merged
    run's report. It re-proves the shard set exactly as a merge does, then
    checks that the byte streams already in the directory are EXACTLY what a
    merge writes (``generations.jsonl`` == the shard concatenation, and
    ``battery.jsonl`` likewise when present): completing a torn or foreign
    record stream would certify records the shards never produced, so that
    refuses.

    Everything else a merge writes is then rebuilt into a hidden staging
    twin by the merge's own writer (:func:`_write_evidence`): the shared
    vector weights and their sidecars, ``substrate.json``, the advisories,
    the device-memory figures, a panel's transcript directories, and the
    files derived from the records. Every file the directory already holds
    must match the rebuilt bytes, or the completion refuses before adding
    anything. ONLY what the directory lacks is added, by a step that fails
    where a file already is and never replaces one
    (:func:`_add_never_replace`), with ``report.json`` last, so a reader
    that sees the marker sees everything else. Nothing in the run directory
    is ever rewritten, and nothing in a shard partial is touched.

    A file that another writer puts in the directory after it was checked
    and before this repair adds its own is not replaced, and is not taken
    on trust either: it is held to the rebuilt bytes like any file that was
    there from the start, and one that differs ends the repair before the
    report is added.

    The staging twin is this repair's own
    (``runs/.merge-staging/repair-<run>.<random>/<run>``): the scratch of a
    repair that was killed is never in the way of the next one, and two
    repairs of one run never write into one folder. What a killed repair
    leaves is the sweep's to remove, when it is old enough to be nobody's
    (:func:`sweep_stale_merge_staging`). (Before 2026-12-18 the twin had
    the run's own name, and a killed repair's left every later one failing
    on it until it was an hour old; external review 2026-12-18, R4.)

    (Before 2026-12-18 only the files derived from the records were rebuilt
    and compared. A directory that had lost its report and its weights was
    given the report and marked complete without the weights, and weights
    that had been altered were left under a new report; external review
    2026-12-18, F3.)

    Two files are held to the shards by what they state and never byte for
    byte. ``config.json`` records when and by which build the merge was
    made (:func:`_hold_stamp_to_shards`); a directory without one is not
    given another, since a repair cannot restate that. ``experiment.json``
    carries the freeze stamps the experiment's hash leaves out
    (:func:`_hold_experiment_to_shards`); one that is missing is written
    from the experiment the shards are proved against.

    A directory that has its report is complete, and is returned as it is,
    unopened. ``even_if_complete`` opens it all the same and holds it to the
    same account, report included: for a run that an earlier repair marked
    finished, which may have been given its report without the rest
    (external review 2026-12-18, R3).

    ``proved``: a set the caller passes to learn which files of the
    directory this completion held to the shards BYTE FOR BYTE, by their
    paths in the run: the record streams, and everything rebuilt and
    compared or added. ``config.json`` and ``experiment.json`` are never in
    it (they are held by what they state), nor is any file a merge does
    not write. It is filled only when the completion succeeds.

    ``expected``: SHA-256 by path in the run, for files that were verified
    as the run's evidence. A file this completion would ADD is added only
    when its rebuilt bytes have the digest given for it here; otherwise
    :class:`NotAsVerified` is raised before anything is added. What a
    person accepted in place of what the shards make is not put back from
    the shards.

    ``only``: paths in the run. A file this completion would add is added
    only if it is one of them, and is otherwise left out without a
    refusal: a person took the run as it stood WITHOUT that file, and the
    shards' copy is not put where a person accepted there being none (an
    independent review, 2026-12-19). A file that is left out is not in
    ``proved``.

    Returns the paths added, relative to the directory (empty when it was
    already complete). Raises :class:`ShardMergeError` when it cannot be
    completed in place; the shard partials are untouched either way.
    """
    _log = log or (lambda *_: None)
    if resume_mod.is_complete(merged_dir) and not even_if_complete:
        return []
    # A half-written merge of shards that ran under different environments is
    # finished only on the acceptance its own stamp records; with none there,
    # the shards are held as they are for a merge.
    stamp = _read_json_object(os.path.join(merged_dir, "config.json")) or {}
    notes = stamp.get("notes") if isinstance(stamp.get("notes"), dict) else {}
    recorded = notes.get("shardEnvironment")
    recorded = recorded.get("accepted") if isinstance(recorded, dict) else None
    try:
        proven = _prove_shards(
            name, shard_dirs, root=root,
            accept_mixed_environment=recorded if isinstance(recorded, dict) else False)
    except ShardEnvironmentHeld as held:
        # Not the hold: this directory's stamp is written, and nothing a
        # researcher accepts now is in it.
        covered = recorded.get("differences") if isinstance(recorded, dict) else None
        raise ShardMergeError(
            f"merged run {merged_dir} cannot be completed in place: its shards "
            "did not all run under one environment "
            f"({', '.join(held.needs_acceptance)}), and "
            + ("the acceptance its stamp records was given for other values "
               "than the shards now show"
               if isinstance(covered, list)
               and set(held.needs_acceptance) <= set(covered)
               else "its stamp records no acceptance of that")) from held
    _verify_stream(os.path.join(merged_dir, "generations.jsonl"),
                   b"".join(proven.shard_blobs), what="generations.jsonl",
                   merged_dir=merged_dir, required=True)
    battery_path = os.path.join(merged_dir, "battery.jsonl")
    if proven.battery_blobs:
        _verify_stream(battery_path, b"".join(proven.battery_blobs),
                       what="battery.jsonl", merged_dir=merged_dir,
                       required=False)
    elif os.path.exists(battery_path):
        raise ShardMergeError(
            f"merge completion refused: {merged_dir} holds a battery.jsonl "
            "but no shard partial carries battery records — the directory "
            "is not the merge of these shards")
    # The J-lens trace, as the records: what is there must be the shards'
    # rows in shard order, and a half-written directory without it is given
    # it below (a merge from before the trace was assembled left the records
    # alone). A directory that already has its report is complete and is not
    # opened here: an earlier release's finished merge stays as it is.
    trace_path = os.path.join(merged_dir, _TRACE_FILENAME)
    if os.path.exists(trace_path):
        if not proven.trace_paths:
            raise ShardMergeError(
                f"merge completion refused: {merged_dir} holds a "
                f"{_TRACE_FILENAME} but no shard partial carries trace rows "
                "— the directory is not the merge of these shards")
        _verify_trace(trace_path, proven.trace_paths, merged_dir=merged_dir)
    _hold_stamp_to_shards(merged_dir, proven, _log)
    _hold_experiment_to_shards(merged_dir, proven)

    sweep_stale_merge_staging(root, log=_log)
    # The twin keeps the run's basename (what a merge's writers stamp names
    # from) under a parent that is this repair's alone.
    basename = os.path.basename(os.path.normpath(merged_dir))
    staging_root = os.path.dirname(_staging_path_for(merged_dir))
    os.makedirs(staging_root, exist_ok=True)
    own = tempfile.mkdtemp(prefix=f"repair-{basename}.", dir=staging_root)
    staging = os.path.join(own, basename)
    added: list[str] = []
    try:
        os.mkdir(staging)
        # The whole run a merge of these shards writes, beside the directory.
        # The record streams proved in place above are not written again:
        # they can run to gigabytes, and what is there is already theirs.
        in_place = {"generations.jsonl"}
        in_place.update(entry for entry in ("battery.jsonl", _TRACE_FILENAME)
                        if os.path.exists(os.path.join(merged_dir, entry)))
        _write_stamp(proven, staging, job_id=None)
        # The stamp is this repair's own and is not the merge's: it is never
        # put in the directory.
        os.unlink(os.path.join(staging, "config.json"))
        _write_evidence(name, proven, staging, root=root,
                        shard_job_ids=shard_job_ids, log=lambda *_: None,
                        in_place=frozenset(in_place))
        staged = sorted(
            (os.path.relpath(os.path.join(dirpath, filename), staging)
             for dirpath, _dirs, filenames in os.walk(staging)
             for filename in filenames),
            # The completion marker goes in LAST.
            key=lambda entry: (entry == resume_mod.COMPLETION_FILENAME, entry))
        # Refuse BEFORE adding anything: every file already present must be
        # byte-identical to what the shards rebuild.
        # Whether a file is here is decided FIRST, and the comparison comes
        # after: a file that arrives between the two is then either compared
        # here, or not counted as held and met again by the add below, which
        # compares what it collides with. The other order counted a file
        # that arrived after the comparison as held, uncompared.
        held: set[str] = set()
        for entry in staged:
            here = os.path.lexists(os.path.join(merged_dir, entry))
            _refuse_unless_as_rebuilt(merged_dir, staging, entry)
            if here:
                held.add(entry)
        if expected:
            # Before anything is added: what would be added is what was
            # verified, or nothing is.
            other = sorted(
                entry for entry in staged
                if entry not in held and entry.replace(os.sep, "/") in expected
                and _sha256_file(os.path.join(staging, entry))
                != expected[entry.replace(os.sep, "/")])
            if other:
                refusal = NotAsVerified(
                    f"merge completion refused: {merged_dir} lacks "
                    + ", ".join(f"'{entry}'" for entry in other[:5])
                    + (f", and {len(other) - 5} more" if len(other) > 5 else "")
                    + ", and what the shard partials rebuild for "
                    + ("it is" if len(other) == 1 else "them is")
                    + " not what was verified as the run's evidence: "
                    "nothing was added")
                refusal.affected_files = tuple(other)
                raise refusal
        # A long rebuild is still this repair's: the sweep goes by age.
        os.utime(own)
        left_out: list[str] = []
        for entry in staged:
            if entry in held:
                continue
            if only is not None and entry.replace(os.sep, "/") not in only:
                # Not among the files the run was taken with: it is not
                # this repair's to add.
                left_out.append(entry)
                continue
            target = os.path.join(merged_dir, entry)
            try:
                os.makedirs(os.path.dirname(target), exist_ok=True)
                landed = _add_never_replace(os.path.join(staging, entry), target)
            except (FileExistsError, NotADirectoryError):
                # Something arrived where a directory of the run belongs.
                _refuse_unless_as_rebuilt(merged_dir, staging, entry)
                raise
            if landed:
                added.append(entry)
                continue
            # Another writer put this file here after it was checked. Theirs
            # stays: nothing is replaced. It is held to the rebuilt bytes
            # like any file that was here from the start, and the report,
            # which is last, is not added over one that differs.
            _refuse_unless_as_rebuilt(merged_dir, staging, entry)
            if entry == _EXPERIMENT_FILENAME:
                _hold_experiment_to_shards(merged_dir, proven)
    finally:
        shutil.rmtree(own, ignore_errors=True)
    if proved is not None:
        proved.update(entry.replace(os.sep, "/") for entry in (*staged, *in_place)
                      if entry != _EXPERIMENT_FILENAME and entry not in left_out)
    _log(f"merge completion: added {', '.join(added) or 'nothing'} to "
         f"{merged_dir} (rebuilt from {proven.count} shard partial(s))"
         + (f"; not added, because the run was taken as it stood without "
            f"{'it' if len(left_out) == 1 else 'them'}: "
            + ", ".join(left_out[:5])
            + (f", and {len(left_out) - 5} more" if len(left_out) > 5 else "")
            if left_out else ""))
    return added


#: Held to the shards by what it states, never byte for byte
#: (:func:`_hold_experiment_to_shards`).
_EXPERIMENT_FILENAME = "experiment.json"


def _hold_experiment_to_shards(merged_dir: str, proven: "_ProvenShards") -> None:
    """A merged run's ``experiment.json`` must be the experiment its shards
    ran, by the experiment's own hash.

    The file is the manifest as it stood when the merge was made, freeze
    stamps and all, and the hash leaves those stamps out: an experiment
    frozen after its shards ran says so in a later copy, with nothing about
    the study changed. So the bytes are not compared. A copy that cannot be
    read as an experiment, or that hashes to another one, is refused. A
    missing copy is the repair's to add."""
    path = os.path.join(merged_dir, _EXPERIMENT_FILENAME)
    if not os.path.lexists(path):
        return
    try:
        from .manifest import Manifest
        with open(path, encoding="utf-8") as handle:
            stated = Manifest.from_dict(json.load(handle)).content_hash()
    except Exception:  # noqa: BLE001 - whatever it is, it is not the experiment
        stated = None
    if stated != proven.experiment_hash:
        raise ShardMergeError(
            f"merge completion refused: {merged_dir} already holds an "
            f"'{_EXPERIMENT_FILENAME}' that "
            + ("cannot be read as an experiment" if stated is None else
               f"is another experiment ({stated[:12]}…) than the one the "
               f"shard partials ran ({proven.experiment_hash[:12]}…)")
            + " — the directory is torn or foreign and cannot be completed "
            "in place; the shard partials are intact")


def _refuse_unless_as_rebuilt(merged_dir: str, staging: str, entry: str) -> None:
    """``entry`` is a file a merge of the shards writes, rebuilt in
    ``staging``. Where the directory already holds it, it must hold the same
    bytes; where it does not, there must be room for it."""
    above = os.path.dirname(entry)
    while above:
        holder = os.path.join(merged_dir, above)
        if os.path.lexists(holder) and not os.path.isdir(holder):
            raise ShardMergeError(
                f"merge completion refused: {merged_dir} holds a file "
                f"'{above}' where the shard partials rebuild a directory (for "
                f"'{entry}') — the directory is torn or foreign and cannot be "
                "completed in place; the shard partials are intact")
        above = os.path.dirname(above)
    target = os.path.join(merged_dir, entry)
    if not os.path.lexists(target) or entry == _EXPERIMENT_FILENAME:
        return
    if not os.path.isfile(target) or not _same_bytes(
            target, os.path.join(staging, entry)):
        refusal = ShardMergeError(
            f"merge completion refused: {merged_dir} already holds a "
            f"'{entry}' that differs from the one the shard partials "
            "rebuild — the directory is torn or foreign and cannot be "
            "completed in place; the shard partials are intact")
        # Which file, for a record that names what a person looks at.
        refusal.affected_files = (entry,)
        raise refusal


@contextlib.contextmanager
def kept_from_the_sweep(scratch: str):
    """Keep ``scratch`` (a folder under ``runs/.merge-staging/``) from the
    sweep for as long as the block runs, however long that is.

    The sweep removes what is older than :data:`STALE_STAGING_AGE_SECONDS`
    by the folder's own time, which filling a file inside it does not move.
    A merge in another process (the command-line merge) sweeps too, so work
    that outlasts that age could lose its scratch mid-way. The folder is
    touched on a timer until the block ends; a process that is killed stops
    touching, and its scratch ages and is swept as before."""
    done = threading.Event()

    def keep():
        while not done.wait(STAGING_KEPT_FRESH_EVERY_SECONDS):
            try:
                os.utime(scratch)
            except OSError:
                return
    keeper = threading.Thread(target=keep, daemon=True,
                              name="merge-staging-kept-fresh")
    keeper.start()
    try:
        yield
    finally:
        done.set()
        keeper.join(timeout=5)


def sweep_stale_merge_staging(root: str, *, log=None,
                              min_age_seconds: float | None = None) -> list[str]:
    """Remove the residue of merges whose process died mid-assembly: entries
    under ``runs/.merge-staging/`` older than ``min_age_seconds`` (default
    :data:`STALE_STAGING_AGE_SECONDS`), plus the EMPTY reservation each one
    left under ``runs/`` — ``rmdir(2)`` refuses anything but an empty
    directory, so a populated twin is never touched. A staging directory is
    scratch this module created and never a run; the reservation is a name
    with nothing behind it. Returns the staging basenames swept."""
    _log = log or (lambda *_: None)
    age_floor = (STALE_STAGING_AGE_SECONDS if min_age_seconds is None
                 else min_age_seconds)
    from . import paths
    runs_root = paths.runs_directory(root)
    staging_root = os.path.join(runs_root, MERGE_STAGING_DIRNAME)
    try:
        entries = sorted(os.listdir(staging_root))
    except OSError:
        return []
    now = time.time()
    swept: list[str] = []
    for entry in entries:
        path = os.path.join(staging_root, entry)
        try:
            age = now - os.stat(path).st_mtime
        except OSError:
            continue
        if age < age_floor:
            continue
        twin = os.path.join(runs_root, entry)
        if not os.path.isdir(twin):
            twin_note = "no reservation under runs/"
        elif _rmdir_if_empty(twin):
            twin_note = "removed its empty reservation under runs/"
        else:
            twin_note = f"runs/{entry} is populated and was left alone"
        shutil.rmtree(path, ignore_errors=True)
        swept.append(entry)
        _log(f"swept stale merge staging '{entry}' ({int(age)} s old — an "
             f"interrupted merge's scratch); {twin_note}")
    return swept


def find_merged_runs_for_job(name: str, root: str,
                             job_id: str) -> list[tuple[str, bool]]:
    """The merged runs a given parent record has already produced, complete or
    not: run-shaped directories (``<stamp>-exp-<name>-run``, with or without a
    collision suffix) under ``runs/`` whose ``config.json`` stamps ``jobId``
    equal to ``job_id`` — the merge writes the PARENT's record id there, and
    nothing else does. Newest first, as ``(path, is_complete)``.

    The reconciler consults this before merging so a controller that died
    after assembling a run — before recording it on the parent (the window
    the evidence packaging widens), or, under the pre-staging merge, before
    writing the report — adopts or finishes its own earlier directory rather
    than merging again beside it and leaving the first as an orphan."""
    from . import paths
    runs_root = paths.runs_directory(root)
    try:
        entries = os.listdir(runs_root)
    except OSError:
        return []
    suffix = f"-exp-{name}-run"
    found: list[tuple[str, bool]] = []
    for entry in entries:
        if entry.startswith("."):
            continue
        stem = entry
        head, dash, tail = entry.rpartition("-")
        if dash and tail.isdigit() and head.endswith(suffix):
            stem = head  # ``…-run-2``: a same-millisecond collision suffix
        if not stem.endswith(suffix):
            continue
        path = os.path.join(runs_root, entry)
        if not os.path.isdir(path):
            continue
        try:
            with open(os.path.join(path, "config.json"), encoding="utf-8") as handle:
                config = json.load(handle)
        except (OSError, ValueError):
            continue
        if not isinstance(config, dict) or config.get("jobId") != job_id:
            continue
        found.append((path, resume_mod.is_complete(path)))
    found.sort(key=lambda item: os.path.basename(item[0]), reverse=True)
    return found


#: The J-lens trace, by value as ``resume`` names it: one row per traced
#: response, in the response's own shard.
_TRACE_FILENAME = resume_mod.RESPONSE_SIDE_STREAMS[0]


def _prove_one_trace(stamps: list[dict],
                     shard_records: list[list[dict]]) -> tuple:
    """Hold each shard's J-lens trace to that shard's traced responses, and
    return the traces that hold rows, in shard order.

    A response the readout traced carries a ``jlensReadout`` block in its
    record, and its row was written to the shard's ``jlens-readout.jsonl``
    before the record was. The merged run's records keep those blocks, so
    its trace must hold those rows: one for each, and no other. A merge used
    to copy the records and leave the rows in the partials, so a run was
    marked complete with records that pointed at no trace at all.

    Rows are matched as a resumed run matches them
    (``resume.reconcile_side_streams``), by the record's key, and are read a
    line at a time."""
    paths = []
    for stamp, records in zip(stamps, shard_records):
        index = stamp["shardIndex"]
        traced = {resume_mod.record_key(record) for record in records
                  if isinstance(record.get("jlensReadout"), dict)}
        path = os.path.join(stamp["_dir"], _TRACE_FILENAME)
        scan = resume_mod._CompleteLines(path)
        seen: set = set()
        stray = 0
        for row, _raw in scan:
            key = resume_mod.record_key(row)
            try:
                hash(key)
            except TypeError:
                raise ShardMergeError(
                    f"shard merge refused: shard {index}'s {_TRACE_FILENAME} "
                    "holds a row that names no response (its condition, "
                    "prompt, or sample is not a plain value) — the trace is "
                    "not the one this shard's run wrote; the shard partials "
                    "are untouched") from None
            if key in seen:
                raise ShardMergeError(
                    f"shard merge refused: shard {index}'s {_TRACE_FILENAME} "
                    f"holds 2 rows for one response {_describe_key(key)} — "
                    "the trace is not the one this shard's run wrote; the "
                    "shard partials are untouched")
            seen.add(key)
            stray += key not in traced
        if scan.torn:
            raise ShardMergeError(
                f"shard merge refused: shard {index}'s {_TRACE_FILENAME} is "
                "cut off in a row, or holds a line that is not a row — a "
                "complete shard's trace is whole rows to its end; the shard "
                "partials are untouched")
        if stray:
            raise ShardMergeError(
                f"shard merge refused: {stray} row(s) of shard {index}'s "
                f"{_TRACE_FILENAME} belong to no traced response of that "
                "shard — the trace and the records are not one run's; the "
                "shard partials are untouched")
        absent = traced - seen
        missing = [key for key in (resume_mod.record_key(record)
                                   for record in records) if key in absent]
        if missing:
            raise ShardMergeError(
                f"shard merge refused: {len(missing)} traced response(s) of "
                f"shard {index} have no row in its {_TRACE_FILENAME} (first: "
                f"{_describe_key(missing[0])}) — the merged run's records "
                "would point at observations it does not hold; the shard "
                "partials are untouched")
        if seen:
            paths.append(path)
    return tuple(paths)


def _write_trace(paths: tuple, into: str) -> None:
    """The merged trace: the shards' rows, byte for byte, in shard order."""
    with open(os.path.join(into, _TRACE_FILENAME), "wb") as handle:
        for path in paths:
            with open(path, "rb") as source:
                shutil.copyfileobj(source, handle, 1 << 20)


def _verify_trace(path: str, parts: tuple, *, merged_dir: str) -> None:
    """Refuse a merged trace that is not the shards' rows in shard order.
    Lengths first; then both sides are digested a block at a time, never
    held whole."""
    same = os.path.getsize(path) == sum(os.path.getsize(part) for part in parts)
    if same:
        expected = hashlib.sha256()
        for part in parts:
            with open(part, "rb") as source:
                for block in iter(lambda: source.read(1 << 20), b""):
                    expected.update(block)
        same = _sha256_file(path) == expected.hexdigest()
    if not same:
        raise ShardMergeError(
            f"merge completion refused: {merged_dir}/{_TRACE_FILENAME} is not "
            "the byte concatenation of the shard partials' traces — the "
            "stream is torn or foreign, and completing it would certify "
            "observations the shards never produced; the shard partials are "
            "intact")


def _prove_one_seed_rule(name: str, manifest, stamps: list[dict],
                         shard_records: list[list[dict]]) -> None:
    """Refuse a merge whose shards' sampled records state seed policies other
    than the one this engine applies to the manifest.

    The content hash cannot see it: a fan-out that straddles an engine
    update runs one unchanged manifest under two readings. Before a declared
    derivedSHA256 was honored at one sample per item (issue #3), such a study
    ran under manifestSeeds; with one listed seed the shards' keys still
    agree, so every completeness check above passes and the merge would mix
    two rules in one run. A panel's turns take seeds by their own rule and
    are not compared here."""
    if manifest.study_kind == "multiAgent":
        return
    from . import sampling
    expected = (sampling.DERIVED_SHA256 if sampling.manifest_derives_seeds(manifest)
                else sampling.MANIFEST_SEEDS)
    stated: dict[str, list[int]] = {}
    for stamp, records in zip(stamps, shard_records):
        for record in records:
            if resume_mod.record_key(record)[-1] != resume_mod.KIND_SAMPLED:
                continue
            policy = record.get("seedPolicy")
            if policy:
                shards = stated.setdefault(str(policy), [])
                if int(stamp["shardIndex"]) not in shards:
                    shards.append(int(stamp["shardIndex"]))
    if set(stated) <= {expected}:
        return
    found = "; ".join(f"seedPolicy {policy} in shard(s) "
                      f"{', '.join(str(index) for index in shards)}"
                      for policy, shards in sorted(stated.items()))
    raise ShardMergeRefusal(
        f"shard merge refused: the shards' sampled records state {found}, but "
        f"this engine merges '{name}' under seedPolicy {expected} (a declared "
        "derivedSHA256 is now honored at one sample per item) — the fan-out "
        "straddled a change of seed rule, and merging would mix two rules in "
        "one run; the shard partials are untouched",
        gate=MANIFEST_EPOCH,
        repair=(f"steerlab-server study submit {name} --verb run --executor "
                f"slurm --parallel {len(stamps)}  (a fresh fan-out on one "
                "engine release; do not merge these partials)"))


def _one_stated(name: str, stamps: list[dict], where: str, what: str,
                values: list) -> object:
    """The value every shard that states it states, or a refusal naming the
    shards on each side. ``values`` holds ``_UNSTATED`` for a shard that does
    not state it; ``where`` names the file and key it was read from. None
    when no shard states it."""
    def show(value) -> str:
        return value if isinstance(value, str) else json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    stated: dict[str, list[int]] = {}
    chosen: dict[str, object] = {}
    for stamp, value in zip(stamps, values):
        if value is _UNSTATED:
            continue
        key = json.dumps(value, sort_keys=True)
        stated.setdefault(key, []).append(int(stamp["shardIndex"]))
        chosen[key] = value
    if len(stated) > 1:
        found = ", but ".join(
            f"shard(s) {', '.join(str(i) for i in shards)} recorded "
            f"{show(chosen[key])}"
            for key, shards in sorted(stated.items(), key=lambda kv: kv[1]))
        raise ShardMergeRefusal(
            f"shard merge refused: the shards of '{name}' do not state one "
            f"{what}: {found} ({where}). A merged run states "
            "one, and merging would describe as one run what ran as two; "
            "the shard partials are untouched",
            gate=MANIFEST_EPOCH,
            repair=(f"steerlab-server study submit {name} --verb run "
                    f"--executor slurm --parallel {len(stamps)}  (a fresh "
                    f"fan-out whose shards all run under one {what}; do "
                    "not merge these partials)"))
    return next(iter(chosen.values()), None)


def _prove_one_parser_stamp(name: str, stamps: list[dict]) -> dict | None:
    """The answer parser the shards' own ``report.json`` files say they
    parsed with (``numericParser``: name, kind, registry file, registry
    hash), or None. Refuses a shard set that states two.

    A declared parser reads each answer while it is generated, and the
    merge carries those records as they are: it parses nothing. It used to
    resolve the registry again, as the workspace held it at the merge, only
    to write this stamp, so a registry edited after the shards finished put
    the hash of a file no answer was parsed with on the merged run, and a
    registry removed by then stopped the merge. Nothing here reads the
    workspace. Carried only when every shard states it, as the other stamps
    are (:func:`_prove_one_execution_stamp`)."""
    stated: list = []
    for stamp in stamps:
        try:
            with open(os.path.join(stamp["_dir"], "report.json"),
                      encoding="utf-8") as handle:
                report = json.load(handle)
        except (OSError, ValueError):
            report = None
        block = report.get("numericParser") if isinstance(report, dict) else None
        stated.append(block if isinstance(block, dict) and block else _UNSTATED)
    agreed = _one_stated(name, stamps, "report.json numericParser",
                         "answer parser", stated)
    if agreed is None or any(value is _UNSTATED for value in stated):
        return None
    return dict(agreed)


def _prove_one_execution_stamp(name: str, manifest, stamps: list[dict],
                               shard_records: list[list[dict]]):
    """What the shards stated, in their own ``config.json``, about how they
    ran: the seed policy in force, the precision the model ran in, and the
    chat-template capabilities their prompts were rendered under. Refuses a
    shard set that states two different things; returns the
    ``run_artifacts.ShardStatements`` the merged run is stamped with.

    The merge used to ask the workspace for the first and the last when it
    wrote the merged run's stamp. A panel file or a capability record changed
    after the shards finished then stamped a run none of them ran, beside
    records that said otherwise; the manifest hash cannot see either file
    change. Nothing here reads the workspace.

    A field some shard does not state (a shard from before the field was
    stamped, or one that could not learn it) is not a disagreement. It is
    carried only when every shard states it. Otherwise the precision is left
    unstated, the capability note is left out (or, when every shard has a
    note, the one fact some shard's note lacks is), and the seed policy is
    taken from what cannot have changed: an ordinary study's hash-matched
    manifest (the rule :func:`_prove_one_seed_rule` has already held the
    records to), or a panel's own turn records, which say whether any turn
    drew a seed.

    What is compared is what the shards STAMPED. Two things make stamps
    differ without the shards having rendered or sampled differently, and
    both are refused all the same, as a fan-out that did not run under one
    reading: a capability override set in the workspace between two shards'
    starts (the note states the record with its overrides, while a prompt is
    rendered through the loaded tokenizer's own template), and a fan-out
    that straddles the release that corrected a panel's seed-policy stamp."""
    from . import run_artifacts, sampling

    configs: list[dict] = []
    for stamp in stamps:
        try:
            with open(os.path.join(stamp["_dir"], "config.json"),
                      encoding="utf-8") as handle:
                config = json.load(handle)
        except (OSError, ValueError):
            config = None
        configs.append(config if isinstance(config, dict) else {})

    def one(field: str, what: str, values: list) -> object:
        return _one_stated(name, stamps, f"config.json {field}", what, values)

    def text(config: dict, key: str):
        value = config.get(key)
        return value if isinstance(value, str) and value else _UNSTATED

    seed_policies = [text(config, "seedPolicy") for config in configs]
    seed_policy = one("seedPolicy", "seed policy", seed_policies)
    dtypes = [text(config, "dtype") for config in configs]
    dtype = one("dtype", "model precision", dtypes)
    notes = [config.get("notes") if isinstance(config.get("notes"), dict) else {}
             for config in configs]
    capability_notes = [note.get("modelCapabilities")
                        if isinstance(note.get("modelCapabilities"), dict) else None
                        for note in notes]
    for fact in _CAPABILITY_FACTS:
        one(f"notes.modelCapabilities.{fact}", "reading of the chat template",
            [note[fact] if note is not None and fact in note else _UNSTATED
             for note in capability_notes])

    if any(policy is _UNSTATED for policy in seed_policies):
        if manifest.study_kind == "multiAgent":
            recorded = {record.get("seedPolicy") for records in shard_records
                        for record in records} - {None}
            seed_policy = (None if not recorded
                           else sampling.DERIVED_SHA256
                           if sampling.DERIVED_SHA256 in recorded
                           else sampling.MANIFEST_SEEDS)
        else:
            seed_policy = sampling.run_seed_policy(manifest)
    if any(value is _UNSTATED for value in dtypes):
        dtype = None
    capabilities = None
    if all(note is not None for note in capability_notes):
        # Key by key: what every shard states, and states the same. A fact
        # some shard does not state is left out (two shards that state it
        # differently were refused above), and so is any other key the
        # shards do not share. A record no single value names is null.
        capabilities = {}
        for key in dict.fromkeys(key for note in capability_notes for key in note):
            values = [note[key] for note in capability_notes if key in note]
            if (len(values) == len(capability_notes)
                    and all(value == values[0] for value in values[1:])):
                capabilities[key] = values[0]
            elif key in _CAPABILITY_RECORD_KEYS:
                capabilities[key] = None
    return run_artifacts.ShardStatements(
        seed_policy=seed_policy, dtype=dtype, capabilities=capabilities,
        software=_shard_software(stamps, configs))


def _prove_one_panel_rule(name: str, manifest, stamps: list[dict],
                          shard_records: list[list[dict]], root) -> None:
    """Refuse a panel merge whose shards played their turns under two routing
    rules (issue #15): some written by an engine that passed a thinking
    seat's reasoning on (their turn records carry no ``reasoningEffort``),
    some by one that passes on only the answer — for a panel the change
    actually touches (``multi_agent.panel_rule_changes``). A panel it does
    not touch plays the same under both, and merges."""
    if manifest.study_kind != "multiAgent":
        return
    from . import multi_agent
    old, new = [], []
    for stamp, records in zip(stamps, shard_records):
        if not records:
            continue
        index = int(stamp["shardIndex"])
        (new if all("reasoningEffort" in r for r in records) else old).append(index)
    # All shards under one rule is one rule, whichever it is: only a mix is
    # refused.
    if not old or not new:
        return
    changes = multi_agent.submission_panel_rule_changes(manifest, "run", root)
    if changes == []:
        return
    under = ("; ".join(multi_agent.rule_change_clauses(changes, past=True))
             if changes is not None else
             "rules this engine cannot check, because the panel or one of its "
             "agent files could not be read here")
    raise ShardMergeRefusal(
        f"shard merge refused: shard(s) {', '.join(str(i) for i in old)} of "
        f"'{name}' were played by an earlier engine, under which {under}, and "
        "this engine plays the panel differently — merging would mix two "
        "routing rules in one run; the shard partials are untouched",
        gate=MANIFEST_EPOCH,
        repair=(f"steerlab-server study submit {name} --verb run --executor "
                f"slurm --parallel {len(stamps)}  (a fresh fan-out on one "
                "engine release; do not merge these partials)"))


def _prove_one_prompt_reading(name: str, stamps: list[dict]) -> None:
    """Refuse a merge whose shards read the study's prompts differently.

    Chunked and single-pass readings do not give token-identical texts, so a
    fan-out that straddled a change of reading (an engine update, a changed
    submission plan, a different STEERLAB_PREFILL_CHUNK) would merge two
    readings into one run with nothing in the records to tell them apart.
    The comparison is of effective behaviour, as on resume: shards whose
    rules differ in text or source but read every prompt the same way
    merge. Every shard of one fan-out renders the same prompts (the
    experiment hash matched), so any shard's longest prompt settles it
    where the longest prompt can (``prompt_reading.agree_on_longest``).

    A shard made before 0.9.20 is read by that release's rule for its
    device; one that names no device could have read on MPS or CPU, and
    must agree with the others either way. Shards that all predate the
    record and name no device were made by one engine and are not compared.
    Panels are compared by their rules alone, since their turn prompts
    grow while they run."""
    from . import prompt_reading
    found = [(int(stamp["shardIndex"]),
              *prompt_reading.run_directory_reading(stamp["_dir"]))
             for stamp in stamps]
    longest = next((entry.get("longestPromptTokens") for _, _, entry, _ in found
                    if isinstance(entry, dict)
                    and isinstance(entry.get("longestPromptTokens"), int)), None)

    def refuse(first, other, cause):
        def said(index, reading, note):
            text = (f"shard {index} reads them as {reading.describe()}"
                    if reading is not None else
                    f"shard {index} does not show how it read them")
            return text + (f" ({note})" if note else "")
        raise ShardMergeRefusal(
            "shard merge refused: the shards read the study's prompts "
            f"differently: {said(*first)}, but {said(*other)}, {cause}. "
            "Chunked and single-pass readings do not give token-identical "
            "texts, and merging would mix two prompt readings in one run; the "
            "shard partials are untouched",
            gate=MANIFEST_EPOCH,
            repair=(f"steerlab-server study submit {name} --verb run --executor "
                    f"slurm --parallel {len(stamps)}  (a fresh fan-out that "
                    "reads every prompt one way; do not merge these partials)"))

    unreadable = [(i, r, note) for i, r, entry, note in found
                  if r is None and entry is not None]
    stated = [(i, r, note) for i, r, entry, note in found if r is not None]
    unknown = [(i, None, note) for i, r, entry, note in found
               if r is None and entry is None]
    if unreadable:
        first = stated[0] if stated else unknown[0] if unknown else unreadable[0]
        if first is unreadable[0] and len(unreadable) > 1:
            first = unreadable[1]
        refuse(first, unreadable[0], "and its record cannot be read")
    if not stated:
        return
    first = stated[0]
    for other in stated[1:]:
        agree = prompt_reading.agree_on_longest(first[1], other[1], longest)
        if not agree:
            refuse(first, other,
                   "so its longest prompt would be read differently"
                   if agree is False else
                   "and nothing the shards record shows that every prompt was "
                   "read the same way")
    for other in unknown:
        for candidate in (prompt_reading.historic_reading("mps"),
                          prompt_reading.historic_reading("cpu")):
            if not prompt_reading.agree_on_longest(first[1], candidate, longest):
                refuse(first, other,
                       "and a shard that does not show its reading cannot be "
                       "shown to have read every prompt the same way")


def _prove_one_readout_reading(name: str, manifest, stamps: list[dict]) -> None:
    """Refuse a merge whose shards read their answer-token readouts'
    prompts differently (issue #8).

    A shard whose record carries ``prompt_reading.READOUTS_KEY`` read its
    readouts by its own rule; any other shard (no record, or a record
    without the key) read them in a single pass at every length, as every
    engine before the key did. The comparison is the one generation's guard
    makes (:func:`_prove_one_prompt_reading`), of effective behaviour on the
    study's longest prompt: shards that differ only where no prompt reaches
    merge. Only a study that declares an answer-token instrument has
    readouts to compare. Runs after the generation guard, which has already
    refused a record that cannot be read."""
    from . import execution_plan, prompt_reading
    if not execution_plan.resolve(manifest.outcome_instruments).scores_directly:
        return
    entries = [prompt_reading.run_directory_reading(stamp["_dir"])[1]
               for stamp in stamps]
    found = [(int(stamp["shardIndex"]),
              prompt_reading.recorded_readout_reading(stamp["_dir"]),
              prompt_reading.readouts_follow_rule(entry))
             for stamp, entry in zip(stamps, entries)]
    # Every shard of one fan-out renders the same prompts (the experiment
    # hash matched), so any shard's longest prompt settles it.
    longest = next((entry["longestPromptTokens"] for entry in entries
                    if isinstance(entry, dict)
                    and isinstance(entry.get("longestPromptTokens"), int)),
                   None)

    def said(index, reading, follows):
        if reading is None:
            return (f"shard {index} records that its answer-token readouts "
                    "follow a prompt reading it cannot state")
        if not follows:
            return (f"shard {index} read its answer-token readouts in a single "
                    "pass at every length (an engine from before readouts "
                    "followed the prompt reading)")
        return (f"shard {index} read its answer-token readouts as "
                f"{reading.describe()}")

    first = found[0]
    for other in found[1:]:
        if first[1] is None or other[1] is None:
            agree = None
        else:
            agree = prompt_reading.agree_on_longest(first[1], other[1], longest)
        if agree:
            continue
        cause = ("so its longest prompt was read out differently"
                 if agree is False else
                 "and nothing the shards record shows that every prompt was "
                 "read out the same way")
        raise ShardMergeRefusal(
            "shard merge refused: the shards read their answer-token readouts' "
            f"prompts differently: {said(*first)}, but {said(*other)}, "
            f"{cause}. Chunked and single-pass readings do not give "
            "identical numbers, and merging would mix two readings in one "
            "run's readouts; the shard partials are untouched",
            gate=MANIFEST_EPOCH,
            repair=(f"steerlab-server study submit {name} --verb run --executor "
                    f"slurm --parallel {len(stamps)}  (a fresh fan-out on one "
                    "engine release, which reads every readout one way; do "
                    "not merge these partials)"))


def _prove_shards(name: str, shard_dirs: list[str], *, root: str,
                  accept_mixed_environment=False,
                  job_id: str | None = None) -> _ProvenShards:
    """Every refusal a merge can make, and none of its writes."""
    stamps: list[dict] = []
    for directory in shard_dirs:
        stamp = read_shard_stamp(directory)
        if stamp is None:
            raise ShardMergeError(
                f"shard merge refused: {directory} has no readable "
                f"{SHARD_FILENAME} — not a shard partial")
        stamp["_dir"] = directory
        stamps.append(stamp)
    stamps.sort(key=lambda s: int(s.get("shardIndex", -1)))
    count = len(stamps)
    indices = [int(s.get("shardIndex", -1)) for s in stamps]
    counts = {int(s.get("shardCount", 0)) for s in stamps}
    if counts != {count} or indices != list(range(count)):
        raise ShardMergeError(
            "shard merge refused: shard set is not exactly indices "
            f"0..{count - 1} of a {count}-shard run (have indices {indices}, "
            f"declared counts {sorted(counts)}) — a shard is missing, "
            "duplicated, or from a different fan-out")
    totals = {int(s.get("totalRecords", -1)) for s in stamps}
    hashes = {str(s.get("experimentHash", "")) for s in stamps}
    if len(totals) != 1 or len(hashes) != 1:
        raise ShardMergeError(
            "shard merge refused: shard partials disagree on the run's "
            "record count or experiment hash — they are not shards of the "
            "same run")
    experiment_hash = hashes.pop()

    incomplete = [s for s in stamps if not resume_mod.is_complete(s["_dir"])]
    if incomplete:
        first = incomplete[0]
        raise ShardMergeError(
            f"shard merge refused: shard {first['shardIndex']} "
            f"({first['_dir']}) is not complete — a shard may have failed "
            "or been cancelled; resume the incomplete shard and the merge "
            "will re-run")

    # Parse every partial, prove completeness, and collect the byte streams.
    shard_blobs: list[bytes] = []
    shard_records: list[list[dict]] = []
    key_owner: dict[tuple, int] = {}
    error_conditions: set[str] = set()
    generated_conditions: set[str] = set()
    for stamp in stamps:
        path = os.path.join(stamp["_dir"], "generations.jsonl")
        try:
            with open(path, "rb") as handle:
                blob = handle.read()
        except OSError as exc:
            raise ShardMergeError(
                f"shard merge refused: shard {stamp['shardIndex']} has no "
                f"readable generations.jsonl ({exc})") from exc
        records = _parse_records(
            blob, where=f"shard {stamp['shardIndex']} generations.jsonl")
        shard_blobs.append(blob)
        shard_records.append(records)
        for record in records:
            key = resume_mod.record_key(record)
            if key[-1] == resume_mod.KIND_ERROR:
                error_conditions.add(str(record.get("condition")))
                continue
            generated_conditions.add(str(record.get("condition")))
            if key in key_owner:
                raise ShardMergeError(
                    "shard merge refused: record cell "
                    f"{_describe_key(key)} appears in shard "
                    f"{key_owner[key]} AND shard {stamp['shardIndex']} — "
                    "duplicated cells; the partials are inconsistent")
            key_owner[key] = int(stamp["shardIndex"])

    inconsistent = error_conditions & generated_conditions
    if inconsistent:
        raise ShardMergeError(
            "shard merge refused: condition(s) "
            f"{sorted(inconsistent)} carry BOTH an error record and "
            "generated records across shards — the shards did not agree on "
            "whether the condition ran; re-run the fan-out")

    missing: list[tuple] = []
    unexpected: list[tuple] = []
    for stamp in stamps:
        expected = [_key_from_list(raw)
                    for raw in (stamp.get("expectedKeys") or [])]
        expected_set = set(expected)
        actual = {key for key, owner in key_owner.items()
                  if owner == int(stamp["shardIndex"])}
        missing.extend(
            key for key in expected
            if key not in actual and key[0] not in error_conditions)
        unexpected.extend(sorted(actual - expected_set))
    if missing:
        # Every shard already passed the is_complete gate above, so "resume
        # the incomplete shard" would be impossible advice here — a key that
        # is expected but absent from COMPLETE partials means the fan-out
        # plan and the executor disagreed about what the run emits (the
        # 2026-08-04 case: a scope-blind plan expecting instrument readouts
        # the executor rightly declined). Deterministic fan-out means an
        # unchanged resubmit reproduces this exactly.
        raise ShardMergeError(
            f"shard merge refused: {len(missing)} expected records are "
            f"missing (first: {_describe_key(missing[0])}) although every "
            "shard reports complete — the shard plan expected records the "
            "executor never emits (plan/executor disagreement, not a failed "
            "shard). Resubmitting the same bundle will fail identically; "
            "this needs a code fix or a changed study, not a retry")
    if unexpected:
        raise ShardMergeError(
            f"shard merge refused: {len(unexpected)} records were produced "
            "outside their shard's declared range (first: "
            f"{_describe_key(unexpected[0])}) — the partials are "
            "inconsistent")

    # Heavy imports only after the cheap refusals.
    from .manifest import Manifest

    manifest = Manifest.load(name, root)
    if manifest.content_hash() != experiment_hash:
        raise ShardMergeError(
            "shard merge refused: the live manifest hashes "
            f"{manifest.content_hash()[:12]}… but the shards ran under "
            f"{experiment_hash[:12]}… — the experiment drifted since the "
            "fan-out (epoch guard); the shard partials are untouched")
    _prove_one_seed_rule(name, manifest, stamps, shard_records)
    _prove_one_panel_rule(name, manifest, stamps, shard_records, root)
    _prove_one_prompt_reading(name, stamps)
    _prove_one_readout_reading(name, manifest, stamps)
    statements = _prove_one_execution_stamp(name, manifest, stamps, shard_records)
    parser_stamp = _prove_one_parser_stamp(name, stamps)
    trace_paths = _prove_one_trace(stamps, shard_records)
    environment = _shard_environment(stamps, shard_records)

    merged_records = [record for records in shard_records
                      for record in records]

    # Battery: byte concatenation in shard order + a recomputed summary
    # equivalent to what a single job's in-run battery stamps.
    battery_blobs: list[bytes] = []
    battery_records: list[dict] = []
    battery_condition_owner: dict[str, int] = {}
    for stamp in stamps:
        path = os.path.join(stamp["_dir"], "battery.jsonl")
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as handle:
            blob = handle.read()
        records = _parse_records(
            blob, where=f"shard {stamp['shardIndex']} battery.jsonl")
        for record in records:
            condition = str(record.get("condition"))
            prior = battery_condition_owner.get(condition)
            if prior is not None and prior != int(stamp["shardIndex"]):
                raise ShardMergeError(
                    "shard merge refused: capability-battery condition "
                    f"'{condition}' was scored by shard {prior} AND shard "
                    f"{stamp['shardIndex']} — battery ownership must be "
                    "exactly one shard per condition")
            battery_condition_owner[condition] = int(stamp["shardIndex"])
        battery_blobs.append(blob)
        battery_records.extend(records)

    # The shared files and the transcript trees, read and not yet copied: a
    # merge that refuses over one refuses here. So does one whose pinned
    # taxonomy no longer matches its pin, which the derived files are scored
    # by (`_write_derived_artifacts`).
    _copy_invariant_artifacts(stamps, None)
    _prove_shard_subdirectories(stamps)
    from . import reasoning_style
    reasoning_style.load_pinned(manifest, root)
    # Last, after every refusal: the one thing an acceptance changes.
    import dataclasses
    statements = dataclasses.replace(statements, environment=_held_unless_accepted(
        name, environment, accepted=accept_mixed_environment, job_id=job_id))

    return _ProvenShards(
        stamps=stamps, count=count, experiment_hash=experiment_hash,
        shard_blobs=shard_blobs, merged_records=merged_records,
        battery_blobs=battery_blobs, battery_records=battery_records,
        manifest=manifest, statements=statements, parser_stamp=parser_stamp,
        trace_paths=trace_paths)


def _assemble(name: str, proven: _ProvenShards, into: str, *, root: str,
              shard_job_ids: list[str] | None, job_id: str | None,
              log) -> None:
    """Write a complete merged run into ``into`` (a staging directory that
    already carries the final basename). Order matters only in that the
    derived files come last; nothing outside ``into`` is touched.

    The run is its stamp (:func:`_write_stamp`) and everything else
    (:func:`_write_evidence`), and the completion of a half-written merge
    writes from the same two (:func:`complete_merged_run`): what a repair
    holds a directory to is what a merge writes, and no second list of it
    is kept."""
    _write_stamp(proven, into, job_id=job_id)
    _write_evidence(name, proven, into, root=root, shard_job_ids=shard_job_ids,
                    log=log)


def _write_stamp(proven: _ProvenShards, into: str, *, job_id: str | None) -> None:
    """The merged run's own statement of what it is: ``experiment.json``,
    ``experiment-hash.txt``, ``task.txt``, and ``config.json``."""
    from . import run_artifacts

    # Canonical per-run stamps, written ONCE by the merge (config.json is the
    # closed schema-2 contract — no new keys; what the shards stated is
    # carried in its fields and notes). `job_id` is the PARENT job's record id, passed explicitly: the
    # merge runs on the controller, whose own SLURM_JOB_ID env would
    # otherwise be stamped — one stale allocation id repeated across every
    # run the same controller incarnation merged (observed 2026-08-06). The
    # per-shard Slurm ids live in report.json's `sharded` block.
    from . import prompt_reading
    from .manifest import inert_machinery_note
    inert_note = inert_machinery_note(proven.manifest.raw)
    notes: dict = {}
    if inert_note is not None:
        notes["inertConceptMachinery"] = inert_note
    # The prompt reading every shard read by (``_prove_one_prompt_reading``
    # proved they agree), as shard 0 recorded it; nothing when the shards
    # were made before runs recorded it.
    _reading, reading_entry, _note = prompt_reading.run_directory_reading(
        proven.stamps[0]["_dir"])
    if reading_entry is not None:
        notes[prompt_reading.RECORD_KEY] = reading_entry
    # The seed policy, the model's precision, and its chat-template
    # capabilities, as the shards stated them
    # (``_prove_one_execution_stamp``): the workspace is not asked again.
    run_artifacts.write_config_snapshot(proven.manifest, into, "run", job_id=job_id,
                                 notes=notes or None, carried=proven.statements)


def _write_evidence(name: str, proven: _ProvenShards, into: str, *, root: str,
                    shard_job_ids: list[str] | None, log,
                    in_place: frozenset = frozenset()) -> None:
    """Everything a merged run holds besides its stamp, built from the shard
    partials alone: the one list a merge and a repair both write from.

    ``in_place`` names record streams a repair has already proved, byte for
    byte, in the directory it is finishing; they are not written again."""
    # Deterministic shared artifacts (vectors, …): identical across shards
    # by the determinism claim — verified byte-for-byte (`_prove_shards` has
    # refused a mismatch already, as a real cross-shard nondeterminism
    # signal), then copied once from shard 0.
    _copy_invariant_artifacts(proven.stamps, into)
    # Per-transcript SUBDIRECTORIES (a panel's <condition>/replicate-N trees).
    # `_copy_invariant_artifacts` walks only files, so before this every
    # sharded panel merge produced a run directory with a complete
    # generations.jsonl and NO transcript layer at all — the whole
    # human-readable half of a panel silently absent, with nothing in any log
    # saying so (2026-08-20 ledger). Shards own disjoint transcripts, so
    # these are collected from EVERY partial, not just shard 0.
    copied = _copy_shard_subdirectories(proven.stamps, into)
    if copied:
        log(f"shard merge: carried {copied} transcript file(s) from the "
            "shard partials into the merged run")

    if "generations.jsonl" not in in_place:
        with open(os.path.join(into, "generations.jsonl"), "wb") as handle:
            for blob in proven.shard_blobs:
                handle.write(blob)
    if proven.trace_paths and _TRACE_FILENAME not in in_place:
        _write_trace(proven.trace_paths, into)
    from . import device_memory
    device_memory.merge_shards([stamp["_dir"] for stamp in proven.stamps], into)
    if proven.battery_blobs and "battery.jsonl" not in in_place:
        with open(os.path.join(into, "battery.jsonl"), "wb") as handle:
            for blob in proven.battery_blobs:
                handle.write(blob)
    _write_derived_artifacts(name, proven, into, root=root,
                             sharded_block=proven.sharded_block(shard_job_ids))


class _StatedParser:
    """The parser stamp a finished run recorded, in the shape
    ``run_reporting.write_report`` stamps one from. It can parse nothing."""

    def __init__(self, stamp: dict):
        self._stamp = dict(stamp)

    def provenance(self) -> dict:
        return dict(self._stamp)


def _write_derived_artifacts(name: str, proven: _ProvenShards, into: str, *,
                             root: str, sharded_block: dict) -> None:
    """Everything a merged run derives from its records — metrics, summaries,
    the panel voice lint, and last of all ``report.json`` — through the SAME
    writers the single-job path uses. The last part of
    :func:`_write_evidence`, which the merge and the in-place completion of a
    half-written merge both write from."""
    from . import reasoning_style, run_reporting

    style = reasoning_style.load_pinned(proven.manifest, root)
    # The parser the shards parsed with, as their own reports name it. The
    # merge parses nothing and reads no registry (`_prove_one_parser_stamp`).
    numeric_parser = (_StatedParser(proven.parser_stamp)
                      if proven.parser_stamp is not None else None)
    battery_summary = (
        _battery_summary(proven.battery_records) if proven.battery_records
        else None)
    run_reporting.write_metrics_csv(proven.merged_records, into, style=style)
    run_reporting.write_summaries_csv(proven.merged_records, into)
    # Panel voice lint over the WHOLE matrix. Each shard rolled up only its own
    # transcripts; the per (speaker × condition) rate is only meaningful once
    # every transcript is in hand. Empty (no file) for non-panel runs.
    lint_rows = voice_lint.csv_rows(proven.merged_records)
    if lint_rows:
        voice_lint.write_csv(
            os.path.join(into, voice_lint.VOICE_LINT_FILENAME), lint_rows)
    run_reporting.write_report(name, proven.manifest, proven.merged_records, into,
                        battery=battery_summary, style=style,
                        numeric_parser=numeric_parser,
                        sharded=sharded_block)


def _staging_path_for(merged_dir: str) -> str:
    """``runs/.merge-staging/<basename of merged_dir>``."""
    normalized = os.path.normpath(merged_dir)
    return os.path.join(os.path.dirname(normalized), MERGE_STAGING_DIRNAME,
                        os.path.basename(normalized))


def _rmdir_if_empty(path: str) -> bool:
    """``rmdir(2)``: removes an EMPTY directory and refuses anything else —
    the one deletion this module performs against ``runs/`` itself, and one
    that by construction can never take a record with it."""
    try:
        os.rmdir(path)
    except OSError:
        return False
    return True


def _verify_stream(path: str, expected: bytes, *, what: str, merged_dir: str,
                   required: bool) -> None:
    try:
        with open(path, "rb") as handle:
            actual = handle.read()
    except FileNotFoundError:
        if required:
            raise NothingToComplete(
                f"merge completion refused: {merged_dir} has no {what} — "
                "there is nothing to complete; assemble a fresh merge instead")
        return
    if actual != expected:
        raise ShardMergeError(
            f"merge completion refused: {merged_dir}/{what} is not the byte "
            f"concatenation of the shard partials ({len(actual)} B on disk vs "
            f"{len(expected)} B rebuilt) — the stream is torn or foreign, and "
            "completing it would certify records the shards never produced; "
            "the shard partials are intact")


def _same_bytes(left: str, right: str) -> bool:
    """Whether two files hold the same bytes, read a piece at a time: a
    panel's transcripts and a study's weights are not held whole."""
    if os.path.getsize(left) != os.path.getsize(right):
        return False
    with open(left, "rb") as a, open(right, "rb") as b:
        while True:
            one, other = a.read(1024 * 1024), b.read(1024 * 1024)
            if one != other:
                return False
            if not one:
                return True


def _add_never_replace(source: str, target: str) -> bool:
    """Move ``source`` to ``target`` without ever replacing an existing file.
    Returns whether the file was added: False means a file is already at
    ``target``, which is left exactly as it is, and which the caller must
    not take for its own (it compares it).

    ``link(2)`` fails with EEXIST where ``rename(2)`` would silently
    replace, and commits bytes that are already on the disk. On a filesystem
    that refuses hard links the name is created with ``O_EXCL``, which fails
    the same way, and the bytes are copied into it and flushed to the disk.
    Neither path can replace a file, whenever it appears. (The fallback was
    an existence check and then a rename: a file that arrived between the
    two was replaced. A rename that refuses to replace is not to be had
    everywhere, and not on the cluster filesystem this runs on; external
    review 2026-12-18, R4.)

    The residual on the ``O_EXCL`` path, the same as its twin's in
    ``bundles._commit_no_replace``: the name is visible, empty and then
    partial, for as long as the copy takes. A copy that fails takes the name
    back out. One whose process is killed leaves a short file, which the
    next repair refuses as not being what the shards rebuild: the run is
    then not marked finished, and is never marked finished over it.

    That holds for the report too, which is the file that marks a run
    finished, only because no caller takes a report on its presence where a
    repair may have been writing it: a merge holds a directory with a
    report to the shards before adopting it, and a repair is on the split
    run's record before it can write one (``api.jobs``; external review
    2026-12-18, C3). ``resume.is_complete`` alone says a name is there."""
    try:
        os.link(source, target)
    except FileExistsError:
        return False
    except OSError:
        try:
            descriptor = os.open(
                target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            return False
        landed = False
        try:
            try:
                landing = os.fdopen(descriptor, "wb")
            except BaseException:
                os.close(descriptor)
                raise
            with landing, open(source, "rb") as staged:
                shutil.copyfileobj(staged, landing, 1024 * 1024)
                landing.flush()
                os.fsync(landing.fileno())
            landed = True
        finally:
            if not landed:
                try:
                    os.remove(target)
                except OSError:
                    pass
    os.unlink(source)
    return True


#: The same step, for a caller outside this module that publishes a file
#: beside a run's own (a corrected evidence archive; ``api.jobs``).
add_never_replace = _add_never_replace


def _describe_key(key: tuple) -> str:
    condition, _prompt_index, prompt_id, sample_index, kind = key
    parts = [f"condition={condition}", f"promptID={prompt_id}"]
    if sample_index is not None:
        parts.append(f"sampleIndex={sample_index}")
    if kind != resume_mod.KIND_SAMPLED:
        parts.append(f"kind={kind}")
    return "(" + ", ".join(parts) + ")"


#: Sidecar fields that record WHEN or WHERE a vector was derived rather than
#: WHAT it is. Shards extract independently, seconds or minutes apart, so
#: these legitimately differ between them — comparing them made a wall-clock
#: reading look like cross-shard nondeterminism (external review round 3,
#: finding 1). Deliberately an explicit, minimal ALLOWLIST of things known
#: not to bear on the science: everything else still has to match exactly.
#: The snapshot a shard's model was read from joins it, since the weights are
#: held to one another by the tensors themselves: shards of one submitted run
#: that read two snapshots and derived the same tensors complete, and the
#: merged copy then names no snapshot (:func:`_without_disputed_snapshot`).
_SNAPSHOT_SIDECAR_FIELDS = ("resolvedRevision", "resolvedTokenizerRevision")
_VOLATILE_SIDECAR_FIELDS = frozenset({"extractionDate", *_SNAPSHOT_SIDECAR_FIELDS})


#: Keys that identify a JSON object as a VECTOR SIDECAR rather than some
#: other artifact that happens to be JSON. All are required fields of
#: `vector_store.SteeringVectorSidecar` (the Swift Codable keys match), so
#: this recognizes a sidecar without depending on the file's name.
_SIDECAR_SIGNATURE = frozenset({
    "modelID", "concept", "stimulusSetHash", "normsPerLayer", "extractionDate",
})


def _is_vector_sidecar(data: object) -> bool:
    """Whether a parsed artifact is a vector sidecar.

    The volatile-field exception is scoped to sidecars deliberately (external
    review round 4, finding 3): sidecars are the artifact shards legitimately
    derive at different wall-clock times. Some FUTURE JSON artifact with an
    `extractionDate` would otherwise inherit an exception nobody reasoned
    about, and a merge that tolerates a difference it should have refused is
    the failure mode this whole check exists to prevent.
    """
    return (isinstance(data, dict)
            and _SIDECAR_SIGNATURE.issubset(data.keys()))


def _comparable_json(payload: bytes) -> tuple[bool, object]:
    """``(is_sidecar, canonical_form)`` for a shared artifact.

    Returns ``(False, ...)`` for anything that is not a vector sidecar — a
    non-JSON artifact (above all the ``.safetensors`` weights, which are the
    thing this check exists to protect), a JSON array, or a JSON object of
    some other kind. Those keep strict byte equality.
    """
    try:
        data = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return False, None
    if not _is_vector_sidecar(data):
        return False, None
    return True, {k: v for k, v in data.items()
                  if k not in _VOLATILE_SIDECAR_FIELDS}


def _shared_artifacts_agree(payload: bytes, other: bytes) -> bool:
    """Whether two shards' copies of one shared artifact are the same
    ARTIFACT — byte-identical, or vector sidecars that differ only in fields
    recording when the derivation ran."""
    if payload == other:
        return True
    left_is_sidecar, left = _comparable_json(payload)
    right_is_sidecar, right = _comparable_json(other)
    return left_is_sidecar and right_is_sidecar and left == right


def _without_disputed_snapshot(payloads: list[bytes]) -> bytes | None:
    """The merged copy of a vector sidecar whose shards do not all record the
    same loaded snapshot: the first one's, without that record, which then
    reads as "not recorded". None where they agree, or for any other file."""
    cards = [_comparable_json(payload)[0] and json.loads(payload) for payload in payloads]
    if not all(cards) or all(
            card.get(key) == cards[0].get(key)
            for card in cards for key in _SNAPSHOT_SIDECAR_FIELDS):
        return None
    kept = {k: v for k, v in cards[0].items() if k not in _SNAPSHOT_SIDECAR_FIELDS}
    return json.dumps(kept, indent=2, sort_keys=True).encode("utf-8")


def _differing_json_fields(payload: bytes, other: bytes) -> str | None:
    """Comma-joined ``field (value vs value)`` detail for two JSON objects,
    or None when either side is not a JSON object (weights and other binary
    artifacts have no fields to name).

    Exists so the substrate.json refusal can NAME what differs — a merge
    refused because shard 1 ran on a different GPU should say ``gpu (NVIDIA
    A100… vs NVIDIA H100…)``, not leave the researcher diffing files to
    learn whether the nondeterminism is in the science or in the scheduler's
    node placement."""
    try:
        left = json.loads(payload.decode("utf-8"))
        right = json.loads(other.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(left, dict) or not isinstance(right, dict):
        return None

    def _show(value) -> str:
        text = json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False)
        return text if len(text) <= 40 else text[:36] + "…"

    diffs = [f"{key} ({_show(left.get(key))} vs {_show(right.get(key))})"
             for key in sorted(set(left) | set(right))
             if left.get(key) != right.get(key)]
    return ", ".join(diffs) if diffs else None


def _file_bytes(path: str) -> bytes | None:
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as handle:
        return handle.read()


def _merged_advisories(stamps: list[dict],
                       payloads: list[bytes | None]) -> bytes | None:
    """The merged run's ``advisories.txt`` when its shards did not all
    write one: each distinct line any shard wrote, once, in the order first
    written, a line not every shard wrote marked with whose it is.

    An advisory is a note to the reader and no input of the run, and shards
    write different ones for sound reasons: the advisory of the libraries a
    shard loaded names their versions, a panel shard that was continued
    writes its own again, and one shard alone may find a transcript
    incomplete. A finished run used to be refused over that, or lost a note
    only a later shard wrote. None when every shard wrote the same bytes, or
    a copy cannot be read as text (the ordinary rule then refuses)."""
    if all(payload == payloads[0] for payload in payloads):
        return None
    wrote: dict[str, list[int]] = {}
    try:
        for stamp, payload in zip(stamps, payloads):
            for line in (payload or b"").decode("utf-8").splitlines():
                shards = wrote.setdefault(line, [])
                if int(stamp["shardIndex"]) not in shards:
                    shards.append(int(stamp["shardIndex"]))
    except UnicodeDecodeError:
        return None
    lines = []
    for line, shards in wrote.items():
        if len(shards) == len(stamps):
            lines.append(line)
        else:
            whose = ("shard" if len(shards) == 1 else "shards") + " " + ", ".join(
                str(shard) for shard in shards)
            lines.append(f"[{whose} only] {line}")
    return "".join(line + "\n" for line in lines).encode("utf-8")


def _copy_invariant_artifacts(stamps: list[dict], merged_dir: str | None) -> None:
    """Hold the shards' shared files to one another, then copy each once.
    With ``merged_dir`` None nothing is written: the refusals alone, which
    :func:`_prove_shards` makes before it asks for anything.

    The shared files are every shard's, not shard 0's: a file one shard
    holds and another lacks is refused whichever shard lacks it. (Read from
    shard 0's listing alone, weights that only a later shard held were never
    looked for, and the run was merged without them.)

    Two files are not held to one another byte for byte. ``substrate.json``
    may differ in where the shards ran (:func:`_merged_substrate`).
    ``advisories.txt`` is notes to the reader and no input of the run, and
    shards write different ones for sound reasons (:func:`_merged_advisories`)."""
    def write(entry: str, payload: bytes) -> None:
        if merged_dir is not None:
            with open(os.path.join(merged_dir, entry), "wb") as handle:
                handle.write(payload)

    def shared(directory: str) -> list[str]:
        # A dotfile or a ``.tmp`` is what a file system or a stopped rewrite
        # left behind (``.nfs…``, a side stream's ``.tmp``), and no input of
        # the run: it is neither held to the other shards nor copied.
        return [entry for entry in os.listdir(directory)
                if entry not in _PER_SHARD_FILES
                and not entry.startswith(".") and not entry.endswith(".tmp")
                and not evidence_archives.is_archive_file(entry)
                and os.path.isfile(os.path.join(directory, entry))]

    written: set[str] = set()
    for entry, merge in (("substrate.json", _merged_substrate),
                         ("advisories.txt", _merged_advisories)):
        payloads = [_file_bytes(os.path.join(stamp["_dir"], entry))
                    for stamp in stamps]
        if all(payload is None for payload in payloads):
            continue
        one = merge(stamps, payloads)
        if one is not None:
            write(entry, one)
            written.add(entry)
    for entry in sorted({entry for stamp in stamps
                         for entry in shared(stamp["_dir"])} - written):
        holders = [stamp for stamp in stamps
                   if os.path.isfile(os.path.join(stamp["_dir"], entry))]
        for stamp in stamps:
            if stamp not in holders:
                raise ShardMergeError(
                    f"shard merge refused: shard {stamp['shardIndex']} lacks "
                    f"the shared artifact '{entry}' that shard "
                    f"{holders[0]['shardIndex']} produced — "
                    "the shards did not derive identical run inputs")
        source = os.path.join(stamps[0]["_dir"], entry)
        with open(source, "rb") as handle:
            payload = handle.read()
        copies = [payload]
        for stamp in stamps[1:]:
            with open(os.path.join(stamp["_dir"], entry), "rb") as other_handle:
                other_payload = other_handle.read()
            if entry.endswith(".json"):
                copies.append(other_payload)
            if not _shared_artifacts_agree(payload, other_payload):
                fields = _differing_json_fields(payload, other_payload)
                raise ShardMergeError(
                    f"shard merge refused: shared artifact '{entry}' "
                    f"differs between shard 0 and shard "
                    f"{stamp['shardIndex']}"
                    + (f" in {fields}" if fields else "")
                    + " — cross-shard nondeterminism; do not trust these "
                    "partials")
        undisputed = _without_disputed_snapshot(copies) if len(copies) > 1 else None
        if undisputed is not None:
            write(entry, undisputed)
        elif merged_dir is not None:
            shutil.copyfile(source, os.path.join(merged_dir, entry))


def _prove_shard_subdirectories(stamps: list[dict]) -> None:
    """The refusal :func:`_copy_shard_subdirectories` makes, and none of its
    writes: a path under a subdirectory that two shards both hold must hold
    the same bytes in each. Only such paths are read; a panel's shards own
    disjoint transcripts, so in the ordinary case nothing is."""
    owners: dict[str, list[tuple[int, str]]] = {}
    for stamp in stamps:
        source_root = stamp["_dir"]
        for entry in sorted(os.listdir(source_root)):
            source = os.path.join(source_root, entry)
            if not os.path.isdir(source):
                continue
            for dirpath, _dirs, filenames in os.walk(source):
                for filename in sorted(filenames):
                    path = os.path.join(dirpath, filename)
                    owners.setdefault(os.path.relpath(path, source_root), []).append(
                        (int(stamp["shardIndex"]), path))
    for relative, held in sorted(owners.items()):
        if len(held) < 2:
            continue
        first_index, first_path = held[0]
        digest = _sha256_file(first_path)
        for index, path in held[1:]:
            if _sha256_file(path) != digest:
                raise ShardMergeError(
                    f"shard merge refused: '{relative}' was produced "
                    f"by shard {first_index} AND shard {index} with "
                    "different contents — the partials disagree about a "
                    "transcript that exactly one shard should own")


def _copy_shard_subdirectories(stamps: list[dict], merged_dir: str) -> int:
    """Carry every shard partial's SUBDIRECTORY tree into the merged run.

    A panel shards over transcripts, and a transcript's artifacts
    (``turns.jsonl``, ``report.json``, ``transcript.md``) live in
    ``<condition>/replicate-N/``. Shards own disjoint transcripts, so the
    union across partials is exactly the merged run's transcript layer — no
    shard is authoritative for it the way shard 0 is for the invariant files
    above, which is why this is a separate pass.

    Same honesty rule as :func:`_copy_invariant_artifacts`: two shards
    claiming the SAME relative path must agree byte for byte, or the merge
    refuses rather than picking a winner. Returns the number of files copied.
    """
    copied = 0
    # Digests, not payloads: a panel's transcripts are the bulkiest thing in a
    # run directory and the merge has no reason to hold them all at once.
    written: dict[str, tuple[int, str]] = {}
    for stamp in stamps:
        source_root = stamp["_dir"]
        for entry in sorted(os.listdir(source_root)):
            source = os.path.join(source_root, entry)
            if not os.path.isdir(source):
                continue
            for dirpath, _dirs, filenames in os.walk(source):
                for filename in sorted(filenames):
                    path = os.path.join(dirpath, filename)
                    relative = os.path.relpath(path, source_root)
                    digest = _sha256_file(path)
                    prior = written.get(relative)
                    if prior is not None:
                        if prior[1] == digest:
                            continue
                        raise ShardMergeError(
                            f"shard merge refused: '{relative}' was produced "
                            f"by shard {prior[0]} AND shard "
                            f"{stamp['shardIndex']} with different contents "
                            "— the partials disagree about a transcript that "
                            "exactly one shard should own")
                    destination = os.path.join(merged_dir, relative)
                    os.makedirs(os.path.dirname(destination), exist_ok=True)
                    shutil.copyfile(path, destination)
                    written[relative] = (int(stamp["shardIndex"]), digest)
                    copied += 1
    return copied


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _battery_summary(records: list[dict]) -> dict:
    """Recompute the per-condition capability-battery summary from merged
    battery records — the same three cross-engine keys the in-run battery
    stamps ({"accuracy", "itemCount", "batteryHash"})."""
    by_condition: dict[str, list[dict]] = {}
    for record in records:
        by_condition.setdefault(str(record.get("condition")), []).append(record)
    return {
        condition: {
            "accuracy": (sum(1 for r in items if r.get("correct"))
                         / len(items)) if items else 0.0,
            "itemCount": len(items),
            "batteryHash": next((r.get("batteryHash") for r in items
                                 if r.get("batteryHash")), None),
        }
        for condition, items in sorted(by_condition.items())
    }


# --- pipeline continuation seeding ---------------------------------------------

def reserve_pipeline_directory(name: str, root: str) -> str:
    """Reserve the name of a pipeline run directory (an empty directory, by
    the same ``mkdir(2)`` exclusivity every run relies on) for
    :func:`seed_pipeline_directory` to fill. The controller records the name
    on the split run's job between the two, so one that stops in between
    comes back to this directory and makes no second one."""
    from . import paths
    return paths.make_unique_run_directory(f"exp-{name}-pipeline", root)


def seed_pipeline_directory(name: str, root: str, merged_run_dir: str,
                            *, job_id: str | None = None,
                            log=None, into: str | None = None,
                            ) -> tuple[str, list[str]]:
    """Create a pipeline run directory whose ledger records the ``run`` stage
    as completed at the MERGED run, so the existing pipeline resume machinery
    (`tasks.pipeline` with a resume pointer) executes only the remaining
    stages (evaluate/analyze) — the merged run flows into the normal
    continuation exactly as a single-job pipeline's own run stage would.

    ``into`` is a directory reserved earlier
    (:func:`reserve_pipeline_directory`): it is filled when it has no ledger
    yet, and adopted as it is when it has one whose run stage is this merged
    run. One that was seeded for something else refuses.

    Returns ``(pipeline_dir, remaining_stages)``. When no stages remain the
    ledger is stamped ``disposition: "completed"`` and the caller needs no
    continuation job."""
    _log = log or (lambda *_: None)
    from . import pipeline_spec, run_artifacts, pipeline_ledger
    from .manifest import Manifest
    manifest = Manifest.load(name, root)
    raw_block = manifest.raw.get("pipeline")
    if raw_block is None:
        raise ShardMergeError(
            f"experiment '{name}' declares no pipeline block — cannot seed "
            "a pipeline continuation")
    spec = pipeline_spec.resolve_pipeline(raw_block)
    if not spec.stages or spec.stages[0] != "run":
        raise ShardMergeError(
            "pipeline continuation requires a chain whose FIRST stage is "
            f"'run' (declared: {', '.join(spec.stages)})")
    remaining = list(spec.stages[1:])
    pipeline_dir = into or reserve_pipeline_directory(name, root)
    ledger_path = pipeline_ledger.pipeline_ledger_path(pipeline_dir)
    if os.path.exists(ledger_path):
        # Seeded already, by a controller that stopped before it went on.
        seeded = _read_json_object(ledger_path) or {}
        run_stage = (seeded.get("stageResults") or {}).get("run")
        run_stage = run_stage if isinstance(run_stage, dict) else {}
        stored = pipeline_ledger.resolve_reference(
            run_stage.get("runDirectory"), pipeline_dir)
        if (seeded.get("experiment") != name
                or run_stage.get("status") != "completed"
                or not isinstance(stored, str)
                or os.path.realpath(stored) != os.path.realpath(merged_run_dir)):
            raise ShardMergeError(
                f"pipeline directory {pipeline_dir} was seeded for another "
                f"run than {merged_run_dir}; it is left as it is, and no "
                "continuation is submitted over it")
        _log(f"pipeline continuation already seeded → {pipeline_dir} "
             f"(run stage adopted from {merged_run_dir})")
        return pipeline_dir, remaining
    # Explicit job id for the same reason as the shard merge: this directory
    # is created on the controller, not inside the job that will run the
    # remaining stages, so the env fallback would stamp the controller's
    # own allocation id. A reserved directory with no ledger is not yet a
    # pipeline anyone reads: a stamp a stopped controller left in it is
    # written again whole. ``config.json`` is never rewritten where it
    # exists, so one left there (possibly cut short) is removed first.
    if into is not None:
        try:
            os.unlink(os.path.join(pipeline_dir, "config.json"))
        except FileNotFoundError:
            pass
    run_artifacts.write_config_snapshot(manifest, pipeline_dir, "pipeline",
                                 job_id=job_id)
    ledger = {
        "schema": pipeline_ledger.PIPELINE_LEDGER_SCHEMA,
        "experiment": name,
        "experimentHash": manifest.content_hash(),
        "manifestStatus": manifest.status,
        "stages": list(spec.stages),
        "stageResults": {
            "run": {"status": "completed", "runDirectory": merged_run_dir},
        },
        "disposition": ("completed" if not remaining else None),
    }
    pipeline_ledger.write_pipeline_ledger(pipeline_dir, ledger)
    _log(f"pipeline continuation seeded → {pipeline_dir} "
         f"(run stage adopted from {merged_run_dir}; remaining: "
         + (", ".join(remaining) if remaining else "none") + ")")
    return pipeline_dir, remaining
