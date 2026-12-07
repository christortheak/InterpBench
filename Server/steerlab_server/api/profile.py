"""Deployment profiles and capability reporting for the server.

The server can run as a tiny local developer process, a lab workstation service,
or an allocation-scoped cluster worker. This module keeps those facts explicit
so clients do not infer capabilities from failed requests.
"""

from __future__ import annotations

import os
import platform
import shlex
import shutil
import sys
from dataclasses import asdict, dataclass
from typing import Any

from .. import __version__, build_identity

# Capture while the controller loads, before a later code push changes disk.
RUNNING_ENGINE_VERSION = build_identity.engine_version()


_VALID_PROFILES = {"local", "workstation", "cluster"}
_VALID_TOPOLOGIES = {"local", "ood", "tunnel", "batch"}
_VALID_AUTH = {"none", "token", "external"}
_VALID_EXECUTORS = {"local", "slurm"}
_VALID_ROLES = {"controller", "gpu-session", "workstation"}


def server_role(profile: "ServerProfile | None" = None) -> str:
    """The single authority on a server's DUTIES (GPU-SESSION-PLAN §2.2):

    - ``controller``  — owns the job database, session lifecycle, and all
      Slurm verbs; refuses resident model loads (GPU work is always a child
      job, interactive chat goes through a GPU session it proxies to).
    - ``gpu-session`` — the session worker: resident models allowed; refuses
      session creation (no recursion) and study submission; runs NO job
      subsystem at all (single-writer rule, plan §2.4).
    - ``workstation`` — today's default local/LAN behavior, unchanged.

    ``STEERLAB_SERVER_ROLE`` wins when set. Otherwise the role is DERIVED
    from the legacy signals that always meant "submit daemon" — the
    ``STEERLAB_LAUNCH_TOPOLOGY=batch`` daemon-in-a-job topology, or the
    cluster submit-daemon combination (profile=cluster + executor=slurm) —
    so existing deployments and env files keep their behavior without a new
    variable (the old knobs survive as aliases, not as a second mechanism).
    """
    raw = os.environ.get("STEERLAB_SERVER_ROLE", "").strip().lower()
    if raw in _VALID_ROLES:
        return raw
    profile = profile or ServerProfile.from_env()
    if profile.launch_topology == "batch":
        return "controller"
    if profile.profile == "cluster" and profile.executor == "slurm":
        return "controller"
    return "workstation"


@dataclass(frozen=True)
class ServerProfile:
    profile: str
    launch_topology: str
    bind: str
    auth_mode: str
    executor: str
    max_loaded_models: int | None
    root: str
    metadata_root: str
    asset_root: str | None
    run_root: str | None
    archive_root: str | None
    node_cache_root: str | None
    transfer_method: str | None
    #: Site quota command (audit c46). Its output is displayed, never parsed.
    quota_command: str | None
    #: The site declares the metadata root must take POSIX record locks — the
    #: SQLite job DB's requirement (audit c43). ``validate_profile`` probes it.
    metadata_requires_local_filesystem: bool
    slurm_partition: str | None
    slurm_gres: str | None
    slurm_walltime: str | None
    slurm_memory: str | None
    maintenance_calendar_path: str | None
    #: Where this deployment keeps converted lens files, once each, under their
    #: SHA-256 (``jlens/lens_library.py``). ``None`` means it keeps none: a
    #: request must then carry its lens. See ``_lens_library_root``.
    lens_library_root: str | None = None

    @classmethod
    def from_env(cls) -> "ServerProfile":
        root = _expanded_path(os.environ.get("STEERLAB_ROOT")) or os.getcwd()
        metadata = (_expanded_path(os.environ.get("STEERLAB_METADATA_ROOT"))
                    or os.path.join(root, ".steerlab"))
        max_loaded = os.environ.get("STEERLAB_MAX_LOADED_MODELS")
        executor = _choice("STEERLAB_EXECUTOR", "local", _VALID_EXECUTORS)
        return cls(
            profile=_choice("STEERLAB_SERVER_PROFILE", "local", _VALID_PROFILES),
            launch_topology=_choice("STEERLAB_LAUNCH_TOPOLOGY", "local", _VALID_TOPOLOGIES),
            bind=os.environ.get("STEERLAB_BIND", "127.0.0.1"),
            auth_mode=_choice("STEERLAB_AUTH_MODE", "none", _VALID_AUTH),
            executor=executor,
            max_loaded_models=(int(max_loaded) if max_loaded else None),
            root=root,
            metadata_root=metadata,
            asset_root=_expanded_path(os.environ.get("STEERLAB_ASSET_ROOT")),
            run_root=_expanded_path(os.environ.get("STEERLAB_RUN_ROOT")),
            archive_root=_expanded_path(
                os.environ.get("STEERLAB_ARCHIVE_ROOT")),
            node_cache_root=_expanded_path(
                os.environ.get("STEERLAB_NODE_CACHE_ROOT")),
            transfer_method=os.environ.get("STEERLAB_TRANSFER_METHOD"),
            quota_command=os.environ.get("STEERLAB_QUOTA_COMMAND"),
            metadata_requires_local_filesystem=_flag(
                "STEERLAB_METADATA_REQUIRES_LOCAL_FS"),
            slurm_partition=os.environ.get("STEERLAB_SLURM_PARTITION"),
            slurm_gres=os.environ.get("STEERLAB_SLURM_GRES"),
            slurm_walltime=os.environ.get("STEERLAB_SLURM_WALLTIME"),
            slurm_memory=os.environ.get("STEERLAB_SLURM_MEMORY"),
            maintenance_calendar_path=os.environ.get("STEERLAB_MAINTENANCE_CALENDAR"),
            lens_library_root=_lens_library_root(executor, metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def warnings(self) -> list[str]:
        out: list[str] = []
        if self.profile == "cluster" and self.bind not in {"127.0.0.1", "localhost"}:
            out.append("cluster profile should bind to localhost behind OOD or SSH tunnel")
        # The same answer `profile validate` gives for its `auth` check, from
        # the one function that decides it. This used to be a copy of the
        # condition as it was before that check learned that an unset mode is
        # what every site shows, so `profile show` and the capability snapshot
        # warned where the validation said the mode was fine.
        auth = cluster_auth_finding(self)
        if auth is not None and auth.status == "warn":
            out.append(auth.message)
        if self.launch_topology in {"ood", "tunnel"} and self.executor == "slurm":
            out.append(
                "OOD/tunnel Slurm orchestration should be CPU-only and not hold an idle GPU"
            )
        if self.profile == "cluster" and not self.run_root:
            out.append("cluster profile should set STEERLAB_RUN_ROOT to a scratch-backed path")
        return out


@dataclass(frozen=True)
class ClusterAuthFinding:
    """What a cluster profile whose auth mode reads `none` amounts to."""

    #: `ok` or `warn`, as a check of `profile validate` is.
    status: str
    message: str
    repair: str | None = None


def cluster_auth_finding(profile: "ServerProfile") -> ClusterAuthFinding | None:
    """The one answer to "is this cluster profile's auth mode a finding".

    `validate_profile` reports it as its `auth` check, and
    `ServerProfile.warnings()` (what `profile show` prints, and the
    `profileWarnings` of the capability snapshot) reports it when it is a
    warning. Both ask here, so they cannot disagree.

    None for any profile this does not apply to: one that is not a cluster
    profile, or one whose mode is not `none`.

    What this can see is the environment it is asked in. The site's
    environment file never sets the mode: the controller job exports token
    mode itself, and `serve` chooses it by default
    (`posture.resolve_posture`). So an unset mode is what every site shows
    where the file alone was sourced, and it is not a finding: a warning
    whose repair is "nothing needs changing" would stand on every site for
    ever. What is worth a warning is a setting that makes `serve` leave the
    routes open: a mode set on purpose, or the open loopback tier, which is
    asked of `posture.resolve_posture` itself so that this and `serve`
    cannot read the setting differently.
    """
    if profile.profile != "cluster" or profile.auth_mode != "none":
        return None
    from .posture import resolve_posture
    if (os.environ.get("STEERLAB_AUTH_MODE") or "").strip():
        return ClusterAuthFinding(
            "warn", "cluster profile should use token or external auth",
            repair=(
                "Set STEERLAB_AUTH_MODE to `token` where this engine is "
                "started, or remove the variable, after which "
                "`steerlab-server serve` chooses token mode by default. "
                "Token mode asks for the bearer token on every route."))
    if resolve_posture(os.environ, host=profile.bind).source == "dev-open":
        return ClusterAuthFinding(
            "warn",
            "STEERLAB_DEV_OPEN_LOOPBACK is set, which asks "
            "`steerlab-server serve` to leave every route open with no "
            "token; a cluster profile should use token or external auth",
            repair=(
                "Remove STEERLAB_DEV_OPEN_LOOPBACK where this engine is "
                "started, and do not pass `--dev-open-loopback`; "
                "`steerlab-server serve` then chooses token mode by "
                "default. Token mode asks for the bearer token on every "
                "route."))
    return ClusterAuthFinding(
        "ok",
        "STEERLAB_AUTH_MODE is not set in this environment; the "
        "controller job runs in token mode, and `steerlab-server "
        "serve` chooses token mode by default")


def _expanded_path(value: str | None) -> str | None:
    """Expand ``~`` and ``$VAR`` in an env-supplied path. These arrive from
    launchers that never ran a shell — the Mac app's managed engine passes
    its environment verbatim, launchd/cron strip the login shell — so a
    ``~/.steerlab`` or ``$HOME/.steerlab`` reaches this process literally,
    and the profile check then probes (and the job store then creates) a
    directory literally named ``~`` (2026-08-29: the Local Engine Details
    pane reported a metadataRoot at the filesystem root). Applied at the
    ONE place env paths become profile fields, so every consumer of the
    profile sees the expanded spelling."""
    if not value:
        return None
    return os.path.expanduser(os.path.expandvars(value))


def _lens_library_root(executor: str, metadata_root: str) -> str | None:
    """The lens library's folder, or ``None`` when this engine has none.

    - ``STEERLAB_LENS_LIBRARY_ROOT`` set to a folder: that folder, on any
      engine (a site profile renders the variable from its ``lensLibrary``
      storage role).
    - Set but empty: none, on any engine. An engine sets it that way for a
      process it launches on the same machine, so the child answers as its
      launcher does (the local executor drops the scheduler's job id, which
      the last rule would otherwise have read).
    - Unset: ``<metadata root>/lens-library``, and only on an engine whose
      service role is ``runner`` (``STEERLAB_SERVICE_ROLE=runner``), that runs
      its work on this machine, and that is not itself inside a scheduler
      job. A runner receives staged requests and holds no workspace of its
      own, so it is where a lens sent once is worth keeping.

    Everything else has none unless one is declared. A workbench engine, the
    default role, serves a researcher's own workspace: its lenses already
    live there, a workspace file always wins, and a library it made for
    itself would only collect second copies. A deployment that runs its work
    through Slurm is on cluster storage, whose quotas and purge rules only
    the site knows, so a folder there is never guessed; the same holds inside
    a scheduler job, which starts with only the variables its bundle carries.

    The role is read here without judging it: anything other than ``runner``
    is not a runner for this rule, and an invalid role is reported where
    roles are enforced (``service_authority``).
    """
    raw = os.environ.get("STEERLAB_LENS_LIBRARY_ROOT")
    declared = _expanded_path(raw)
    if declared:
        # Absolute, so the one folder is named wherever it is read from: a
        # job changes directory to its execution root, and a relative value
        # read there would name a different folder.
        return os.path.abspath(declared)
    if raw is not None:
        return None
    runner = os.environ.get("STEERLAB_SERVICE_ROLE") == "runner"
    if not runner or executor == "slurm" or os.environ.get("SLURM_JOB_ID"):
        return None
    return os.path.abspath(os.path.join(metadata_root, "lens-library"))


def _choice(name: str, default: str, allowed: set[str]) -> str:
    value = os.environ.get(name, default).strip().lower()
    return value if value in allowed else default


def _flag(name: str) -> bool:
    """A rendered boolean env key. The renderer emits ``1`` or omits the key
    entirely, so anything else is treated as unset rather than guessed at."""
    return (os.environ.get(name) or "").strip() == "1"


_LOOPBACK_BINDS = {"127.0.0.1", "localhost", "::1"}


def workspace_switch_parent() -> str | None:
    """Optional allowlist root for runtime workspace switching. When
    ``STEERLAB_WORKSPACE_PARENT`` is set, ``POST /api/workspace/switch`` may
    only target roots under it (realpath containment)."""
    raw = os.environ.get("STEERLAB_WORKSPACE_PARENT", "").strip()
    return os.path.realpath(raw) if raw else None


def workspace_switch_policy(profile: ServerProfile | None = None) -> dict[str, Any]:
    """Containment policy for runtime workspace switching.

    - ``STEERLAB_WORKSPACE_PARENT`` set: switchable, but only to roots under
      that parent — the shared-node posture, where the operator names the one
      subtree the API may repoint at.
    - Parent unset: a loopback-bound LOCAL-profile server may switch to any
      absolute path. This is the same trust boundary the rest of the API
      already grants that deployment (SafePathResolver's
      ``allow_local_absolute`` accepts arbitrary local absolutes there, and
      the privileged-route token gate stays open): an unauthenticated
      loopback instrument is single-researcher by declared posture, and the
      caller already owns every path the process can reach. Anything else —
      non-loopback bind, workstation/cluster profile — REFUSES without the
      explicit parent allowlist, because on shared nodes other local users
      can reach 127.0.0.1 and a repoint is a write-anywhere primitive.
    """
    profile = profile or ServerProfile.from_env()
    parent = workspace_switch_parent()
    if parent is not None:
        return {"switchable": True, "parent": parent, "reason": None}
    if profile.bind in _LOOPBACK_BINDS and profile.profile == "local":
        return {"switchable": True, "parent": None, "reason": None}
    return {
        "switchable": False,
        "parent": None,
        "reason": ("workspace switching on a non-local deployment requires "
                   "STEERLAB_WORKSPACE_PARENT to allowlist the switchable "
                   "subtree"),
    }


def _scanned_roles() -> list[str]:
    """The housekeeping scan's resolved role set (housekeeping.py is the
    authority; imported lazily — it imports this module)."""
    from .housekeeping import scanned_roles
    return scanned_roles()


def _auto_resubmit_default_limit() -> int:
    """The shipped auto-resubmit chain cap (executors.py is the authority;
    imported lazily — executors imports this module)."""
    from .executors import DEFAULT_AUTO_RESUBMIT_LIMIT
    return DEFAULT_AUTO_RESUBMIT_LIMIT


def _prompt_reading_description() -> dict[str, Any]:
    from ..experiment import prompt_reading
    return prompt_reading.engine_description()


def _lens_library_capability(profile: "ServerProfile") -> dict[str, Any]:
    """Whether this engine keeps lenses, and the largest part it takes when
    one is sent (imported lazily: the library module reads this one)."""
    from ..jlens import lens_library
    return lens_library.capability(profile.lens_library_root)


def capability_snapshot(registry: Any | None = None) -> dict[str, Any]:
    profile = ServerProfile.from_env()
    role = server_role(profile)
    switch_policy = workspace_switch_policy(profile)
    devices: list[str] = []
    loaded: list[dict[str, Any]] = []
    if registry is not None:
        devices = list(getattr(registry, "devices", []))
        try:
            loaded = registry.snapshots()
        except Exception:  # pragma: no cover - defensive snapshot only
            loaded = []
    if not devices:
        try:
            from ..steering import model_loader
            devices = model_loader.available_devices()
        except Exception:  # pragma: no cover
            devices = ["cpu"]
    from .service_authority import service_role
    from . import science_placement
    from ..experiment import choice_reread, instrumentation_contract
    return {
        "instrumentation": list(instrumentation_contract.SUPPORTED),
        # Analysis options this engine honours when a client asks for them
        # (an older engine ignores an unknown request key, so a client checks
        # here before asking): `rereadChoices` is `analyze --reread-choices`,
        # and `sourceRun` is the direct route's `sourcePath` for analyze.
        choice_reread.CAPABILITY_KEY: [choice_reread.REMOTE_OPTION,
                                       choice_reread.SOURCE_RUN_OPTION],
        "sciencePlacement": science_placement.capabilities(profile),
        # Public issues #13 and #14: this engine keeps converted lens files in
        # a library outside any workspace, found by their SHA-256, so a
        # request can refer to its lens (`--lens-reference`) instead of
        # carrying it, and a lens is sent once, in parts no larger than
        # `partMaxBytes` (the `/api/lens-library/` routes). `available` is
        # false when no folder is set for it or the folder cannot be written;
        # a client checks it before sending a lens or a request that refers
        # to one, and an engine without this section has no library at all.
        "lensLibrary": _lens_library_capability(profile),
        "serviceRole": service_role(),
        "serverVersion": __version__,
        "runningEngineVersion": RUNNING_ENGINE_VERSION,
        "deployedBuildCommit": build_identity.deployed_commit(),
        "apiSchemaVersion": "2026-07-01",
        "engine": "python-hf-transformers",
        # REALPATH of the artifact root, top-level for the app's connect flow
        # (same value /api/info exposes) — workspace pairing compares it
        # against the app-side workspace path, so symlinks must be resolved.
        "root": os.path.realpath(profile.root),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "profile": profile.to_dict(),
        "profileWarnings": profile.warnings(),
        "authMode": profile.auth_mode,
        "schedulerMode": profile.executor,
        "launchTopology": profile.launch_topology,
        # GPU-SESSION-PLAN §2.2: the role is the duty authority; clients gate
        # their affordances on it instead of re-deriving from profile knobs.
        "serverRole": role,
        "deviceInventory": devices,
        "loadedModels": loaded,
        "workspaceRootPolicy": {
            "root": profile.root,
            "metadataRoot": profile.metadata_root,
            "assetRoot": profile.asset_root,
            "runRoot": profile.run_root,
            "archiveRoot": profile.archive_root,
            "nodeCacheRoot": profile.node_cache_root,
            "lensLibraryRoot": profile.lens_library_root,
            "absoluteUserPaths": "local-profile-only",
        },
        "availableJobTypes": [
            "extract", "validate", "sweep", "run", "evaluate", "concept-extract",
            "grandmean-extract", "probe-train", "neutral-pcs", "lora-train",
            "finetune-train",
            "gemmascope", "multi-agent", "robustness", "reader-fit",
            "vector-backfill-norms", "jlens-acquire", "jlens-import", "jlens-derive",
            "jlens-support", "jlens-qualify", "jlens-g0", "jlens-probe",
        ],
        "supportedAdapterSubstrates": ["hf-peft-lora"],
        # Honest labels (docs/REPE-IMPLEMENTATION-BRIEF.md): "lat" is
        # SteerLab's paired-difference PCA (RepE-inspired), never plain
        # "RepE"; the template-mediated reader recipe is "repeReaderLAT".
        "supportedVectorRecipes": [
            "meanDifference", "lat", "emotionGrandMean", "linearProbe", "saeFeature",
            "repeReaderLAT",
        ],
        "readerScoring": {
            "artifactType": "repe-reader-lat",
            "routes": ["/api/readers", "/api/reader/score", "/api/reader/fit"],
            "outcomeInstrument": "repeReaderScore",
        },
        # How this engine reads a long prompt on each device, in plain words,
        # and that it never splits a model across GPUs (issue #6, point 3), so
        # a client can tell before submitting whether a long-context study
        # can run here.
        "longPromptReading": _prompt_reading_description(),
        "stochasticGeneration": {
            "temperature": True,
            "seedParity": "best-effort; exact parity is not guaranteed across engines",
        },
        "cluster": {
            "allocationScopedModelResidency": profile.profile == "cluster",
            "batchSubmitAndExit": profile.executor == "slurm",
            "bulkTransferMethod": profile.transfer_method,
            "maintenanceCalendar": profile.maintenance_calendar_path,
            # WS3/WS4 feature gates for remote clients: the housekeeping route
            # family (/api/housekeeping/*) and the submit-time preflight report
            # ("preflight" on study submissions) exist on this server.
            "housekeeping": True,
            # WP5 Step 11: WHAT the housekeeping card will actually report,
            # resolved from this deployment's rendered env file. Without it a
            # client cannot tell an archive tier the site never declared from
            # one the scan simply does not walk, and cannot say whether the
            # quota line is missing because the site declared no command.
            "housekeepingPolicy": {
                "scannedRoles": _scanned_roles(),
                "quotaCommand": profile.quota_command,
                "purgeDays": os.environ.get("STEERLAB_PURGE_DAYS"),
                "metadataRequiresLocalFilesystem":
                    profile.metadata_requires_local_filesystem,
            },
            "preflight": True,
            # WS2: the reconciler can auto-resubmit checkpointed Slurm jobs
            # (STEERLAB_AUTO_RESUBMIT / per-request resources.autoResubmit;
            # off by default). The flag advertises the capability, not the
            # current toggle state.
            "autoResubmit": True,
            # 2026-07-22 (live incident: a checkpointed run had no resume
            # path in the app): manual resume exists —
            # POST /api/jobs/{id}/resubmit re-sbatches the job's own script.
            # The shipped auto-resubmit chain cap rides along so clients can
            # prefill their toggle without hardcoding drift.
            "manualResubmit": True,
            "autoResubmitDefaultLimit": _auto_resubmit_default_limit(),
            # Issue #7: GET /api/jobs/{id}/status answers a job's scheduler
            # view, records written so far, and how it ended, in fixed
            # fields; GET /api/jobs/{id}/log-tail returns the last lines of
            # its controller log and its own scheduler output, then returns.
            # Clients check these before calling, so an older server says
            # "update" rather than a 404 that reads like "no such job".
            "jobStatus": True,
            "jobLogTail": True,
            # Issue #11: a study submission may carry a submissionKey; a
            # repeat of it while its job is being prepared or has not ended
            # is answered with that job, never submitted again. A client
            # that sees this flag knows a repeated submit is safe.
            "submissionKey": True,
        },
        "workspace": {
            # Runtime workspace switching (POST /api/workspace/switch): the
            # client can repoint the serving root without a server restart.
            # "switch" advertises the route exists; "switchable" is the live
            # policy verdict for THIS deployment (containment/bind rules),
            # and "parent" is the allowlist root when one is configured.
            "switch": True,
            "switchable": switch_policy["switchable"],
            "parent": switch_policy["parent"],
        },
        "chat": {
            # Send-as-assistant: generate/variant-chat message arrays honor
            # role-tagged history incl. researcher-authored assistant turns
            # ({"role","content","seeded"?}); rendering goes through the
            # model's own chat template and ignores the provenance flag.
            "seededTurns": True,
            # Assistant-prefix continuation ("prefill") via transformers'
            # continue_final_message on the messages render path.
            "continueFinalMessage": True,
            # GPU sessions (GPU-SESSION-PLAN Wave 1): only a CONTROLLER can
            # acquire a role-scoped GPU worker (POST /api/session/start) and
            # reverse-proxy interactive traffic to it — the flag advertises
            # that flow so clients show the GPU Session control only where
            # it exists.
            "gpuSession": role == "controller",
            # POST /api/load/stream — SSE model loading with heartbeats, so
            # a slow cold load neither freezes the client's caption nor
            # races its request timeout (2026-07-17).
            "loadStream": True,
            # POST /api/models/load/cancel — an in-flight load is
            # interruptible (a download within seconds, a weight copy at
            # its next phase boundary) and the slot frees. Clients show
            # their Cancel-load control only where this exists
            # (2026-08-29: without it, a silent 55 GB download held the
            # only slot until the engine was SIGTERMed).
            "loadCancel": True,
            # GET /api/models/preflight — cached/downloadBytes for a model
            # BEFORE loading it, so pickers can confirm multi-GB downloads.
            "loadPreflight": True,
            # POST /api/load and /api/load/stream honour
            # ``allowDownload: false``: the load reads the cache and nothing
            # else, and a model that is not whole there is refused (409
            # ``modelNotCached``, before the stream or inside it) with
            # nothing fetched. The preflight above is an estimate; this is
            # what keeps a load without approval from downloading.
            "loadWithoutDownload": True,
            # POST /api/variant/generate/stream honours ``requireLoaded``:
            # generate with a model that is already loaded, or refuse (409
            # ``modelNotLoaded``) before the stream begins. Nothing is
            # loaded and nothing is downloaded for such a request. The
            # ``done`` event names the slot that generated (``loadedModel``),
            # the process that generated as it stamped itself at startup
            # (``generatedBy``), and the effort the turn was rendered at
            # (``reasoningEffort``). An in-band ``error`` event carries
            # ``errorStatus`` where the engine refused the request (4xx) and
            # did not fail at it.
            "requireLoaded": True,
            # GET /api/models/capabilities and POST
            # /api/models/capabilities/probe — the chat-template capability
            # record (2026-09-05): what the pinned template does with a
            # system turn, the thinking switch and each reasoning-effort
            # level, probed from the template and kept under
            # prompts/models/. Clients display it where they display the
            # model.
            "modelCapabilities": True,
        },
        "remoteStudy": {
            "bundleUpload": True,
            "bundleDownload": True,
            "submitBundle": True,
            "variantUpload": True,
            "variantChat": True,
            # Study-owned sampling for saved agents (2026-07-21): variant
            # (saved-agent) conditions execute under the STUDY manifest's
            # temperature / samplesPerItem / seed policy, identical to
            # baseline; the artifact's Playground temperature is provenance
            # only ("agentPlaygroundTemperature" on records). Clients refuse
            # stochastic saved-agent submissions to servers WITHOUT this
            # flag — those would run the agents greedy while the baseline
            # samples (an unbalanced design).
            "variantStudySampling": True,
            # A declared seedPolicy decides the seed rule at any samplesPerItem
            # (issue #3): derivedSHA256 at one sample per item above
            # temperature 0 derives a seed per record, where earlier engines
            # reused the fixed seed list. Clients refuse to submit that study
            # shape to servers WITHOUT this flag, which would run it the old
            # way (`sampling.declared_policy_changes_seeds`).
            "declaredSeedPolicy": True,
            # The temperature-0 rules (one seed, one sample per item) refuse
            # only a study that generates sampled text (review round 3 of
            # public issue #9): a readout-only study at temperature 0 with
            # several seeds or samples per item runs, once per item. Earlier
            # engines refused it after the model load, so clients refuse to
            # submit that study to servers WITHOUT this flag
            # (`sampling.submission_needs_greedy_rules`).
            "greedyRulesSampledTextOnly": True,
            # A study's promptReading declaration, and a submission's
            # --prompt-reading-plan, decide how its prompts go through the
            # model (issue #6). Clients refuse to send a study that declares
            # one to servers WITHOUT this flag, which would read its prompts
            # their own way (`prompt_reading.submission_needs_capability`).
            "promptReading": True,
            # A panel passes on a thinking seat's answer and never its
            # reasoning, gives thinking seats the study's reasoning budget,
            # lets a bare seat follow the study's effort, and honours a seat's
            # declared temperature and includeOwnReasoning (issue #15).
            # Clients refuse to send a panel study an engine WITHOUT this flag
            # would run differently (`multi_agent.submission_panel_rule_changes`).
            "panelAnswerRouting": True,
            "httpTransfer": profile.transfer_method in (None, "", "http"),
            "externalTransferRequired": (
                profile.transfer_method not in (None, "", "http")
            ),
            "stagingRoot": profile.run_root or os.path.join(profile.root, "runs"),
        },
        # docs/CLUSTER-LORA-READINESS.md §3 + implementation contract §6. The
        # app refuses an EVIDENCE-GRADE fine-tune submission unless every one
        # of these is true — an adapter trained by a server missing any of
        # them has a split, a mask, or a revision that cannot be defended.
        # Everything but `slurmSubmission` is a property of THIS BUILD (the
        # code either honors explicit splits or it does not); `slurmSubmission`
        # is a property of this DEPLOYMENT, so it reports the live executor.
        "remoteFineTune": {
            "schemaVersion": 2,
            "explicitSplits": True,
            "documentRows": True,
            "instructionChatAssistantMask": True,
            "checkpointResume": True,
            "revisionPinRequired": True,
            "walltimePreflight": True,
            "planEndpoint": True,
            # ``hyperparameters.adapterScale`` (a direct multiplier, the
            # Swift/MLX ``scale`` convention) is accepted and resolved into
            # PEFT's ``lora_alpha`` server-side, with the translation stamped
            # on the plan and the adapter sidecar. A client that sees this
            # flag absent must not send the key (the server would refuse it
            # by name) and must not copy its scale into ``alpha`` either.
            "directAdapterScale": True,
            "slurmSubmission": profile.executor == "slurm",
        },
    }


#: The site-profile field each environment variable is rendered from, as the
#: field is spelled in a site profile's JSON (`ClusterEnvironmentRenderer.swift`
#: and its twin `site_environment.py` do the rendering). A repair names both:
#: the profile is what a researcher edits, and the variable is what this engine
#: read. `test_profile_validate_repairs.py` changes each field in a committed
#: profile and checks that the named variable changes with it, so a field
#: cannot be misnamed here.
PROFILE_FIELDS: dict[str, str] = {
    "STEERLAB_ROOT": "constraints.storageRoots.workspace",
    "STEERLAB_METADATA_ROOT": "constraints.storageRoots.metadata",
    "STEERLAB_RUN_ROOT": "constraints.storageRoots.run",
    "STEERLAB_ASSET_ROOT": "constraints.storageRoots.asset",
    "STEERLAB_ARCHIVE_ROOT": "constraints.storageRoots.archive",
    "STEERLAB_NODE_CACHE_ROOT": "constraints.storageRoots.nodeCache",
    "STEERLAB_LENS_LIBRARY_ROOT": "constraints.storageRoots.lensLibrary",
    "STEERLAB_SLURM_SBATCH": "scheduler.slurm.commands.submit",
    "STEERLAB_SLURM_SQUEUE": "scheduler.slurm.commands.query",
    "STEERLAB_SLURM_SACCT": "scheduler.slurm.commands.accounting",
    "STEERLAB_SLURM_SCANCEL": "scheduler.slurm.commands.cancel",
    "STEERLAB_SLURM_GPU_TYPES": "scheduler.slurm.gpus",
    "STEERLAB_SLURM_GRES": "scheduler.slurm.defaultGres",
    "STEERLAB_SLURM_REQUIRED_HEADERS": "scheduler.slurm.requiredHeaders",
    "STEERLAB_SLURM_PARTITION": "scheduler.slurm.defaultPartition",
    "STEERLAB_SLURM_MEMORY": "scheduler.slurm.jobDefaults.memory",
    "STEERLAB_SLURM_ACCOUNT": "scheduler.slurm.account",
    "STEERLAB_SLURM_QOS": "scheduler.slurm.qos",
    "STEERLAB_TRANSFER_METHOD": "policy.transferMethod",
    "STEERLAB_PURGE_DAYS": "constraints.purgeDays",
    "STEERLAB_QUOTA_COMMAND": "constraints.storage.quotaCommand",
}

#: How a changed profile field reaches the site. Every repair that names a
#: profile field ends with this, so the route is worded in one place and each
#: repair can be carried out as it is written. A check whose repair ends with
#: it also carries it as `repairRoute`, so that a reader printing several
#: repairs can print the route once (the text form here does). Its last
#: sentence is for an engine with no site profile behind it: an environment
#: file kept by hand, a local engine, or a runner.
#:
#: The middle of it follows what `cluster bootstrap` does with an environment
#: file that is already on the site (public issue #18): the plan compares the
#: file with the profile and keeps it, and only a plan made with
#: `--replace-env-file` replaces it, with the old file kept beside the new one.
PROFILE_ROUTE = (
    "To change a field of the site profile: on the Mac, run `steerlab-cli "
    "cluster sites export --site <id> --out <file>`, edit the file, and run "
    "`steerlab-cli cluster sites import <file> --force`. Then run "
    "`steerlab-cli cluster bootstrap plan --site <id>`, which shows how the "
    "site's environment file differs from the profile. An environment file "
    "already on the site is kept unless the plan is made with "
    "`--replace-env-file`, so make that plan (`steerlab-cli cluster bootstrap "
    "plan --site <id> --replace-env-file`), review the difference it shows, "
    "and apply it with `steerlab-cli cluster bootstrap apply --site <id> "
    "--plan-hash <sha256>`, giving the hash that plan printed; the old file "
    "is kept beside the new one. A controller that is already running keeps "
    "the environment it started with until it next starts. Where this "
    "engine's environment is not rendered from a site profile, set the "
    "variable itself where the engine is started.")


def _path(variable: str) -> str:
    """The profile field ``variable`` is rendered from, quoted for a sentence."""
    return f"`{PROFILE_FIELDS[variable]}`"


def _field(variable: str) -> str:
    """The same, said the first time a repair names it."""
    return f"{_path(variable)} in the site profile"


def _profile_repair(variable: str, instruction: str, *, also: str = "") -> str:
    """A repair that is a change to one site-profile field.

    ``instruction`` is the sentence that names the field (through ``_field``)
    and says what to give it, without its full stop. ``also`` is any further
    sentence the reader needs before the route, such as when to leave the
    field alone. The result names the variable too and ends with the route."""
    return (f"{instruction}; it is rendered into the site's environment file "
            f"as {variable}. {also + ' ' if also else ''}{PROFILE_ROUTE}")


#: The scheduler header tokens `validate_profile` can find without a value,
#: with the variable each is read from and what to give it.
_HEADER_VALUES: dict[str, tuple[str, str]] = {
    "partition": ("STEERLAB_SLURM_PARTITION",
                  "the partition a study job runs in when it names none"),
    "mem": ("STEERLAB_SLURM_MEMORY",
            "the memory a study job asks for when it names none, as the "
            "scheduler writes it (for example `80G`)"),
    "account": ("STEERLAB_SLURM_ACCOUNT",
                "the account this site's jobs are charged to"),
    "gres": ("STEERLAB_SLURM_GRES",
             "the GPU request a study job makes when it names none, as the "
             "scheduler writes it (for example `gpu:<type>:1`)"),
    "qos": ("STEERLAB_SLURM_QOS",
            "the quality of service this site's jobs run under"),
}


def _header_repair(token: str, *, required: bool) -> str:
    """The repair for a scheduler header with no value. ``required`` says
    whether the site declared the header required (a failure) or declared no
    required headers at all (a warning)."""
    variable, value = _HEADER_VALUES[token]
    headers = _path("STEERLAB_SLURM_REQUIRED_HEADERS")
    other = (
        f"If this site's sbatch does not require `--{token}`, remove `{token}` "
        f"from {headers} instead."
        if required else
        f"If this site's sbatch accepts a job without `--{token}`, list the "
        f"headers it does require in {headers} and leave `{token}` out; this "
        "check is then not made.")
    return _profile_repair(
        variable, f"Set {_field(variable)} to {value}", also=other)


def validate_profile(profile: ServerProfile | None = None) -> dict[str, Any]:
    """Check this deployment's own configuration. Each check has a ``name``,
    a ``status`` (``ok``, ``warn``, or ``fail``), a ``message`` that says what
    was found, a ``path`` where it is about one, and, when the status is not
    ``ok``, a ``repair`` that can be carried out as written (public issue
    #19). The repair is worded here, beside the test it answers. A repair
    that changes a site-profile field ends with ``PROFILE_ROUTE``, and its
    check says so in ``repairRoute``."""
    profile = profile or ServerProfile.from_env()
    checks: list[dict[str, Any]] = []

    def add(name: str, status: str, message: str, **extra) -> None:
        if str(extra.get("repair") or "").endswith(PROFILE_ROUTE):
            extra["repairRoute"] = PROFILE_ROUTE
        checks.append({"name": name, "status": status, "message": message, **extra})

    add("profile", "ok", f"{profile.profile}/{profile.launch_topology}/{profile.executor}")
    if profile.profile == "cluster" and profile.bind not in {"127.0.0.1", "localhost"}:
        if ((profile.launch_topology == "batch"
             or server_role(profile) == "gpu-session")
                and profile.auth_mode == "token"
                and os.environ.get("STEERLAB_AUTH_TOKEN")):
            # Daemon-in-a-job (controller-job.sbatch.template) and the GPU
            # session worker: the SSH tunnel / controller proxy reaches the
            # compute node's EXTERNAL interface, so loopback binding would
            # block the only path in. Token mode gates every /api route,
            # which is the compensating control — surfaced as a warning, not
            # a failure.
            add("bind", "warn",
                f"binds {profile.bind} (non-loopback) for the daemon-in-a-job "
                "topology — acceptable only because token auth covers all API "
                "routes; keep the node firewalled to the site network",
                repair=(
                    "Nothing in SteerLab needs changing: the controller job "
                    "and the GPU-session worker bind a non-loopback address so "
                    "that the tunnel from the login node can reach them, and "
                    "token mode asks for the bearer token on every route. Ask "
                    "the site's administrators to confirm that its compute "
                    "nodes accept connections from the site's own network "
                    "only."))
        else:
            add("bind", "fail", "cluster profile must bind to localhost",
                repair=(
                    "Unset STEERLAB_BIND, or set it to 127.0.0.1, where this "
                    "engine is started, and reach the engine through an SSH "
                    "tunnel. A non-loopback bind is accepted only for the "
                    "controller job and the GPU-session worker, which run "
                    "with STEERLAB_AUTH_MODE=token and a non-empty "
                    "STEERLAB_AUTH_TOKEN: start the controller with "
                    "`steerlab-cli cluster controller start --site <id>` "
                    "rather than by hand."))
    else:
        add("bind", "ok", f"binds {profile.bind}")

    if profile.auth_mode == "token":
        if os.environ.get("STEERLAB_AUTH_TOKEN"):
            add("auth", "ok", "bearer token configured")
        else:
            # The repair must never replace a token that exists: the Mac holds
            # a copy of it, and a controller that is running was started with
            # it. So the command it gives writes only where there is no token
            # (`bootstrap.sh` makes the same test before it creates one), and
            # the first thing it says is how the variable is normally set,
            # because the usual cause is a shell that did not source the
            # site's environment file.
            add("auth", "fail", "STEERLAB_AUTH_TOKEN is required for token auth",
                repair=(
                    "The site's environment file exports STEERLAB_AUTH_TOKEN "
                    "from the token file each time it is sourced: "
                    "`$HOME/.steerlab-token`, unless "
                    "`environment.tokenFilePath` in the site profile names "
                    "another. If this check was run in a shell that had not "
                    "sourced that file, run it again in one that has "
                    "(`steerlab-cli cluster validate --site <id>` on the Mac "
                    "does so). If it fails there too, the token file is "
                    "missing or empty, so make a token on the site, only "
                    "where there is none: `[ -s \"$HOME/.steerlab-token\" ] "
                    "|| (umask 077 && openssl rand -hex 32 > "
                    "\"$HOME/.steerlab-token\" && chmod 600 "
                    "\"$HOME/.steerlab-token\")`, naming that other file in "
                    "all three places where the profile names one. The command "
                    "leaves a token that is already there as it is. A "
                    "controller that is already running keeps the token it "
                    "started with until it next starts. After making a new "
                    "token, run `steerlab-cli cluster connect --site <id>` "
                    "on the Mac, which imports the site's token into the "
                    "Keychain when the Mac holds none, or holds one the "
                    "controller no longer accepts. An engine with no "
                    "environment file exports STEERLAB_AUTH_TOKEN itself "
                    "where it is started, or leaves it unset and keeps the "
                    "token in the file `steerlab-server serve` reads "
                    "(`~/.steerlab-token`, or the file "
                    "STEERLAB_AUTH_TOKEN_FILE names); this check reads the "
                    "variable only. Never write the token itself into the "
                    "environment file or the profile."))
    elif (finding := cluster_auth_finding(profile)) is not None:
        # A cluster profile whose mode reads `none`: decided in one place,
        # which `ServerProfile.warnings()` asks too. A check that passes
        # carries no `repair` key, as before.
        if finding.status == "ok":
            add("auth", "ok", finding.message)
        else:
            add("auth", finding.status, finding.message, repair=finding.repair)
    else:
        add("auth", "ok", f"auth mode {profile.auth_mode}")

    # The engine refuses a role it does not know: `serve` exits 64, and an app
    # built with one answers every request `invalid_service_role`. Asked
    # through `service_authority.service_role` itself, so that this check and
    # the engine cannot disagree about which roles there are.
    from .service_authority import service_role
    declared_role = os.environ.get("STEERLAB_SERVICE_ROLE")
    try:
        role = service_role()
    except ValueError:
        add("serviceRole", "fail",
            f"STEERLAB_SERVICE_ROLE is {declared_role!r}, and the engine "
            "takes only `runner` or `workbench`: `steerlab-server serve` "
            "refuses to start with it",
            repair=(
                "Set STEERLAB_SERVICE_ROLE to `runner` or `workbench` where "
                "this engine is started, or remove the variable, after which "
                "the engine is a workbench; then start the engine again. A "
                "workbench serves every route; a runner refuses workspace "
                "authoring and interactive workbench operations."))
    else:
        add("serviceRole", "ok",
            role if declared_role is not None else
            f"{role} (STEERLAB_SERVICE_ROLE is not set, and {role} is the "
            "default)")

    _check_root(add, "workspaceRoot", profile.root, "STEERLAB_ROOT",
                must_write=False)
    _check_root(add, "metadataRoot", profile.metadata_root,
                "STEERLAB_METADATA_ROOT", must_write=True)
    # Audit c43. "SQLite job DB on /home, NOT Lustre (locking)" was a COMMENT in
    # bootstrap.sh — a rule nothing enforced and a fresh site had no way to
    # inherit. Declared, it becomes a real probe: POSIX record locking is what
    # SQLite needs, and a parallel filesystem mounted without it fails at the
    # first concurrent writer rather than at configuration time.
    if profile.metadata_requires_local_filesystem:
        _check_metadata_locking(add, profile.metadata_root)
    if profile.run_root:
        _check_root(add, "runRoot", profile.run_root, "STEERLAB_RUN_ROOT",
                    must_write=True)
    elif profile.profile == "cluster":
        add("runRoot", "fail", "cluster profile should set STEERLAB_RUN_ROOT",
            repair=(
                f"Set {_field('STEERLAB_RUN_ROOT')} to the folder run output "
                "should land in, on storage with room for it; or set "
                f"{_path('STEERLAB_ROOT')}, from which the run root is taken "
                "as `<workspace>/runs`. Either is rendered into the site's "
                "environment file as STEERLAB_RUN_ROOT. " + PROFILE_ROUTE))
    if profile.asset_root:
        _check_root(add, "assetRoot", profile.asset_root, "STEERLAB_ASSET_ROOT",
                    must_write=False)
    elif profile.profile == "cluster":
        # Nothing the engine does needs this folder: it is passed to the jobs
        # the engine starts and can be reported by housekeeping, and that is
        # all. So a site that declares none has nothing to repair, and the
        # check says what is so instead of warning every such site for ever.
        add("assetRoot", "ok",
            "no asset root is declared (STEERLAB_ASSET_ROOT is not set), and "
            "the engine needs none")
    if profile.archive_root:
        _check_root(add, "archiveRoot", profile.archive_root,
                    "STEERLAB_ARCHIVE_ROOT", must_write=False)
    if profile.node_cache_root:
        _check_root(add, "nodeCacheRoot", profile.node_cache_root,
                    "STEERLAB_NODE_CACHE_ROOT", must_write=True)
    # Only a DECLARED lens library is checked: the folder is created on first
    # use, so it need not exist yet, but something above it must let this
    # engine create it. A site that names a folder it cannot write would
    # otherwise learn so from `lensLibrary.available: false`, with no reason.
    # The check says what was probed and nothing more: whether the account
    # running this engine can write there. Entries are created under that
    # account's umask, so who else may read them is the site's own setting.
    if os.environ.get("STEERLAB_LENS_LIBRARY_ROOT") and profile.lens_library_root:
        from ..jlens import lens_library
        if lens_library.writable(profile.lens_library_root):
            add("lensLibraryRoot", "ok",
                f"{profile.lens_library_root} can be written by the account "
                "running this engine", path=profile.lens_library_root)
        else:
            found, instruction = _lens_library_unwritable(
                profile.lens_library_root)
            add("lensLibraryRoot", "warn",
                f"{found}, so no lens can be added to it and "
                "`lensLibrary.available` is false",
                path=profile.lens_library_root,
                repair=_profile_repair(
                    "STEERLAB_LENS_LIBRARY_ROOT",
                    f"{instruction} If the folder itself is the wrong one, "
                    f"correct {_field('STEERLAB_LENS_LIBRARY_ROOT')}"))

    if profile.executor == "slurm":
        # All four scheduler binaries are site data (WP5 G5, audit c6-c8 —
        # some sites teach wrapper commands); check what will actually
        # run, not the raw names.
        #
        # Each check is named for what the command does, never for the
        # command: a name is the code a client matches on, and a site that
        # teaches a wrapper would otherwise have codes no other site has. The
        # roles are the keys of `scheduler.slurm.commands` in a site profile.
        from .executors import SlurmResources, scheduler_commands
        commands = scheduler_commands()
        for role, binary, variable in (
                ("submit", commands.submit, "STEERLAB_SLURM_SBATCH"),
                ("query", commands.query, "STEERLAB_SLURM_SQUEUE"),
                ("accounting", commands.accounting, "STEERLAB_SLURM_SACCT"),
                ("cancel", commands.cancel, "STEERLAB_SLURM_SCANCEL")):
            path = shutil.which(binary)
            if path:
                add(f"slurm:{role}", "ok", f"{binary}: {path}")
            else:
                add(f"slurm:{role}", "warn", f"{binary} not found on PATH",
                    repair=_profile_repair(
                        variable,
                        f"Make `{binary}` available on PATH in the shell "
                        "that starts this engine (run this check where the "
                        "scheduler's commands are installed, or load the "
                        "module that provides them). If this site uses a "
                        "command with another name for this, set "
                        f"{_field(variable)} to that name"))
        # The GPU vocabulary is declared, never assumed (audit G4/a5): naming
        # one institution's parts in the remedy is how the old default spread.
        vocabulary = SlurmResources.from_env().gpu_types
        if not vocabulary:
            add("slurm:gpuTypes", "warn",
                "STEERLAB_SLURM_GPU_TYPES is unset — this site declares no GPU "
                "vocabulary, so a typed gres cannot be validated and will be "
                "refused (the site profile's scheduler.slurm.gpus renders it)",
                # Both decoders fill the older `gpuTypes` and `gpuVRAMGB`
                # from `gpus` only where those keys are absent, and an
                # exported profile writes all three. So a file edited in
                # `gpus` alone would be imported with the older pair still
                # empty, and the repair has to say to delete them.
                repair=_profile_repair(
                    "STEERLAB_SLURM_GPU_TYPES",
                    f"List this site's GPU types in {_field('STEERLAB_SLURM_GPU_TYPES')}: "
                    "one entry for each type, with its `name` as the "
                    "scheduler spells it in `--gres` and its `vramGB` where "
                    "that is known",
                    also="An exported profile also carries the older "
                         "`gpuTypes` and `gpuVRAMGB` keys beside `gpus`: "
                         "delete those two keys from the file, and they are "
                         "filled from `gpus` when the file is imported. "
                         "Where the environment file is kept by hand, "
                         "STEERLAB_SLURM_GPU_TYPES is the names separated by "
                         "commas (`<type>,<type>`), and the memory of each "
                         "type goes in STEERLAB_SLURM_GPU_VRAM, as "
                         "`<type>:<GB>` pairs separated by commas."))
        else:
            add("slurm:gpuTypes", "ok", ", ".join(vocabulary))
        if not profile.slurm_gres:
            add("slurm:gres", "warn",
                "STEERLAB_SLURM_GRES should name a concrete GPU type from this "
                "site's vocabulary" + (f" ({', '.join(vocabulary)})" if vocabulary else ""),
                repair=_profile_repair(
                    "STEERLAB_SLURM_GRES",
                    f"Set {_field('STEERLAB_SLURM_GRES')} to the GPU request "
                    "a study job makes when it names none, as the scheduler "
                    "writes it: `gpu:<type>:1`, with a type from "
                    f"{_path('STEERLAB_SLURM_GPU_TYPES')}"))
        else:
            add("slurm:gres", "ok", profile.slurm_gres)
        # Which headers sbatch REJECTS a job without is SITE data (audit c4).
        # It used to be a hardcoded "--partition and --mem, everywhere", cited
        # to one site's training deck; a site that says so still gets the hard
        # failure, and a site that says nothing gets an honest warning instead
        # of another institution's rule.
        required = SlurmResources.from_env().required_headers
        # Only the headers the renderer emits CONDITIONALLY can be missing.
        # --ntasks, --cpus-per-task and --time are always emitted (the last
        # from the engine's own walltime default), so requiring them can never
        # fail and they are deliberately absent here.
        declared = {token: value for token, value in (
            ("partition", profile.slurm_partition),
            ("mem", profile.slurm_memory),
            ("account", os.environ.get("STEERLAB_SLURM_ACCOUNT")),
            ("gres", profile.slurm_gres),
            ("qos", os.environ.get("STEERLAB_SLURM_QOS")),
        )}
        if required:
            add("slurm:requiredHeaders", "ok", ", ".join(required))
            for token in required:
                if token in declared and not declared[token]:
                    add(f"slurm:{token}", "fail",
                        f"--{token} is declared a required sbatch header at this "
                        "site but has no value — every rendered script would be "
                        "rejected at submit time",
                        repair=_header_repair(token, required=True))
                elif token in declared:
                    add(f"slurm:{token}", "ok", declared[token])
        else:
            # An empty list reads as undeclared on both sides (the renderer
            # writes no variable for one), so a site whose sbatch requires
            # nothing has to name a header every job carries to say so.
            from .site_environment import REQUIRED_HEADER_DIRECTIVES
            names = [f"`{token}`" for token in REQUIRED_HEADER_DIRECTIVES]
            tokens = ", ".join(names[:-1]) + f", and {names[-1]}"
            add("slurm:requiredHeaders", "warn",
                "STEERLAB_SLURM_REQUIRED_HEADERS is unset — this site declares "
                "no required sbatch headers, so nothing is enforced before "
                "submit (the site profile's scheduler.slurm.requiredHeaders)",
                repair=_profile_repair(
                    "STEERLAB_SLURM_REQUIRED_HEADERS",
                    f"Set {_field('STEERLAB_SLURM_REQUIRED_HEADERS')} to the "
                    "list of headers this site's sbatch rejects a job "
                    f"without, chosen from {tokens}",
                    also="If its sbatch requires none of them, list `ntasks`, "
                         "which every job carries: an empty list reads as "
                         "undeclared. Where the environment file is kept by "
                         "hand, STEERLAB_SLURM_REQUIRED_HEADERS is the same "
                         "names separated by commas (`partition,mem`)."))
            for token in ("partition", "mem"):
                if declared[token]:
                    add(f"slurm:{token}", "ok", declared[token])
                else:
                    add(f"slurm:{token}", "warn",
                        f"--{token} is unset; declare it, or declare that this "
                        "site does not require it",
                        repair=_header_repair(token, required=False))
    else:
        add("executor", "ok", "local executor")

    # What a declared method does (`transfer_policy.require_http_transfer` and
    # both clients): `http`, like no declaration, moves bundles, evidence, and
    # lens files through this engine's own routes, and any other value refuses
    # that. So `http` names no program to look for, and the repair for an
    # undeclared method must not send a site to declare one it does not need.
    http_transfer = ("bundles, evidence, and lens files travel through this "
                     "engine's own HTTP routes")
    if profile.transfer_method == "http":
        add("transfer", "ok", f"http: {http_transfer}")
    elif profile.transfer_method:
        binary = profile.transfer_method.split()[0]
        path = shutil.which(binary)
        if path:
            add("transfer", "ok", f"{profile.transfer_method}: {path}")
        else:
            add("transfer", "warn",
                f"{profile.transfer_method}: not found on PATH",
                repair=_profile_repair(
                    "STEERLAB_TRANSFER_METHOD",
                    f"Make `{binary}` available on PATH in the shell that "
                    "starts this engine, or correct "
                    f"{_field('STEERLAB_TRANSFER_METHOD')}",
                    also="Set it to `http`, or remove it, if bundles, "
                         "evidence, and lens files should travel through "
                         "this engine's own HTTP routes: any other value "
                         "makes the engine refuse that."))
    elif profile.profile == "cluster":
        add("transfer", "warn",
            "STEERLAB_TRANSFER_METHOD is unset — this site declares no bulk "
            f"transfer method, so {http_transfer}",
            repair=_profile_repair(
                "STEERLAB_TRANSFER_METHOD",
                "Nothing needs changing if that is what this site intends. "
                "To put it on record, and end this warning, set "
                f"{_field('STEERLAB_TRANSFER_METHOD')} to `http`",
                also="Name another method, such as `rsync` or `globus`, only "
                     "if this site requires bulk files to travel outside the "
                     "engine: any value other than `http` makes the engine "
                     "refuse to send or receive bundles, evidence, and lens "
                     "files over HTTP."))

    if profile.profile == "cluster" and not os.environ.get("STEERLAB_PURGE_DAYS"):
        add("purgePolicy", "warn",
            "STEERLAB_PURGE_DAYS is unset — the purge-risk scan falls back to a "
            "30-day window, which is the engine's default and not a statement "
            "about this site; declare constraints.purgeDays so the housekeeping "
            "card quotes the real policy",
            repair=_profile_repair(
                "STEERLAB_PURGE_DAYS",
                f"Set {_field('STEERLAB_PURGE_DAYS')} to the number of days "
                "after which this site purges files nobody has touched from "
                "the workspace's storage",
                also="If this site purges nothing, there is no number to "
                     "declare: leave it unset, and read the 30-day window as "
                     "the engine's default."))

    # Audit c46. The quota command is the one number that bites on a quota'd
    # parallel filesystem; df-level free space does not. Its ABSENCE is worth a
    # word on a cluster, and its presence is worth checking before the tick
    # discovers the binary is missing.
    if profile.quota_command:
        binary = profile.quota_command.split()[0]
        path = shutil.which(binary)
        if path:
            add("quotaCommand", "ok", f"{profile.quota_command}: {path}")
        else:
            add("quotaCommand", "warn",
                f"{profile.quota_command}: {binary} not found on PATH",
                repair=_profile_repair(
                    "STEERLAB_QUOTA_COMMAND",
                    f"Make `{binary}` available on PATH in the shell that "
                    "starts this engine, or correct "
                    f"{_field('STEERLAB_QUOTA_COMMAND')} to a command that "
                    "exists on this site"))
    elif profile.profile == "cluster":
        add("quotaCommand", "warn",
            "no constraints.storage.quotaCommand — housekeeping can only report "
            "whole-filesystem df numbers, which overstate the headroom on a "
            "quota'd tier",
            repair=_profile_repair(
                "STEERLAB_QUOTA_COMMAND",
                f"Set {_field('STEERLAB_QUOTA_COMMAND')} to the command that "
                "prints this account's quota on the site's storage (the "
                "site's documentation names it; on a Lustre filesystem it is "
                "often `lfs quota -u $USER <mount point>`)",
                also="Its output is shown as it is, never parsed. A site "
                     "with no quotas can leave the field unset."))

    failures = sum(1 for c in checks if c["status"] == "fail")
    warnings = sum(1 for c in checks if c["status"] == "warn")
    return {
        "ok": failures == 0,
        "failures": failures,
        "warnings": warnings,
        "profile": profile.to_dict(),
        "checks": checks,
    }


def with_capabilities_check(report: dict[str, Any]) -> dict[str, Any]:
    """``report``, with one more failed check, ``capabilities``, when this
    engine cannot build the snapshot its capabilities route sends to every
    client. When it can, the report is returned as it is.

    A setting the snapshot cannot read (a size that is not a number, for
    one) makes that route fail for every client that connects. Until 0.9.25
    ``steerlab-server profile validate`` built the snapshot before it
    validated, so such a setting ended the command with a traceback and a
    failed bootstrap step; the command no longer prints the snapshot, so the
    question is asked here, as a check with a repair. It is the command's
    check and not ``validate_profile``'s: a running engine that answers its
    validation route has already built the snapshot, and building it costs a
    second or more where the engine's libraries have not been loaded.

    A service role the engine refuses is why the snapshot would raise, and it
    is already a failure of its own, so it is not said twice."""
    checks = list(report["checks"])
    if any(c["name"] == "serviceRole" and c["status"] == "fail" for c in checks):
        return report
    try:
        capability_snapshot()
    except Exception as exc:  # noqa: BLE001 - whatever it raises is the finding
        checks.append({
            "name": "capabilities", "status": "fail",
            "message": ("this engine cannot describe itself to a client: building "
                        f"its capability snapshot raised {type(exc).__name__}: {exc}"),
            "repair": (
                "The engine's capabilities route fails the same way for every "
                "client until this is corrected. Where the message quotes a "
                "value, a setting this engine reads cannot be used as it is "
                "written: find the value among the STEERLAB_ variables where "
                "this engine is started (`env | grep STEERLAB_` lists them in "
                "that shell), and correct it there, or in the site profile "
                "field that renders it. Where the message names a module that "
                "could not be imported, the engine's installation is "
                "incomplete: run the bootstrap again. Then run the validation "
                "again."),
        })
    else:
        # A guard, not a line of every report: a working engine's report is
        # the validation's own, check for check.
        return report
    failures = sum(1 for c in checks if c["status"] == "fail")
    warnings = sum(1 for c in checks if c["status"] == "warn")
    return {**report, "checks": checks, "failures": failures,
            "warnings": warnings, "ok": failures == 0}


def _lens_library_unwritable(path: str) -> tuple[str, str]:
    """Why `lens_library.writable` said no for ``path``: what was found, for
    the message, and what makes the probe pass, for the repair.

    The probe passes when the folder exists and can be written, or when the
    nearest thing above it that exists is a folder that can create it. Each
    way of failing that has its own repair, because `mkdir -p` answers only
    one of them: it does nothing for a file at the path, and fails for an
    account that may not write the folder above. Nothing above the path is
    named, so the sentences quote the declared path and no other."""
    from pathlib import Path
    quoted = shlex.quote(path)
    account = "the account that runs this engine"
    if os.path.exists(path):
        if not os.path.isdir(path):
            return (
                f"{path} is not a folder",
                "Something that is not a folder is at this path: move it "
                f"away and create the folder (`mkdir -p {quoted}`).")
        return (
            f"{path} cannot be written by the account running this engine",
            f"Make the folder writable for {account} (`chmod u+wx {quoted}` "
            "where that account owns it; where it does not, the site's "
            "administrators can).")
    probe = Path(path)
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    if not probe.is_dir():
        return (
            f"{path} does not exist and cannot be created, because "
            "something above it is not a folder",
            "Something that is not a folder is above this path, and `mkdir "
            f"-p {quoted}` names it in its error: move it away and create "
            "the folder.")
    return (
        f"{path} does not exist, and the account running this engine may "
        "not create it in the nearest folder above it that exists",
        f"Create the folder as an account that may (`mkdir -p {quoted}`), "
        f"and make it writable for {account}; the site's administrators can "
        "do both.")


def _check_metadata_locking(add, path: str) -> None:
    """Probe the metadata root for POSIX record locking (``fcntl.lockf`` — what
    SQLite actually uses; ``flock`` can succeed where record locking is off).
    A real acquire/release on a scratch file in the root itself, because the
    answer is a property of the MOUNT, not of the path's spelling."""
    import fcntl
    import tempfile

    if not os.path.isdir(path):
        return  # _check_root already failed it; one refusal is enough
    try:
        with tempfile.NamedTemporaryFile(dir=path, prefix=".steerlab-lock-") as handle:
            fcntl.lockf(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.lockf(handle.fileno(), fcntl.LOCK_UN)
    except OSError as exc:
        add("metadataLocking", "fail",
            f"{path} does not support POSIX record locking ({exc.strerror or exc}) "
            "and this site declares that it must — the SQLite job database will "
            "corrupt or hang there; point STEERLAB_METADATA_ROOT at a "
            "lock-capable filesystem", path=path,
            repair=_profile_repair(
                "STEERLAB_METADATA_ROOT",
                f"Set {_field('STEERLAB_METADATA_ROOT')} to a folder on a "
                "filesystem that grants POSIX record locks",
                also="The site's administrators can say which of its "
                     "filesystems does; a parallel scratch filesystem often "
                     "does not."))
        return
    add("metadataLocking", "ok", f"{path} takes POSIX record locks", path=path)


def _check_root(add, name: str, path: str, variable: str, *,
                must_write: bool) -> None:
    """One storage root: that it exists, is a folder, and, where the engine
    writes there, can be written. ``variable`` is the environment variable the
    root was read from, which names the profile field a repair corrects. The
    test is made on this machine: a folder that exists only on other nodes
    fails it here, and the repair says so."""
    quoted = shlex.quote(path)
    wrong_path = f"If the path itself is wrong, correct {_field(variable)}"
    here = ("The check looks on the machine it runs on, so a folder that "
            "exists only on other nodes is not found.")
    exists = os.path.exists(path)
    if not exists:
        add(name, "fail" if must_write else "warn", f"{path} does not exist",
            path=path,
            repair=_profile_repair(
                variable,
                f"Create the folder where this engine runs (`mkdir -p "
                f"{quoted}`). " + wrong_path, also=here))
        return
    if not os.path.isdir(path):
        add(name, "fail", f"{path} is not a directory", path=path,
            repair=_profile_repair(
                variable,
                "Something that is not a folder is at this path: move it "
                f"away and create the folder (`mkdir -p {quoted}`). "
                + wrong_path))
        return
    if must_write and not os.access(path, os.W_OK):
        add(name, "fail", f"{path} is not writable", path=path,
            repair=_profile_repair(
                variable,
                "Make the folder writable for the account that runs this "
                f"engine (`chmod u+w {quoted}` where that account owns it). "
                f"If another folder is meant, correct {_field(variable)}"))
        return
    add(name, "ok", path, path=path)
