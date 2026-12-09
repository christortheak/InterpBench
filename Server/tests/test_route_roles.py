"""The route-ownership census's gate.

``route_roles.CENSUS`` labels every HTTP route with the service role that owns
it. This file is the mechanism that keeps the label honest, in the shape
``CheckoutDependencyTests`` established for exactly this kind of table:

1. **The completeness gate, both directions.** Every route the live app serves
   must be censused, and every censused route must still exist. A new route
   cannot ship undeclared, and a declaration cannot outlive its route.
2. **Sanity, against the two things that already know something about these
   routes** — the Phase-2 client adapter (which speaks a subset that MUST be
   runner-reachable) and the WP-S privileged classification (which answers a
   different question about the same table, and should not contradict it).

3. **The contracts document, against the census and the adapter.** What
   ``docs/PORTABILITY-CONTRACTS.md`` states about either is read out of the
   document and compared, so the prose cannot fall behind the code.

**The census is enforced.** ``service_authority`` reads it at runtime: a
deployment in the runner role refuses every route censused ``workbench`` and
every route that is not censused at all, and ``test_service_authority.py``
holds that refusal. This file keeps the table itself complete and honest. See
``docs/PORTABILITY-CONTRACTS.md`` §11.
"""

from __future__ import annotations

import re
import ast
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from steerlab_server.api.app import (  # noqa: E402
    _OPEN_MUTATING_PATHS,
    _PRIVILEGED_PREFIXES,
    app,
    request_is_privileged,
)

from steerlab_server.api.route_roles import (  # noqa: E402
    BY_KEY,
    CENSUS,
    Role,
    declared_routes,
    is_runner_reachable,
    roles_for,
)

_MUTATING = ("POST", "PUT", "DELETE", "PATCH")


def _sample_path(template: str) -> str:
    """A concrete request path for a route template.

    Twin of ``test_wp_s_hardening._sample_path`` — the census is keyed on
    templates and ``request_is_privileged`` takes a real path.
    """
    return "/".join("sample" if seg.startswith("{") and seg.endswith("}") else seg
                    for seg in template.split("/"))


# ---------------------------------------------------------------------------
# 1. The completeness gate
# ---------------------------------------------------------------------------

def test_every_route_the_app_serves_is_censused():
    observed = {f"{method} {path}" for method, path in declared_routes(app)}
    declared = set(BY_KEY)

    undeclared = sorted(observed - declared)
    assert not undeclared, (
        "Routes with no declared service role: " + ", ".join(undeclared) + ". "
        "Every HTTP route has to say which role owns it — `runner` (bundle "
        "upload/inspect/submit, jobs, logs, evidence, capabilities/info, the "
        "model cache, the scheduler), `workbench` (authoring writes, the "
        "workspace switch, concept/manifest writes, server-side freeze, "
        "playground/interactive compute, catalog browsing), or `both` (really "
        "used by both today). Add an entry to route_roles.CENSUS with one line "
        "of rationale. The label is enforced: a deployment in the runner role "
        "refuses a `workbench` route, and refuses an undeclared one.")


def test_the_census_has_no_entries_for_routes_that_are_gone():
    observed = {f"{method} {path}" for method, path in declared_routes(app)}
    stale = sorted(set(BY_KEY) - observed)
    assert not stale, (
        "Census entr(ies) for routes the app no longer serves: "
        + ", ".join(stale)
        + ". Remove them — a census that describes routes that are gone stops "
          "being evidence.")


def test_the_census_declares_each_route_exactly_once():
    seen: dict[str, int] = {}
    for entry in CENSUS:
        seen[entry.key] = seen.get(entry.key, 0) + 1
    duplicates = sorted(key for key, count in seen.items() if count > 1)
    assert not duplicates, f"declared more than once: {duplicates}"


def test_every_entry_carries_a_real_rationale():
    # A census whose rationale column is empty is a list, not evidence: the
    # reason is the part a later reader needs in order to disagree with it.
    thin = [entry.key for entry in CENSUS if len(entry.why.strip()) < 30]
    assert not thin, f"entries with no usable rationale: {thin}"


def test_every_entry_uses_the_methods_and_templates_the_router_declares():
    # Guards against a census entry that is spelled plausibly but matches
    # nothing — caught by the staleness test above, but this names the likely
    # cause (a lower-case method, or a path parameter renamed).
    observed_methods = {method for method, _ in declared_routes(app)}
    wrong = [entry.key for entry in CENSUS
             if entry.method != entry.method.upper()
             or entry.method not in observed_methods]
    assert not wrong, f"entries whose method is not one the app serves: {wrong}"


# ---------------------------------------------------------------------------
# 2. Sanity — the Phase-2 client adapter
# ---------------------------------------------------------------------------
# `docs/PORTABILITY-CONTRACTS.md` §8.1 tabulates the routes the adapter speaks.
# This transport mapping excludes catalog-driven science_call actions, whose
# workbench/runner authority is checked separately by the scientific catalog gate.
# Every transport entry is a route a runner must keep answering: if
# a narrowing ever refused one, the client could not submit a bundle or bring
# evidence home, which is the whole point of the runner role.

#: The adapter's endpoint mapping, as route templates. Kept honest by
#: ``test_the_adapters_endpoint_scan_finds_nothing_undeclared`` below, which
#: reads the adapter's source rather than trusting this list.
_ADAPTER_ROUTES = (
    ("POST", "/api/science/stage"),
    ("POST", "/api/science/jobs/{job_id}/export"),
    ("POST", "/api/science/jobs/{job_id}/cleanup-plan"),
    ("POST", "/api/science/jobs/{job_id}/cleanup-apply"),
    ("POST", "/api/science/plan"),
    ("POST", "/api/science/submit"),
    ("POST", "/api/jobs/reconcile"),
    ("POST", "/api/jobs/{job_id}/resubmit"),
    ("GET", "/api/jobs/{job_id}/recovery"),
    ("POST", "/api/jobs/{job_id}/recover"),
    ("GET", "/api/models/plan"),
    ("POST", "/api/models/install"),
    ("GET", "/api/info"),
    ("GET", "/api/capabilities"),
    ("POST", "/api/bundles/upload"),
    ("POST", "/api/bundles/inspect"),
    ("POST", "/api/studies/submit-bundle"),
    ("GET", "/api/jobs"),
    ("GET", "/api/jobs/{job_id}"),
    ("GET", "/api/jobs/{job_id}/stream"),
    ("GET", "/api/jobs/{job_id}/status"),
    ("GET", "/api/jobs/{job_id}/log-tail"),
    ("POST", "/api/jobs/{job_id}/cancel"),
    ("POST", "/api/jobs/{job_id}/merge"),
    ("GET", "/api/bundles/download"),
    # The site's lens library (public issues #13 and #14): what `lens-push`
    # and `lens-status` call. A runner is where a lens sent once is kept, so
    # every one of these must stay runner-reachable.
    ("GET", "/api/lens-library/{sha}"),
    ("POST", "/api/lens-library/{sha}/begin"),
    ("PUT", "/api/lens-library/{sha}/parts/{index}"),
    ("POST", "/api/lens-library/{sha}/complete"),
    ("POST", "/api/lens-library/register"),
    ("POST", "/api/lens-library/adopt"),
    # `lens-status` reads the engine's record of one lens back. A runner
    # answers it, because a runner is where a push registers that record.
    ("GET", "/api/jlens/lenses/{lens_id}"),
)

_RUNNER_SOURCE = (Path(__file__).resolve().parent.parent
                  / "steerlab_server" / "client" / "runner.py")

#: ``"/api/jobs/{quote(job_id)}/stream"`` and ``"/api/jobs/{job_id}/stream"``
#: have to compare equal, so both sides collapse every braced segment.
_BRACED = re.compile(r"\{[^{}]*\}")


def _shape(path: str) -> str:
    return _BRACED.sub("{}", path)


@pytest.mark.parametrize("method,template", _ADAPTER_ROUTES)
def test_every_route_the_client_adapter_uses_is_runner_reachable(method, template):
    assert f"{method} {template}" in BY_KEY, (
        f"{method} {template} is used by the Phase-2 adapter and is not in "
        "the census at all")
    entry = BY_KEY[f"{method} {template}"]
    assert is_runner_reachable(method, template), (
        f"{entry.key} is censused `{entry.role.value}` but the Phase-2 client "
        "adapter calls it. A route on the upload -> submit -> jobs -> evidence "
        "path must be `runner` or `both`, or the runner role cannot do the one "
        "thing it exists for.")


def test_a_runner_answers_the_read_of_one_lens_record_and_not_the_catalog():
    """`lens-status` reads an engine's record of one lens back, and a runner
    is where a push registers it. The listing of every lens stays the
    workbench's catalog."""
    assert BY_KEY["GET /api/jlens/lenses/{lens_id}"].role is Role.BOTH
    assert is_runner_reachable("GET", "/api/jlens/lenses/{lens_id}")
    assert BY_KEY["GET /api/jlens/lenses"].role is Role.WORKBENCH
    assert not is_runner_reachable("GET", "/api/jlens/lenses")


def test_the_adapters_endpoint_scan_finds_nothing_undeclared():
    """The other direction: read the adapter and require every ``/api/`` path
    literal in it to be one of the templates above.

    A declared list alone would go stale the first time the adapter learned a
    new endpoint — which is precisely the moment this check matters.
    """
    source = _RUNNER_SOURCE.read_text(encoding="utf-8")
    found = {_shape(m) for m in re.findall(r'"(/api/[^"]*)"', source)}
    known = {_shape(template) for _, template in _ADAPTER_ROUTES}
    # A family-prefix test selects the verification timeout; it is not a route.
    # Exempt only literals actually passed to startswith, and require that the
    # prefix already contains declared endpoints. Exact request paths still gate.
    prefixes = {arg.value for node in ast.walk(ast.parse(source))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'startswith'
                for arg in node.args if isinstance(arg, ast.Constant)
                and isinstance(arg.value,str) and arg.value.endswith('/')}
    assert all(any(path.startswith(prefix) for path in known) for prefix in prefixes)
    unknown = sorted(found - known - prefixes)
    assert not unknown, (
        "The client adapter speaks /api paths that _ADAPTER_ROUTES does not "
        f"list: {unknown}. Add them there (with their method) so the census "
        "check above covers them.")
    # …and nothing in the list is fiction either.
    absent = sorted(known - found)
    assert not absent, (
        f"_ADAPTER_ROUTES names paths the adapter no longer uses: {absent}")


# ---------------------------------------------------------------------------
# 3. Sanity — against WP-S's mutating-by-default classification
# ---------------------------------------------------------------------------
# WP-S answers a DIFFERENT question about the same table ("does this need a
# bearer token?"), so the two need not agree route by route. Where they can be
# expected to agree, they are asserted; where the answer is merely interesting,
# it is pinned as an observation so a future change surfaces it.

def test_every_deliberately_open_mutating_route_is_workbench():
    # `_OPEN_MUTATING_PATHS` is the set of mutating routes WP-S judged safe to
    # leave open: no writes, no model, no caller-named paths, no spend. That
    # description cannot fit runner work — a runner route either writes into
    # its cache, spends compute, or spends a scheduler allocation. So every
    # entry should be a workbench route, and one that was not would mean
    # either the census or the allowlist is wrong.
    misfiled = []
    for template in _OPEN_MUTATING_PATHS:
        for method in _MUTATING:
            entry = BY_KEY.get(f"{method} {template}")
            if entry is not None and entry.role is not Role.WORKBENCH:
                misfiled.append(f"{entry.key} -> {entry.role.value}")
    assert not misfiled, (
        "Routes that WP-S leaves open despite being mutating, but that the "
        f"census does not call workbench: {misfiled}. An open mutating route "
        "neither writes nor spends, which is not a shape runner work takes.")


def test_every_mutating_runner_route_is_token_gated():
    # The narrowing's premise: a runner profile is a deployment reachable over
    # a network by people who are not its operator. Every mutating route it
    # keeps must already be in the privileged set, or a narrowed deployment
    # would still expose an ungated execution surface.
    ungated = [entry.key for entry in CENSUS
               if entry.role in (Role.RUNNER, Role.BOTH)
               and entry.method in _MUTATING
               and entry.path.startswith("/api/")
               and not request_is_privileged(entry.method,
                                             _sample_path(entry.path))]
    assert not ungated, (
        "Mutating routes the census keeps for the runner role that are NOT "
        f"token-gated: {ungated}.")


def test_the_read_side_privileged_prefixes_are_runner_reachable():
    # `_PRIVILEGED_PREFIXES` exists to gate the handful of READS worth naming
    # explicitly (mutations are gated by default). A read that was worth
    # naming is an operational read — the evidence download and the GPU
    # session record — never a catalog listing. Pinned as the observation it
    # is: if a future prefix gates a catalog GET, this fails and someone
    # decides deliberately.
    gated_reads = sorted(
        entry.key for entry in CENSUS
        if entry.method == "GET"
        and any(entry.path.startswith(prefix) for prefix in _PRIVILEGED_PREFIXES))
    assert gated_reads == ["GET /api/bundles/download", "GET /api/session"]
    for key in gated_reads:
        entry = BY_KEY[key]
        assert entry.role in (Role.RUNNER, Role.BOTH), (
            f"{key} is explicitly gated as a privileged READ but is censused "
            f"`{entry.role.value}`")


def _ungated_runner_reads() -> list[str]:
    """The runner-only reads under ``/api`` that WP-S does not gate."""
    return sorted(
        entry.key for entry in CENSUS
        if entry.role is Role.RUNNER
        and entry.method == "GET"
        and entry.path.startswith("/api/")
        and not request_is_privileged(entry.method, _sample_path(entry.path)))


def test_the_runner_reads_that_carry_no_token_gate_are_explicitly_censused():
    # THE TENSION, recorded rather than forced. A runner's job roster, one
    # job's record, and its log stream are the runner's entire observable
    # job-observation surface; model-cache planning is also read-only.
    # None of these is privileged under WP-S: mutating-by-default
    # gates writes, and these are reads. In practice a real runner runs in
    # TOKEN MODE, where `auth_mode == "token"` gates every /api route
    # regardless of this classification — so there is no open runner today.
    # It is worth pinning because a runner profile that narrowed the surface
    # to exactly these routes, on a deployment NOT in token mode, would be
    # serving job logs to whoever can reach the socket.
    open_reads = _ungated_runner_reads()
    # The status and log-tail reads (issue #7) are the same observation
    # surface as the log stream, answered once instead of followed.
    assert open_reads == [
        "GET /api/jobs",
        "GET /api/jobs/{job_id}",
        "GET /api/jobs/{job_id}/log-tail",
        "GET /api/jobs/{job_id}/status",
        "GET /api/jobs/{job_id}/stream",
        "GET /api/models/plan",
    ]


# ---------------------------------------------------------------------------
# 4. The shape of the census itself
# ---------------------------------------------------------------------------

def test_all_three_roles_are_actually_used():
    # A census that collapsed onto one label would pass every test above and
    # say nothing. Each role must be populated for the table to be a census.
    for role in Role:
        assert roles_for(role), f"no route is censused {role.value}"


def test_the_census_covers_the_whole_app_and_is_not_a_sample():
    # The count is not pinned to a literal (routes come and go, and the
    # completeness gate is the real check) — but the census and the app must
    # be the same size, which is the same statement said arithmetically.
    assert len(CENSUS) == len(declared_routes(app))


def test_the_census_is_the_runtime_authority_source():
    from steerlab_server.api.service_authority import role_for_request
    for entry in CENSUS:
        # Literal templates also exercise each method's declaration lookup.
        assert role_for_request(entry.method, entry.path) == entry.role


# ---------------------------------------------------------------------------
# 5. What the contracts document says about the census
# ---------------------------------------------------------------------------
# `docs/PORTABILITY-CONTRACTS.md` §11 states the census's size and names the
# runner reads that carry no token gate, and §8.1 tabulates the routes the
# adapter speaks. Each statement fell behind the code once (the document said
# 133 routes when the census had 166), so they are read out of the document
# and compared here. The numbers stay in the document alone: this file still
# pins no literal count.

_CONTRACTS = (Path(__file__).resolve().parent.parent.parent
              / "docs" / "PORTABILITY-CONTRACTS.md")

#: The line in §11.1 that states the census's size, in the wording the
#: document uses: ``**N routes: N `runner`, N `workbench`, N `both`.**``
_STATED_COUNTS = re.compile(
    r"^\*\*(\d+) routes: (\d+) `runner`, (\d+) `workbench`, (\d+) `both`\.\*\*$",
    re.MULTILINE)


def _contracts_section(number: str) -> str:
    """One numbered section of the contracts document: its heading, up to the
    next heading at the same depth or above."""
    lines = _CONTRACTS.read_text(encoding="utf-8").splitlines()
    heading = re.compile(rf"(#+) {re.escape(number)}[. ]")
    start = next((index for index, line in enumerate(lines)
                  if heading.match(line)), None)
    assert start is not None, (
        f"docs/PORTABILITY-CONTRACTS.md has no section numbered {number}")
    depth = len(heading.match(lines[start]).group(1))
    end = next((index for index in range(start + 1, len(lines))
                if re.match(rf"#{{1,{depth}}} ", lines[index])), len(lines))
    return "\n".join(lines[start:end])


def test_the_portability_contracts_state_the_census_counts():
    stated = _STATED_COUNTS.findall(_contracts_section("11.1"))
    assert len(stated) == 1, (
        "docs/PORTABILITY-CONTRACTS.md §11.1 should state the census's size "
        "once, on a line of the form **N routes: N `runner`, N `workbench`, "
        f"N `both`.** Found {len(stated)} such lines.")
    documented = tuple(int(number) for number in stated[0])
    census = (len(CENSUS), len(roles_for(Role.RUNNER)),
              len(roles_for(Role.WORKBENCH)), len(roles_for(Role.BOTH)))
    assert documented == census, (
        "docs/PORTABILITY-CONTRACTS.md §11.1 states {} routes: {} runner, {} "
        "workbench, {} both. The census has {} routes: {} runner, {} "
        "workbench, {} both. Edit that line in the document, and read the "
        "rest of §11 for anything else the changed routes made stale."
        .format(*documented, *census))


def test_the_ungated_runner_reads_are_each_named_in_the_contracts():
    # Whitespace is collapsed so a route survives the paragraph being
    # re-wrapped between its method and its path.
    section = " ".join(_contracts_section("11.3").split())
    unnamed = [key for key in _ungated_runner_reads()
               if f"`{key}`" not in section]
    assert not unnamed, (
        "docs/PORTABILITY-CONTRACTS.md §11.3 records the runner reads that "
        f"carry no token gate, and does not name: {unnamed}. Name each one "
        "there, written as the census writes it, and say why it joined.")


def test_the_contracts_tabulate_the_routes_the_adapter_speaks():
    # §8.1 tabulates the adapter's routes, and fell 19 routes behind it. The
    # document writes a path parameter its own way (`{id}` for the census's
    # `{job_id}`) and may follow a path with a query string, so both sides
    # collapse every braced segment and a path ends at its `?`.
    section = _shape(" ".join(_contracts_section("8.1").split()))
    tabulated = set(re.findall(
        r"`(GET|POST|PUT|DELETE|PATCH) (/api/[^`?\s]*)", section))
    spoken = {(method, _shape(template)) for method, template in _ADAPTER_ROUTES}
    missing = sorted(f"{method} {path}" for method, path in spoken - tabulated)
    assert not missing, (
        "docs/PORTABILITY-CONTRACTS.md §8.1 does not tabulate these routes "
        f"the client adapter speaks: {missing}. Add a row for each: the "
        "adapter method, the route, and what it sends and gets back.")
    # …and the tables name nothing the adapter does not speak.
    fiction = sorted(f"{method} {path}" for method, path in tabulated - spoken)
    assert not fiction, (
        "docs/PORTABILITY-CONTRACTS.md §8.1 tabulates routes the client "
        f"adapter does not speak: {fiction}. Remove those rows, or add the "
        "routes to _ADAPTER_ROUTES if the adapter has learned them.")
