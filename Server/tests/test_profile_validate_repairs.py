"""`profile validate` names what it found and how to repair it (public issue
#19).

`steerlab-cli cluster validate` used to answer "passed with 5 warning(s)" and
nothing else. The engine knew each warning; the client reported the count.
The repair half was not written anywhere. These tests hold three things:

- every check that does not pass carries a `repair`, in the JSON form and
  under its line in the text form, and a check that passes carries none;
- a repair that names a site-profile field names the field that really
  renders the variable the check read. This is tested by changing the field
  in a committed profile and reading the variable out of the renderer, so a
  field cannot be misnamed;
- a repair does not send a site somewhere it should not go (the transfer
  method is the case that matters: declaring one other than `http` turns the
  engine's own transfers off).
"""

import ast
import fcntl
import json
import os
import re
from pathlib import Path

import pytest

import golden_files
from steerlab_server import cli
from steerlab_server.api import profile as profile_module
from steerlab_server.api import site_environment
from steerlab_server.api.profile import (
    PROFILE_FIELDS, PROFILE_ROUTE, capability_snapshot, validate_profile)
from steerlab_server.api.site_profile import ClusterSiteProfile


FIXTURES = (Path(__file__).resolve().parent.parent.parent
            / "prompts" / "fixtures" / "cluster-site-profile")

#: Every variable `validate_profile` reads, cleared before each test so that a
#: developer's own sourced site environment cannot change what is asserted.
_VARIABLES = (
    "STEERLAB_SERVER_PROFILE", "STEERLAB_LAUNCH_TOPOLOGY", "STEERLAB_BIND",
    "STEERLAB_AUTH_MODE", "STEERLAB_AUTH_TOKEN", "STEERLAB_EXECUTOR",
    "STEERLAB_SERVER_ROLE", "STEERLAB_SERVICE_ROLE", "STEERLAB_ROOT",
    "STEERLAB_METADATA_ROOT", "STEERLAB_RUN_ROOT", "STEERLAB_ASSET_ROOT",
    "STEERLAB_ARCHIVE_ROOT", "STEERLAB_NODE_CACHE_ROOT",
    "STEERLAB_LENS_LIBRARY_ROOT", "STEERLAB_METADATA_REQUIRES_LOCAL_FS",
    "STEERLAB_TRANSFER_METHOD", "STEERLAB_QUOTA_COMMAND", "STEERLAB_PURGE_DAYS",
    "STEERLAB_SLURM_PARTITION", "STEERLAB_SLURM_GRES", "STEERLAB_SLURM_MEMORY",
    "STEERLAB_SLURM_ACCOUNT", "STEERLAB_SLURM_QOS",
    "STEERLAB_SLURM_GPU_TYPES", "STEERLAB_SLURM_REQUIRED_HEADERS",
    "STEERLAB_SLURM_SBATCH", "STEERLAB_SLURM_SQUEUE", "STEERLAB_SLURM_SACCT",
    "STEERLAB_SLURM_SCANCEL", "SLURM_JOB_ID",
)

#: Scheduler command names no machine has, so the four checks warn wherever
#: the suite runs (a development machine may have Slurm installed).
_ABSENT_COMMANDS = {
    "STEERLAB_SLURM_SBATCH": "steerlab-test-no-sbatch",
    "STEERLAB_SLURM_SQUEUE": "steerlab-test-no-squeue",
    "STEERLAB_SLURM_SACCT": "steerlab-test-no-sacct",
    "STEERLAB_SLURM_SCANCEL": "steerlab-test-no-scancel",
}


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A workspace and a metadata folder that exist, and nothing else set."""
    for name in _VARIABLES:
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "workspace"
    root.mkdir()
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    monkeypatch.setenv("STEERLAB_ROOT", str(root))
    monkeypatch.setenv("STEERLAB_METADATA_ROOT", str(metadata))
    return tmp_path


def _checks(status=None):
    checks = validate_profile()["checks"]
    return [c for c in checks if status is None or c["status"] == status]


def _one(name, status):
    matches = [c for c in validate_profile()["checks"]
               if c["name"] == name and c["status"] == status]
    assert len(matches) == 1, (name, status, validate_profile()["checks"])
    return matches[0]


def _undeclared_cluster_site(monkeypatch):
    """A cluster site whose environment declares almost nothing: the shape a
    neutral profile renders, and the one that raises the most warnings."""
    monkeypatch.setenv("STEERLAB_SERVER_PROFILE", "cluster")
    monkeypatch.setenv("STEERLAB_EXECUTOR", "slurm")
    for name, command in _ABSENT_COMMANDS.items():
        monkeypatch.setenv(name, command)


# --- every check that does not pass says how to repair it -----------------------


def test_every_warning_and_failure_of_an_undeclared_cluster_site_has_a_repair(
        site, monkeypatch):
    _undeclared_cluster_site(monkeypatch)
    report = validate_profile()
    found = {(c["name"], c["status"]) for c in report["checks"]
             if c["status"] != "ok"}
    assert found == {
        ("auth", "warn"), ("runRoot", "fail"), ("assetRoot", "warn"),
        ("slurm:steerlab-test-no-sbatch", "warn"),
        ("slurm:steerlab-test-no-squeue", "warn"),
        ("slurm:steerlab-test-no-sacct", "warn"),
        ("slurm:steerlab-test-no-scancel", "warn"),
        ("slurm:gpuTypes", "warn"), ("slurm:gres", "warn"),
        ("slurm:requiredHeaders", "warn"), ("slurm:partition", "warn"),
        ("slurm:mem", "warn"), ("transfer", "warn"), ("purgePolicy", "warn"),
        ("quotaCommand", "warn"),
    }
    for check in report["checks"]:
        if check["status"] == "ok":
            assert "repair" not in check, check
        else:
            assert check["repair"].strip(), check
            # A repair is a sentence to act on, never the finding said twice.
            assert check["repair"] != check["message"], check
    assert report["warnings"] == 14 and report["failures"] == 1
    assert report["ok"] is False


def test_the_five_warnings_of_a_site_on_the_built_in_environment_file(
        site, monkeypatch):
    """The reporting site's own case: the environment file `bootstrap.sh`
    writes when no profile is rendered, validated from a login shell. Its
    five warnings are the five the issue could not name."""
    monkeypatch.setenv("STEERLAB_SERVER_PROFILE", "cluster")
    monkeypatch.setenv("STEERLAB_EXECUTOR", "slurm")
    monkeypatch.setenv("STEERLAB_RUN_ROOT", str(site / "workspace"))
    monkeypatch.setenv("STEERLAB_SLURM_PARTITION", "gpu_p")
    monkeypatch.setenv("STEERLAB_SLURM_GRES", "gpu:A100:1")
    monkeypatch.setenv("STEERLAB_SLURM_MEMORY", "80G")
    monkeypatch.setenv("STEERLAB_SLURM_GPU_TYPES", "A100,H100,L4")
    monkeypatch.setenv("STEERLAB_PURGE_DAYS", "30")
    monkeypatch.setenv("STEERLAB_AUTH_TOKEN", "a-token-for-this-test")
    for name in _ABSENT_COMMANDS:
        monkeypatch.setenv(name, "true")     # on PATH everywhere
    report = validate_profile()
    warnings = {c["name"]: c for c in report["checks"] if c["status"] == "warn"}
    assert sorted(warnings) == [
        "assetRoot", "auth", "quotaCommand", "slurm:requiredHeaders", "transfer"]
    assert report["ok"] is True and report["warnings"] == 5
    assert "constraints.storageRoots.asset" in warnings["assetRoot"]["repair"]
    assert "STEERLAB_ASSET_ROOT" in warnings["assetRoot"]["repair"]
    assert "constraints.storage.quotaCommand" in warnings["quotaCommand"]["repair"]
    assert "scheduler.slurm.requiredHeaders" in (
        warnings["slurm:requiredHeaders"]["repair"])
    assert "policy.transferMethod" in warnings["transfer"]["repair"]
    # The auth warning is about an environment the engine is not served from,
    # and its repair says that nothing needs changing there.
    assert warnings["auth"]["repair"].startswith("Nothing needs changing")


def test_a_required_header_with_no_value_names_its_field_and_the_way_out(
        site, monkeypatch):
    _undeclared_cluster_site(monkeypatch)
    monkeypatch.setenv("STEERLAB_SLURM_REQUIRED_HEADERS",
                       "partition,mem,account,gres,qos,ntasks")
    expected = {
        "partition": ("scheduler.slurm.defaultPartition", "STEERLAB_SLURM_PARTITION"),
        "mem": ("scheduler.slurm.jobDefaults.memory", "STEERLAB_SLURM_MEMORY"),
        "account": ("scheduler.slurm.account", "STEERLAB_SLURM_ACCOUNT"),
        "gres": ("scheduler.slurm.defaultGres", "STEERLAB_SLURM_GRES"),
        "qos": ("scheduler.slurm.qos", "STEERLAB_SLURM_QOS"),
    }
    for token, (field, variable) in expected.items():
        repair = _one(f"slurm:{token}", "fail")["repair"]
        assert f"`{field}`" in repair and variable in repair
        assert f"remove `{token}` from `scheduler.slurm.requiredHeaders`" in repair


def test_an_unset_header_on_a_site_that_requires_none_says_how_to_say_so(
        site, monkeypatch):
    _undeclared_cluster_site(monkeypatch)
    partition = _one("slurm:partition", "warn")["repair"]
    assert "`scheduler.slurm.defaultPartition`" in partition
    assert "leave `partition` out" in partition
    headers = _one("slurm:requiredHeaders", "warn")["repair"]
    # The vocabulary is the renderer's own, and the way to declare "none" is
    # true: `ntasks` is carried by every job, and an empty list is not written.
    for token in site_environment.REQUIRED_HEADER_DIRECTIVES:
        assert f"`{token}`" in headers
    assert "list `ntasks`" in headers
    monkeypatch.setenv("STEERLAB_SLURM_REQUIRED_HEADERS", "ntasks")
    names = {c["name"]: c["status"] for c in validate_profile()["checks"]}
    assert names["slurm:requiredHeaders"] == "ok"
    assert "slurm:partition" not in names and "slurm:mem" not in names


def test_the_bind_and_token_checks_have_repairs(site, monkeypatch):
    monkeypatch.setenv("STEERLAB_SERVER_PROFILE", "cluster")
    monkeypatch.setenv("STEERLAB_RUN_ROOT", str(site / "workspace"))
    monkeypatch.setenv("STEERLAB_BIND", "0.0.0.0")
    assert "127.0.0.1" in _one("bind", "fail")["repair"]
    monkeypatch.setenv("STEERLAB_AUTH_MODE", "token")
    token = _one("auth", "fail")["repair"]
    assert "environment.tokenFilePath" in token and "openssl rand" in token
    assert "Never write the token itself" in token
    monkeypatch.setenv("STEERLAB_LAUNCH_TOPOLOGY", "batch")
    monkeypatch.setenv("STEERLAB_AUTH_TOKEN", "a-token-for-this-test")
    assert _one("bind", "warn")["repair"].startswith("Nothing in SteerLab needs")


def test_an_auth_mode_set_to_none_on_purpose_is_told_to_change(site, monkeypatch):
    monkeypatch.setenv("STEERLAB_SERVER_PROFILE", "cluster")
    monkeypatch.setenv("STEERLAB_RUN_ROOT", str(site / "workspace"))
    unset = _one("auth", "warn")["repair"]
    monkeypatch.setenv("STEERLAB_AUTH_MODE", "none")
    declared = _one("auth", "warn")["repair"]
    assert unset.startswith("Nothing needs changing")
    assert declared.startswith("Set STEERLAB_AUTH_MODE to `token`")


def test_each_way_a_storage_root_fails_has_its_own_repair(site, monkeypatch):
    monkeypatch.setenv("STEERLAB_SERVER_PROFILE", "cluster")
    runs = site / "runs"
    monkeypatch.setenv("STEERLAB_RUN_ROOT", str(runs))
    missing = _one("runRoot", "fail")
    assert missing["message"].endswith("does not exist")
    assert f"mkdir -p {runs}" in missing["repair"]
    assert "`constraints.storageRoots.run`" in missing["repair"]
    assert "STEERLAB_RUN_ROOT" in missing["repair"]

    runs.write_text("a file where the folder should be")
    assert "not a folder" in _one("runRoot", "fail")["repair"]

    runs.unlink()
    runs.mkdir()
    runs.chmod(0o500)
    try:
        if os.access(runs, os.W_OK):
            pytest.skip("this account writes any folder (running as root)")
        unwritable = _one("runRoot", "fail")
        assert unwritable["message"].endswith("is not writable")
        assert f"chmod u+w {runs}" in unwritable["repair"]
    finally:
        runs.chmod(0o700)


def test_the_roots_that_only_warn_when_missing_have_repairs(site, monkeypatch):
    for variable, name, field in (
            ("STEERLAB_ROOT", "workspaceRoot", "constraints.storageRoots.workspace"),
            ("STEERLAB_ASSET_ROOT", "assetRoot", "constraints.storageRoots.asset"),
            ("STEERLAB_ARCHIVE_ROOT", "archiveRoot", "constraints.storageRoots.archive")):
        monkeypatch.setenv(variable, str(site / f"no-{name}"))
        repair = _one(name, "warn")["repair"]
        assert f"`{field}`" in repair and variable in repair
    monkeypatch.setenv("STEERLAB_NODE_CACHE_ROOT", str(site / "no-cache"))
    cache = _one("nodeCacheRoot", "fail")["repair"]
    assert "`constraints.storageRoots.nodeCache`" in cache
    # A folder on other nodes only is the likely cause, and the repair says so.
    assert "exists only on other nodes" in cache


def test_a_metadata_folder_that_cannot_lock_names_the_field_to_move(
        site, monkeypatch):
    monkeypatch.setenv("STEERLAB_METADATA_REQUIRES_LOCAL_FS", "1")

    def refuse(*_args, **_kwargs):
        raise OSError(37, "No locks available")
    monkeypatch.setattr(fcntl, "lockf", refuse)
    repair = _one("metadataLocking", "fail")["repair"]
    assert "`constraints.storageRoots.metadata`" in repair
    assert "STEERLAB_METADATA_ROOT" in repair


def test_a_lens_library_that_cannot_be_written_has_a_repair(site, monkeypatch):
    blocked = site / "blocked"
    blocked.write_text("not a folder")
    monkeypatch.setenv("STEERLAB_LENS_LIBRARY_ROOT", str(blocked / "lenses"))
    check = _one("lensLibraryRoot", "warn")
    # The finding and the repair are two fields now: the message says what
    # was found, and the instruction it used to end with is the repair.
    assert "cannot be written" in check["message"]
    assert "Create the folder" not in check["message"]
    assert "`constraints.storageRoots.lensLibrary`" in check["repair"]


def test_a_declared_command_that_is_not_installed_has_a_repair(site, monkeypatch):
    monkeypatch.setenv("STEERLAB_SERVER_PROFILE", "cluster")
    monkeypatch.setenv("STEERLAB_RUN_ROOT", str(site / "workspace"))
    monkeypatch.setenv("STEERLAB_QUOTA_COMMAND", "steerlab-test-no-quota -u me")
    quota = _one("quotaCommand", "warn")["repair"]
    assert "`constraints.storage.quotaCommand`" in quota
    assert "`steerlab-test-no-quota`" in quota
    monkeypatch.setenv("STEERLAB_TRANSFER_METHOD", "steerlab-test-no-transfer")
    transfer = _one("transfer", "warn")["repair"]
    assert "`policy.transferMethod`" in transfer
    assert "`steerlab-test-no-transfer`" in transfer


# --- the transfer repair does not turn the engine's own transfers off ---------


def test_the_transfer_repair_keeps_http_transfer_and_ends_the_warning(
        site, monkeypatch):
    """Declaring a method other than `http` makes the engine and both clients
    refuse HTTP transfer of bundles, evidence, and lens files. The old
    sentence ("set STEERLAB_TRANSFER_METHOD for bulk artifact movement") sent
    a site there. The repair names `http`, and `http` then passes: it names
    no program to find on PATH."""
    monkeypatch.setenv("STEERLAB_SERVER_PROFILE", "cluster")
    monkeypatch.setenv("STEERLAB_RUN_ROOT", str(site / "workspace"))
    check = _one("transfer", "warn")
    assert "STEERLAB_TRANSFER_METHOD is unset" in check["message"]
    assert "to `http`" in check["repair"]
    assert "any value other than `http`" in check["repair"]
    assert capability_snapshot()["remoteStudy"]["httpTransfer"] is True

    monkeypatch.setenv("STEERLAB_TRANSFER_METHOD", "http")
    passed = _one("transfer", "ok")
    assert passed["message"].startswith("http: ")
    assert capability_snapshot()["remoteStudy"]["httpTransfer"] is True

    # What the repair warns about is true of this engine.
    monkeypatch.setenv("STEERLAB_TRANSFER_METHOD", "true")
    assert _one("transfer", "ok")
    assert capability_snapshot()["remoteStudy"]["httpTransfer"] is False
    assert capability_snapshot()["remoteStudy"]["externalTransferRequired"] is True


# --- a repair names the field that really renders the variable ----------------


def _set_path(document: dict, path: str, value) -> None:
    parts = path.split(".")
    for part in parts[:-1]:
        document = document.setdefault(part, {})
    document[parts[-1]] = value


#: A value of the field's own shape that the fixture does not already use.
_SENTINELS = {
    "scheduler.slurm.gpus": ([{"name": "ZZ9", "vramGB": 12}], "ZZ9"),
    "scheduler.slurm.requiredHeaders": (["qos"], "qos"),
    "scheduler.slurm.defaultGres": ("gpu:ZZ9:1", "gpu:ZZ9:1"),
    "constraints.purgeDays": (77, "77"),
}


@pytest.mark.parametrize("variable", sorted(PROFILE_FIELDS))
def test_the_field_a_repair_names_is_the_one_that_renders_the_variable(variable):
    field = PROFILE_FIELDS[variable]
    document = json.loads((FIXTURES / "v2-maximal.json").read_text())
    value, rendered = _SENTINELS.get(field, ("zz-sentinel-9", "zz-sentinel-9"))
    before = site_environment.resolved_environment(
        ClusterSiteProfile.decode_json(json.dumps(document)))
    assert rendered not in before.get(variable, ""), (variable, before.get(variable))
    _set_path(document, field, value)
    after = site_environment.resolved_environment(
        ClusterSiteProfile.decode_json(json.dumps(document)))
    assert rendered in after[variable], (field, variable, after.get(variable))
    # And nothing else moved: the field renders this variable and no other,
    # except the GPU table that is rendered beside the GPU types.
    changed = {key for key in set(before) | set(after)
               if before.get(key) != after.get(key)}
    assert changed - {"STEERLAB_SLURM_GPU_VRAM"} == {variable}, changed


def test_the_token_file_field_is_the_one_the_environment_file_reads():
    document = json.loads((FIXTURES / "v2-maximal.json").read_text())
    _set_path(document, "environment.tokenFilePath", "$HOME/.zz-sentinel-token")
    rendered = site_environment.resolved_environment(
        ClusterSiteProfile.decode_json(json.dumps(document)))
    assert ".zz-sentinel-token" in rendered["STEERLAB_AUTH_TOKEN"]


def _collected_repairs(site, monkeypatch) -> list[str]:
    """Every repair the scenarios above can raise, gathered in one place."""
    repairs: list[str] = []

    def collect():
        repairs.extend(c["repair"] for c in _checks() if c["status"] != "ok")

    _undeclared_cluster_site(monkeypatch)
    collect()
    monkeypatch.setenv("STEERLAB_SLURM_REQUIRED_HEADERS",
                       "partition,mem,account,gres,qos")
    monkeypatch.setenv("STEERLAB_BIND", "0.0.0.0")
    monkeypatch.setenv("STEERLAB_AUTH_MODE", "token")
    monkeypatch.setenv("STEERLAB_QUOTA_COMMAND", "steerlab-test-no-quota")
    monkeypatch.setenv("STEERLAB_TRANSFER_METHOD", "steerlab-test-no-transfer")
    monkeypatch.setenv("STEERLAB_METADATA_ROOT", str(site / "no-metadata"))
    for variable in ("STEERLAB_ROOT", "STEERLAB_RUN_ROOT", "STEERLAB_ASSET_ROOT",
                     "STEERLAB_ARCHIVE_ROOT", "STEERLAB_NODE_CACHE_ROOT"):
        monkeypatch.setenv(variable, str(site / f"no-{variable.lower()}"))
    blocked = site / "blocked"
    blocked.write_text("not a folder")
    monkeypatch.setenv("STEERLAB_LENS_LIBRARY_ROOT", str(blocked / "lenses"))
    collect()
    return repairs


def test_every_profile_field_a_repair_names_exists_in_a_committed_profile(
        site, monkeypatch):
    """No field name is a guess: each dotted path a repair puts in backticks
    is a key that a committed profile fixture carries."""
    documents = [json.loads((FIXTURES / f"{name}.json").read_text())
                 for name in ("v2-maximal", "v2-lens-library")]

    def exists(path: str) -> bool:
        for document in documents:
            node = document
            for part in path.split("."):
                if not isinstance(node, dict) or part not in node:
                    break
                node = node[part]
            else:
                return True
        return False

    named: set[str] = set()
    for repair in _collected_repairs(site, monkeypatch):
        named.update(re.findall(
            r"`((?:constraints|scheduler|policy|environment)\.[A-Za-z.]+)`",
            repair))
    for path in sorted(named):
        assert exists(path), f"a repair names `{path}`, which no profile carries"
    # Every field in the table is one some repair names, and a repair names
    # no field outside it (the token file is the one field a repair names
    # that renders no variable of its own name; it has its own test above).
    assert named == set(PROFILE_FIELDS.values()) | {"environment.tokenFilePath"}


def test_every_repair_that_names_a_profile_field_says_how_it_reaches_the_site(
        site, monkeypatch):
    """Each such repair ends with the route, so it can be carried out as it
    is written, and its check names the route in `repairRoute`, so a reader
    printing several can print it once."""
    _collected_repairs(site, monkeypatch)       # leaves the widest scenario set
    routed = 0
    for check in _checks():
        if check["status"] == "ok":
            assert "repairRoute" not in check
            continue
        names_a_field = ("in the site profile" in check["repair"]
                         and "tokenFilePath" not in check["repair"])
        assert check["repair"].endswith(PROFILE_ROUTE) == names_a_field, check
        assert (check.get("repairRoute") == PROFILE_ROUTE) == names_a_field, check
        routed += names_a_field
    assert routed >= 10
    # The route names commands that exist, with the flags they take.
    for words in ("cluster sites export --site <id> --out <file>",
                  "cluster sites import <file> --force",
                  "cluster bootstrap plan --site <id>"):
        assert words in PROFILE_ROUTE


def test_no_check_can_warn_or_fail_without_a_repair():
    """Structural: every `add(...)` in the validation whose status is not the
    constant "ok" passes `repair=`. A check added later without one fails
    here, before any site meets a warning it cannot act on."""
    tree = ast.parse(Path(profile_module.__file__).read_text(encoding="utf-8"))
    functions = {node.name: node for node in ast.walk(tree)
                 if isinstance(node, ast.FunctionDef)}
    seen = 0
    for name in ("validate_profile", "_check_root", "_check_metadata_locking"):
        for call in ast.walk(functions[name]):
            if not (isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name) and call.func.id == "add"):
                continue
            status = call.args[1]
            if isinstance(status, ast.Constant) and status.value == "ok":
                assert not any(k.arg == "repair" for k in call.keywords)
                continue
            seen += 1
            assert any(k.arg == "repair" for k in call.keywords), (
                f"{name}: line {call.lineno} can warn or fail and gives no repair")
    assert seen >= 20


# --- the command: one report, said two ways -----------------------------------


def test_the_json_form_carries_each_check_with_its_repair(site, monkeypatch, capsys):
    _undeclared_cluster_site(monkeypatch)
    assert cli.main(["profile", "validate", "--json"]) == 1
    printed = capsys.readouterr().out
    report = json.loads(printed)
    assert report["ok"] is False
    for check in report["checks"]:
        assert set(check) <= {"name", "status", "message", "path", "repair",
                              "repairRoute"}
        assert ("repair" in check) == (check["status"] != "ok")
    # One document and nothing else, so a reader can find it in a login
    # shell's output by its first and last lines.
    assert printed.splitlines()[0] == "{" and printed.splitlines()[-1] == "}"
    assert report == validate_profile()


def test_the_text_form_prints_each_repair_under_its_check(site, monkeypatch, capsys):
    _undeclared_cluster_site(monkeypatch)
    assert cli.main(["profile", "validate"]) == 1
    lines = capsys.readouterr().out.splitlines()
    report = validate_profile()
    assert lines == cli.profile_validation_lines(report)
    assert lines[-1] == "1 failure(s), 14 warning(s)"
    # The route is printed once, after the checks, and under no check.
    assert lines[-2] == PROFILE_ROUTE and lines.count(PROFILE_ROUTE) == 1
    by_name = {c["name"]: c for c in report["checks"]}
    for index, line in enumerate(lines[:-2]):
        first = line.split(" ", 1)[0]
        if first in ("WARN", "FAIL"):
            name = line.split()[1].rstrip(":")
            said = lines[index + 1]
            assert said.startswith("     repair: "), line
            assert PROFILE_ROUTE not in said
            # What is printed under the check and the route after the checks
            # are, together, the whole repair.
            whole = by_name[name]["repair"]
            printed = said[len("     repair: "):]
            assert whole in (printed, f"{printed} {PROFILE_ROUTE}"), line
        elif first == "OK":
            assert not lines[index + 1].startswith("     repair: "), line
        else:
            # A repair line begins with spaces, so a reader that classifies
            # lines by their first word reads it as neither.
            assert line.startswith("     repair: "), line


def test_a_passing_validation_exits_zero_and_prints_no_repair(site, capsys):
    assert cli.main(["profile", "validate"]) == 0
    out = capsys.readouterr().out
    assert "repair:" not in out and out.splitlines()[-1] == "0 failure(s), 0 warning(s)"


# --- the report the Mac client reads ------------------------------------------

CROSS_ENGINE_FIXTURE = os.path.join(
    golden_files.REPO, "Tests", "Fixtures", "cross-engine",
    "profile-validate-report.json")

#: A cluster site that declares almost nothing, on paths no machine has, so
#: the report is the same wherever it is made.
_FIXTURE_ENVIRONMENT = {
    "STEERLAB_SERVER_PROFILE": "cluster",
    "STEERLAB_EXECUTOR": "slurm",
    "STEERLAB_ROOT": "/steerlab-fixture-site/workspace",
    "STEERLAB_METADATA_ROOT": "/steerlab-fixture-site/metadata",
    "STEERLAB_ARCHIVE_ROOT": "/steerlab-fixture-site/archive",
    "STEERLAB_PURGE_DAYS": "30",
    **_ABSENT_COMMANDS,
}


def test_the_report_the_mac_client_reads_is_the_committed_one(
        site, monkeypatch, capsys):
    """`Tests/Fixtures/cross-engine/profile-validate-report.json` is what
    `steerlab-cli cluster validate` is tested against (Swift twin:
    `ClusterProfileValidationTests`): the report as `--json` prints it, and
    the same report as the text form prints it, which the Mac client
    reproduces for a transcript. A change to either form fails here until the
    fixture, and so the Swift suite, has seen it."""
    for name, value in _FIXTURE_ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    assert cli.main(["profile", "validate", "--json"]) == 1
    printed = capsys.readouterr().out
    assert cli.main(["profile", "validate"]) == 1
    text = capsys.readouterr().out
    report = json.loads(printed)
    # Every shape the Mac client has to read is in it: a check that passed, a
    # warning whose repair ends with the route, one whose repair does not, a
    # failure, and checks that are about a path.
    shapes = {(c["status"], "repairRoute" in c, "path" in c)
              for c in report["checks"]}
    assert {("ok", False, False), ("warn", True, False), ("warn", False, False),
            ("warn", True, True), ("fail", True, True),
            ("fail", True, False)} <= shapes, shapes
    assert report == validate_profile()
    # `printed` is the report as `--json` prints it, line for line (the Mac
    # client finds the document among a login shell's lines by its first and
    # last), and `textLines` is the same report in the text form.
    written = json.dumps({
        "environment": _FIXTURE_ENVIRONMENT,
        "printed": printed.splitlines(),
        "textLines": text.splitlines(),
    }, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    golden_files.check(
        CROSS_ENGINE_FIXTURE, written, variable=golden_files.CROSS_ENGINE,
        test_file="tests/test_profile_validate_repairs.py",
        label="profile-validate-report.json")
