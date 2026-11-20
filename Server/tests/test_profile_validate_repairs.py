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

#: What the validation reads that is not spelled `STEERLAB_…`. Every variable
#: that is spelled so is cleared before each test, whatever it is: the report
#: carries the whole resolved profile, so a variable a developer's shell
#: happens to export (a sourced site environment file sets dozens) would
#: otherwise change what is asserted, and what the committed fixture holds.
_OTHER_VARIABLES = ("SLURM_JOB_ID",)

#: The variables that ask a test to rewrite a committed fixture. They are the
#: suite's own, never the engine's, and clearing them would make the fixture
#: impossible to regenerate.
_SUITE_VARIABLES = (golden_files.CLI_ENVELOPES, golden_files.CROSS_ENGINE)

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
    for name in list(os.environ):
        if name.startswith("STEERLAB_") and name not in _SUITE_VARIABLES:
            monkeypatch.delenv(name)
    for name in _OTHER_VARIABLES:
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
        ("runRoot", "fail"),
        ("slurm:submit", "warn"), ("slurm:query", "warn"),
        ("slurm:accounting", "warn"), ("slurm:cancel", "warn"),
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
    assert report["warnings"] == 12 and report["failures"] == 1
    assert report["ok"] is False


def _built_in_environment_file_site(site, monkeypatch):
    """The reporting site's own case: the environment file `bootstrap.sh`
    writes when no profile is rendered, validated from a login shell."""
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


def test_the_three_warnings_of_a_site_on_the_built_in_environment_file(
        site, monkeypatch):
    """The issue's site had five warnings nobody could name. Two of them said
    "nothing needs changing" in their repairs (the auth mode the environment
    file never sets, and an asset root the engine does not need), which meant
    the validation could never pass. Those are now things that are so, not
    warnings; the three that remain each ask for something."""
    _built_in_environment_file_site(site, monkeypatch)
    report = validate_profile()
    warnings = {c["name"]: c for c in report["checks"] if c["status"] == "warn"}
    assert sorted(warnings) == ["quotaCommand", "slurm:requiredHeaders", "transfer"]
    assert report["ok"] is True and report["warnings"] == 3
    assert "constraints.storage.quotaCommand" in warnings["quotaCommand"]["repair"]
    assert "scheduler.slurm.requiredHeaders" in (
        warnings["slurm:requiredHeaders"]["repair"])
    assert "policy.transferMethod" in warnings["transfer"]["repair"]
    # The two that are no longer warnings say what is so, and carry no repair.
    passed = {c["name"]: c for c in report["checks"] if c["status"] == "ok"}
    assert "STEERLAB_AUTH_MODE is not set in this environment" in (
        passed["auth"]["message"])
    assert "token mode" in passed["auth"]["message"]
    assert "the engine needs none" in passed["assetRoot"]["message"]
    assert "repair" not in passed["auth"] and "repair" not in passed["assetRoot"]


def test_a_site_that_declares_what_is_asked_passes_with_no_warning(
        site, monkeypatch):
    """What "it can never pass" meant: with everything the three warnings ask
    for declared, the site used to keep two warnings for ever. It has none."""
    _built_in_environment_file_site(site, monkeypatch)
    monkeypatch.setenv("STEERLAB_SLURM_REQUIRED_HEADERS", "partition,mem")
    monkeypatch.setenv("STEERLAB_TRANSFER_METHOD", "http")
    monkeypatch.setenv("STEERLAB_QUOTA_COMMAND", "true")
    report = validate_profile()
    assert [c for c in report["checks"] if c["status"] != "ok"] == []
    assert report["ok"] is True and report["warnings"] == 0


def test_the_scheduler_commands_are_named_by_what_they_do(site, monkeypatch):
    """A check's name is the code a client matches on. Named for the command,
    a site that teaches wrappers had codes no other site has, and a client
    could not ask "is the submit command there" of two sites alike."""
    _undeclared_cluster_site(monkeypatch)
    names = [c["name"] for c in _checks()]
    for role in ("submit", "query", "accounting", "cancel"):
        assert names.count(f"slurm:{role}") == 1
    for command in _ABSENT_COMMANDS.values():
        assert f"slurm:{command}" not in names
    # The message still says which command was looked for, found or not.
    missing = _one("slurm:accounting", "warn")
    assert missing["message"] == "steerlab-test-no-sacct not found on PATH"
    assert "`scheduler.slurm.commands.accounting`" in missing["repair"]
    monkeypatch.setenv("STEERLAB_SLURM_SACCT", "true")
    found = _one("slurm:accounting", "ok")
    assert found["message"].startswith("true: /")
    # The same names whatever the commands are called.
    monkeypatch.setenv("STEERLAB_SLURM_SQUEUE", "another-name-for-squeue")
    assert [c["name"] for c in _checks()] == names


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


# --- the token repair never replaces a token ------------------------------------


def _token_repair(monkeypatch) -> str:
    monkeypatch.setenv("STEERLAB_SERVER_PROFILE", "cluster")
    monkeypatch.setenv("STEERLAB_AUTH_MODE", "token")
    return _one("auth", "fail")["repair"]


def _token_command(repair: str) -> str:
    """The one command in the repair that writes a token."""
    commands = [words for words in re.findall(r"`([^`]+)`", repair)
                if "openssl" in words]
    assert len(commands) == 1, commands
    return commands[0]


def test_the_token_repair_says_where_the_token_comes_from_and_what_follows(
        site, monkeypatch):
    repair = _token_repair(monkeypatch)
    # First, how the variable is normally set, and the usual cause: a shell
    # that did not source the site's environment file.
    assert repair.startswith(
        "The site's environment file exports STEERLAB_AUTH_TOKEN from the "
        "token file")
    assert "`steerlab-cli cluster validate --site <id>`" in repair
    # A token made new has to reach the Mac again, and a controller that is
    # running keeps the old one.
    assert "`steerlab-cli cluster connect --site <id>`" in repair
    assert "keeps the token it started with until it next starts" in repair
    # An engine with no environment file.
    assert "STEERLAB_AUTH_TOKEN_FILE" in repair and "`~/.steerlab-token`" in repair
    assert "this check reads the variable only" in repair
    # The command writes only where there is no token, and names one file.
    assert _token_command(repair) == (
        '[ -s "$HOME/.steerlab-token" ] || '
        '(umask 077 && openssl rand -hex 32 > "$HOME/.steerlab-token" '
        '&& chmod 600 "$HOME/.steerlab-token")')
    assert repair.count("openssl") == 1


def test_the_token_command_leaves_a_token_that_exists_as_it_is(
        site, monkeypatch, tmp_path):
    """The earlier repair was `openssl rand -hex 32 > "$HOME/.steerlab-token"`
    with no test in front of it. Run as written on a site that had a token,
    it replaced the token: the Mac's copy stopped working, and a controller
    that was running went on answering to the old one. The command is run
    here, in a shell, against a home folder of its own."""
    import shutil
    import subprocess
    if not shutil.which("openssl") or not shutil.which("sh"):
        pytest.skip("this machine has no openssl or no sh")
    command = _token_command(_token_repair(monkeypatch))
    home = tmp_path / "home"
    home.mkdir()
    token = home / ".steerlab-token"

    def run():
        subprocess.run(["sh", "-c", command], check=True,
                       env={"HOME": str(home), "PATH": os.environ["PATH"]})

    # A token that exists is not touched: same bytes, same modification time.
    token.write_text("the-token-the-mac-already-holds\n")
    token.chmod(0o600)
    before = token.stat().st_mtime_ns
    run()
    assert token.read_text() == "the-token-the-mac-already-holds\n"
    assert token.stat().st_mtime_ns == before
    # An empty file is what the environment file reads as no token: filled,
    # and readable by this account only, whatever mode the empty file had.
    token.write_text("")
    token.chmod(0o644)
    run()
    assert re.fullmatch(r"[0-9a-f]{64}\n", token.read_text())
    assert token.stat().st_mode & 0o077 == 0
    # No file: made, and readable by this account only.
    token.unlink()
    run()
    made = token.read_text()
    assert re.fullmatch(r"[0-9a-f]{64}\n", made)
    assert token.stat().st_mode & 0o077 == 0
    # And run again, it leaves what it made.
    run()
    assert token.read_text() == made


def test_what_the_token_repair_says_of_serve_and_the_environment_file_is_true(
        site, monkeypatch, tmp_path):
    """Each sentence against the code it is about: the environment file
    exports the variable from `$HOME/.steerlab-token` unless the profile
    names another file, and `serve` in a declared token mode reads the file
    STEERLAB_AUTH_TOKEN_FILE names and never makes one, while this check
    reads the variable only."""
    from steerlab_server.api import posture
    document = json.loads((FIXTURES / "v2-maximal.json").read_text())
    document.get("environment", {}).pop("tokenFilePath", None)
    rendered = site_environment.resolved_environment(
        ClusterSiteProfile.decode_json(json.dumps(document)))
    assert rendered["STEERLAB_AUTH_TOKEN"] == '$(cat "$HOME/.steerlab-token")'
    assert "STEERLAB_AUTH_MODE" not in rendered
    assert posture.DEFAULT_TOKEN_FILE == "~/.steerlab-token"

    _token_repair(monkeypatch)                      # token mode, no variable
    kept = tmp_path / "kept-token"
    kept.write_text("a-token-kept-in-a-file\n")
    kept.chmod(0o600)
    environment = {"STEERLAB_AUTH_MODE": "token",
                   "STEERLAB_AUTH_TOKEN_FILE": str(kept)}
    decision = posture.resolve_posture(environment, host="127.0.0.1")
    assert decision.hydrate_token and not decision.generate_token
    assert posture.hydrate_token(decision, environment).present
    assert environment["STEERLAB_AUTH_TOKEN"] == "a-token-kept-in-a-file"
    # The check, in that same arrangement, still fails: it read the variable.
    monkeypatch.setenv("STEERLAB_AUTH_TOKEN_FILE", str(kept))
    assert _one("auth", "fail")
    # And a declared token mode with no file makes none.
    absent = {"STEERLAB_AUTH_MODE": "token",
              "STEERLAB_AUTH_TOKEN_FILE": str(tmp_path / "no-token")}
    outcome = posture.hydrate_token(
        posture.resolve_posture(absent, host="127.0.0.1"), absent)
    assert not outcome.present and not (tmp_path / "no-token").exists()


# --- the auth mode: what is so, and what is worth a warning --------------------


def test_an_unset_auth_mode_on_a_cluster_is_not_a_warning(site, monkeypatch):
    """The site's environment file never sets the mode, so every site showed
    this warning, with a repair that said nothing needed changing. What the
    check now says is what is so, and each half of it is true of the code:
    the controller job exports token mode, and `serve` resolves it."""
    from steerlab_server.api import posture
    monkeypatch.setenv("STEERLAB_SERVER_PROFILE", "cluster")
    monkeypatch.setenv("STEERLAB_RUN_ROOT", str(site / "workspace"))
    check = _one("auth", "ok")
    assert check["message"] == (
        "STEERLAB_AUTH_MODE is not set in this environment; the controller "
        "job runs in token mode, and `steerlab-server serve` chooses token "
        "mode by default")
    template = (Path(profile_module.__file__).resolve().parent.parent.parent
                / "scripts" / "controller-job.sbatch.template").read_text()
    assert "\nexport STEERLAB_AUTH_MODE=token\n" in template
    decision = posture.resolve_posture(dict(os.environ), host="127.0.0.1")
    assert (decision.auth_mode, decision.source) == ("token", "default")


@pytest.mark.parametrize("mode", ["none", "NONE", "open", "tokens"])
def test_an_auth_mode_set_to_none_on_purpose_is_told_to_change(
        site, monkeypatch, mode):
    """A mode set to `none`, or to a word that is not a mode (which the
    engine's profile reads as `none`), stays a warning with its repair."""
    monkeypatch.setenv("STEERLAB_SERVER_PROFILE", "cluster")
    monkeypatch.setenv("STEERLAB_RUN_ROOT", str(site / "workspace"))
    monkeypatch.setenv("STEERLAB_AUTH_MODE", mode)
    declared = _one("auth", "warn")
    assert declared["message"] == "cluster profile should use token or external auth"
    assert declared["repair"].startswith("Set STEERLAB_AUTH_MODE to `token`")


def test_the_open_loopback_setting_on_a_cluster_is_a_warning(site, monkeypatch):
    """The other way `serve` is asked to leave its routes open. With it set,
    "serve chooses token mode by default" would not be true, so the check
    does not say so: it warns, and the repair removes the setting."""
    from steerlab_server.api import posture
    monkeypatch.setenv("STEERLAB_SERVER_PROFILE", "cluster")
    monkeypatch.setenv("STEERLAB_RUN_ROOT", str(site / "workspace"))
    monkeypatch.setenv("STEERLAB_DEV_OPEN_LOOPBACK", "1")
    check = _one("auth", "warn")
    assert "STEERLAB_DEV_OPEN_LOOPBACK is set" in check["message"]
    assert check["repair"].startswith("Remove STEERLAB_DEV_OPEN_LOOPBACK")
    assert "--dev-open-loopback" in check["repair"]
    decision = posture.resolve_posture(dict(os.environ), host="127.0.0.1")
    assert (decision.auth_mode, decision.source) == ("none", "dev-open")
    monkeypatch.setenv("STEERLAB_DEV_OPEN_LOOPBACK", "0")
    assert _one("auth", "ok")


def _is_about_auth(sentence: str) -> bool:
    """Whether a warning is about the auth mode, in any of its wordings."""
    lowered = sentence.lower()
    return "auth" in lowered or "token" in lowered or "loopback" in lowered


@pytest.mark.parametrize("settings, warns", [
    # Not set: what every site shows, and not a finding.
    ({}, False),
    # Set to `none` on purpose, or to a word that is not a mode.
    ({"STEERLAB_AUTH_MODE": "none"}, True),
    ({"STEERLAB_AUTH_MODE": "tokens"}, True),
    # The open loopback tier.
    ({"STEERLAB_DEV_OPEN_LOOPBACK": "1"}, True),
    # Token mode, with its token.
    ({"STEERLAB_AUTH_MODE": "token", "STEERLAB_AUTH_TOKEN": "t"}, False),
])
def test_profile_show_warns_about_auth_exactly_where_the_validation_does(
        site, monkeypatch, capsys, settings, warns):
    """`profile show` printed "cluster profile should use token or external
    auth" on every cluster site, from a copy of the condition the validation
    had before it learned that an unset mode is fine. Both now ask one
    function, so what `profile show` warns about, what the capability
    snapshot carries as `profileWarnings`, and what `profile validate` says
    in its `auth` check are the same answer."""
    monkeypatch.setenv("STEERLAB_SERVER_PROFILE", "cluster")
    monkeypatch.setenv("STEERLAB_RUN_ROOT", str(site / "workspace"))
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    profile = profile_module.ServerProfile.from_env()
    check = next(c for c in validate_profile(profile)["checks"]
                 if c["name"] == "auth")
    assert (check["status"] == "warn") == warns, check
    # Any warning that is about auth, whatever its words: the sentence of a
    # check that passed names STEERLAB_AUTH_MODE too, and must not be printed
    # as a warning.
    about_auth = [w for w in profile.warnings() if _is_about_auth(w)]
    assert about_auth == ([check["message"]] if warns else [])
    assert [w for w in capability_snapshot()["profileWarnings"]
            if _is_about_auth(w)] == about_auth
    # And what the command prints.
    assert cli.main(["profile", "show"]) == 0
    printed = [line for line in capsys.readouterr().out.splitlines()
               if line.startswith("WARNING: ") and _is_about_auth(line)]
    assert printed == [f"WARNING: {message}" for message in about_auth]
    # One function decides it, and it is the one both ask.
    finding = profile_module.cluster_auth_finding(profile)
    if profile.auth_mode == "none":
        assert (finding.status, finding.message) == (check["status"], check["message"])
        assert finding.repair == check.get("repair")
        # A warning always has a repair, and a pass never does.
        assert (finding.status == "warn") == bool(finding.repair)
    else:
        assert finding is None


def test_the_auth_finding_applies_to_a_cluster_profile_only(site, monkeypatch):
    """A local profile with no auth is not a cluster finding, whatever the
    mode was set to."""
    monkeypatch.setenv("STEERLAB_AUTH_MODE", "none")
    local = profile_module.ServerProfile.from_env()
    assert local.profile == "local"
    assert profile_module.cluster_auth_finding(local) is None
    assert not [w for w in local.warnings() if _is_about_auth(w)]


# --- the service role -----------------------------------------------------------


@pytest.mark.parametrize("role", ["controller", "Runner", ""])
def test_a_service_role_the_engine_refuses_fails_the_validation(
        site, monkeypatch, capsys, role):
    """`profile validate` used to fail for a role the engine does not know,
    by raising from the capability snapshot it also printed. The snapshot is
    no longer made there, so the role is a check of its own: the same
    question, asked of the same function, with a repair."""
    from steerlab_server.api import service_authority
    monkeypatch.setenv("STEERLAB_SERVICE_ROLE", role)
    with pytest.raises(ValueError):
        service_authority.service_role()
    check = _one("serviceRole", "fail")
    assert repr(role) in check["message"]
    assert "`runner` or `workbench`" in check["message"]
    assert check["repair"].startswith(
        "Set STEERLAB_SERVICE_ROLE to `runner` or `workbench` where this "
        "engine is started, or remove the variable")
    assert "repairRoute" not in check
    report = validate_profile()
    assert report["ok"] is False and report["failures"] == 1
    assert cli.main(["profile", "validate", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False
    # `serve` refuses the same role, before it does anything else.
    assert cli.main(["serve"]) == 64


def test_a_setting_the_capability_snapshot_cannot_read_fails_the_command(
        site, monkeypatch, capsys):
    """`profile validate` used to build the capability snapshot before it
    validated, so a setting the snapshot cannot read (here an upload limit
    that is not a number) ended the command with a traceback, and the
    bootstrap's own validation step failed. The command no longer prints the
    snapshot. Without this check it answered "0 failure(s)" and exit 0 for an
    engine whose capabilities route then fails for every client."""
    from steerlab_server.api.profile import capability_snapshot
    monkeypatch.setenv("STEERLAB_MAX_UPLOAD_BYTES", "8GiB")
    with pytest.raises(ValueError):
        capability_snapshot()
    # The validation itself builds no snapshot, so its own report is as it was.
    assert not [c for c in validate_profile()["checks"] if c["name"] == "capabilities"]

    assert cli.main(["profile", "validate", "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False and report["failures"] == 1
    [check] = [c for c in report["checks"] if c["name"] == "capabilities"]
    assert check["status"] == "fail"
    assert "8GiB" in check["message"] and "ValueError" in check["message"]
    assert check["repair"].startswith(
        "The engine's capabilities route fails the same way for every client")
    assert "env | grep STEERLAB_" in check["repair"]
    assert "run the bootstrap again" in check["repair"]

    assert cli.main(["profile", "validate"]) == 1
    text = capsys.readouterr().out
    assert "FAIL capabilities: this engine cannot describe itself to a client" in text
    assert "     repair: The engine's capabilities route fails the same way" in text
    assert text.rstrip().endswith("1 failure(s), 0 warning(s)")


def test_an_engine_that_can_describe_itself_adds_no_check_and_a_refused_role_is_said_once(
        site, monkeypatch, capsys):
    """The check is a guard: it is in the report only when the snapshot
    cannot be built, so the report of a working engine is the validation's
    own, check for check."""
    assert cli.main(["profile", "validate", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert not [c for c in report["checks"] if c["name"] == "capabilities"]
    assert report == validate_profile()
    # A role the engine refuses is why the snapshot would raise. It is a
    # failure of its own, and it is not counted twice.
    monkeypatch.setenv("STEERLAB_SERVICE_ROLE", "controller")
    assert cli.main(["profile", "validate", "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["failures"] == 1
    assert not [c for c in report["checks"] if c["name"] == "capabilities"]


@pytest.mark.parametrize("role", ["runner", "workbench", None])
def test_a_service_role_the_engine_takes_passes(site, monkeypatch, role):
    if role is not None:
        monkeypatch.setenv("STEERLAB_SERVICE_ROLE", role)
    check = _one("serviceRole", "ok")
    assert check["message"].startswith(role or "workbench")
    assert ("is not set" in check["message"]) == (role is None)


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


def test_each_way_a_lens_library_cannot_be_written_has_its_own_repair(
        site, monkeypatch):
    """The probe fails four ways, and `mkdir -p` answers one of them. A
    declared path that is a file used to be told to `mkdir -p` it, which
    fails; so did a path under a folder this account may not write."""
    from steerlab_server.jlens import lens_library

    def finding(path):
        monkeypatch.setenv("STEERLAB_LENS_LIBRARY_ROOT", str(path))
        assert not lens_library.writable(str(path))
        check = _one("lensLibraryRoot", "warn")
        assert check["path"] == str(path)
        # The finding and the repair are two fields: the message says what
        # was found, and the repair names the field for a path that is wrong.
        assert check["message"].endswith(
            ", so no lens can be added to it and `lensLibrary.available` "
            "is false")
        assert "`constraints.storageRoots.lensLibrary`" in check["repair"]
        assert "If the folder itself is the wrong one" in check["repair"]
        return check

    # 1. The declared path is a file.
    a_file = site / "a-file"
    a_file.write_text("not a folder")
    check = finding(a_file)
    assert check["message"].startswith(f"{a_file} is not a folder")
    assert check["repair"].startswith(
        "Something that is not a folder is at this path: move it away and "
        f"create the folder (`mkdir -p {a_file}`).")

    # 2. Something above the declared path is a file.
    under_a_file = a_file / "lenses"
    check = finding(under_a_file)
    assert "something above it is not a folder" in check["message"]
    assert check["repair"].startswith(
        "Something that is not a folder is above this path")
    assert f"`mkdir -p {under_a_file}` names it in its error" in check["repair"]

    closed = site / "closed"
    closed.mkdir()
    closed.chmod(0o500)
    try:
        if os.access(closed, os.W_OK):
            pytest.skip("this account writes any folder (running as root)")
        # 3. The folder exists and this account may not write it.
        check = finding(closed)
        assert check["message"].startswith(
            f"{closed} cannot be written by the account running this engine")
        assert check["repair"].startswith(
            "Make the folder writable for the account that runs this engine "
            f"(`chmod u+wx {closed}`")
        assert "mkdir" not in check["repair"].split(" If the folder itself")[0]
        # 4. Nothing is at the path, and this account may not create it.
        absent = closed / "lenses"
        check = finding(absent)
        assert check["message"].startswith(
            f"{absent} does not exist, and the account running this engine "
            "may not create it")
        assert check["repair"].startswith(
            f"Create the folder as an account that may (`mkdir -p {absent}`)")
        # No sentence quotes a path other than the declared one, so a client
        # that redacts the finding's path has redacted every path in it.
        for sentence in (check["message"], check["repair"]):
            assert str(closed) not in sentence.replace(str(absent), "")
    finally:
        closed.chmod(0o700)

    # And a path that can be created passes, with no repair.
    monkeypatch.setenv("STEERLAB_LENS_LIBRARY_ROOT", str(site / "new" / "lenses"))
    assert "repair" not in _one("lensLibraryRoot", "ok")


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


# --- the GPU repair leaves a profile whose two spellings agree -----------------


def test_the_gpu_repair_leaves_the_older_keys_agreeing_with_gpus(
        site, monkeypatch):
    """An exported profile writes the GPU vocabulary three ways: `gpus`, and
    the older `gpuTypes` and `gpuVRAMGB`. The decoder fills the older pair
    from `gpus` only where those keys are absent. So "list the types in
    `gpus`" alone, carried out on an exported file, imports a profile whose
    `gpus` says three types and whose `gpuTypes` says none. The repair says
    to delete the two keys, and this carries it out both ways."""
    _undeclared_cluster_site(monkeypatch)
    repair = _one("slurm:gpuTypes", "warn")["repair"]
    assert ("An exported profile also carries the older `gpuTypes` and "
            "`gpuVRAMGB` keys beside `gpus`: delete those two keys from the "
            "file, and they are filled from `gpus` when the file is "
            "imported.") in repair

    document = json.loads((FIXTURES / "v2-neutral.json").read_text())
    slurm = document["scheduler"]["slurm"]
    # What `cluster sites export` writes for a site that declares no GPU
    # (the Swift twin asserts this shape against the real export).
    slurm.update({"gpus": [], "gpuTypes": [], "gpuVRAMGB": {}})
    declared = [{"name": "A100", "vramGB": 80}, {"name": "L4", "vramGB": 24},
                {"name": "T4"}]

    # Carried out as the repair says: `gpus` filled, the two keys deleted.
    slurm["gpus"] = declared
    del slurm["gpuTypes"], slurm["gpuVRAMGB"]
    decoded = ClusterSiteProfile.decode_json(json.dumps(document)).slurm
    assert [gpu.name for gpu in decoded.gpus] == ["A100", "L4", "T4"]
    assert decoded.gpu_types == ["A100", "L4", "T4"]
    assert decoded.gpu_vram_gb == {"A100": 80, "L4": 24}
    rendered = site_environment.resolved_environment(
        ClusterSiteProfile.decode_json(json.dumps(document)))
    assert rendered["STEERLAB_SLURM_GPU_TYPES"] == "A100,L4,T4"

    # Without the deletion, the sentence's reason: the older pair stays empty.
    slurm.update({"gpuTypes": [], "gpuVRAMGB": {}})
    stale = ClusterSiteProfile.decode_json(json.dumps(document)).slurm
    assert [gpu.name for gpu in stale.gpus] == ["A100", "L4", "T4"]
    assert stale.gpu_types == [] and stale.gpu_vram_gb == {}


def test_the_repairs_say_how_a_hand_kept_environment_file_writes_the_variable(
        site, monkeypatch):
    """A site whose environment file is kept by hand has no profile field to
    change: it writes the variable. The repairs for the two list-valued
    variables say how, and what they say is how the engine reads them."""
    from steerlab_server.api.executors import SlurmResources
    _undeclared_cluster_site(monkeypatch)
    gpus = _one("slurm:gpuTypes", "warn")["repair"]
    assert ("STEERLAB_SLURM_GPU_TYPES is the names separated by commas "
            "(`<type>,<type>`)") in gpus
    assert ("STEERLAB_SLURM_GPU_VRAM, as `<type>:<GB>` pairs separated by "
            "commas") in gpus
    headers = _one("slurm:requiredHeaders", "warn")["repair"]
    assert ("STEERLAB_SLURM_REQUIRED_HEADERS is the same names separated by "
            "commas (`partition,mem`)") in headers

    monkeypatch.setenv("STEERLAB_SLURM_GPU_TYPES", "A100,L4")
    monkeypatch.setenv("STEERLAB_SLURM_GPU_VRAM", "A100:80,L4:24")
    monkeypatch.setenv("STEERLAB_SLURM_REQUIRED_HEADERS", "partition,mem")
    monkeypatch.setenv("STEERLAB_SLURM_PARTITION", "gpu_p")
    monkeypatch.setenv("STEERLAB_SLURM_MEMORY", "80G")
    resources = SlurmResources.from_env()
    assert resources.gpu_types == ["A100", "L4"]
    assert resources.gpu_vram_gb == {"A100": 80, "L4": 24}
    assert resources.required_headers == ["partition", "mem"]
    assert _one("slurm:gpuTypes", "ok")["message"] == "A100, L4"
    assert _one("slurm:requiredHeaders", "ok")["message"] == "partition, mem"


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


def test_the_route_can_be_carried_out_where_an_environment_file_is_kept():
    """The route used to end "read what it says about the site's environment
    file, and apply the plan". A plan keeps an environment file that is
    already on the site, so a researcher who did exactly that changed
    nothing on the site and was not told. The route now says each step, in
    the order they are taken."""
    steps = (
        "`steerlab-cli cluster sites export --site <id> --out <file>`",
        "`steerlab-cli cluster sites import <file> --force`",
        "`steerlab-cli cluster bootstrap plan --site <id>`, which shows how "
        "the site's environment file differs from the profile",
        "An environment file already on the site is kept unless the plan is "
        "made with `--replace-env-file`",
        "`steerlab-cli cluster bootstrap plan --site <id> --replace-env-file`",
        "review the difference it shows",
        "`steerlab-cli cluster bootstrap apply --site <id> --plan-hash "
        "<sha256>`",
        "the old file is kept beside the new one",
        "A controller that is already running keeps the environment it "
        "started with until it next starts.",
        "Where this engine's environment is not rendered from a site "
        "profile, set the variable itself where the engine is started.",
    )
    positions = [PROFILE_ROUTE.find(step) for step in steps]
    assert -1 not in positions, [s for s, p in zip(steps, positions) if p < 0]
    assert positions == sorted(positions)
    assert PROFILE_ROUTE.endswith(steps[-1])
    # It never says to apply a plan that was not the reviewed replacement.
    assert "and apply the plan" not in PROFILE_ROUTE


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
    assert lines[-1] == "1 failure(s), 12 warning(s)"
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
#: the report is the same wherever it is made. The auth mode is set to `none`
#: on purpose: that is the warning whose repair names no profile field, which
#: is one of the shapes the Mac client has to read.
_FIXTURE_ENVIRONMENT = {
    "STEERLAB_SERVER_PROFILE": "cluster",
    "STEERLAB_EXECUTOR": "slurm",
    "STEERLAB_AUTH_MODE": "none",
    "STEERLAB_ROOT": "/steerlab-fixture-site/workspace",
    "STEERLAB_METADATA_ROOT": "/steerlab-fixture-site/metadata",
    "STEERLAB_ARCHIVE_ROOT": "/steerlab-fixture-site/archive",
    "STEERLAB_PURGE_DAYS": "30",
    **_ABSENT_COMMANDS,
}


def _fixture_report(monkeypatch, capsys) -> tuple[dict, str]:
    """The report for the fixture's site, and the fixture file's text."""
    for name, value in _FIXTURE_ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    assert cli.main(["profile", "validate", "--json"]) == 1
    printed = capsys.readouterr().out
    assert cli.main(["profile", "validate"]) == 1
    text = capsys.readouterr().out
    # `printed` is the report as `--json` prints it, line for line (the Mac
    # client finds the document among a login shell's lines), and `textLines`
    # is the same report in the text form.
    written = json.dumps({
        "environment": _FIXTURE_ENVIRONMENT,
        "printed": printed.splitlines(),
        "textLines": text.splitlines(),
    }, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    return json.loads(printed), written


def test_the_report_the_mac_client_reads_is_the_committed_one(
        site, monkeypatch, capsys):
    """`Tests/Fixtures/cross-engine/profile-validate-report.json` is what
    `steerlab-cli cluster validate` is tested against (Swift twin:
    `ClusterProfileValidationTests`): the report as `--json` prints it, and
    the same report as the text form prints it, which the Mac client
    reproduces for a transcript. A change to either form fails here until the
    fixture, and so the Swift suite, has seen it."""
    report, written = _fixture_report(monkeypatch, capsys)
    # Every shape the Mac client has to read is in it: a check that passed, a
    # warning whose repair ends with the route, one whose repair does not, a
    # failure, and checks that are about a path.
    shapes = {(c["status"], "repairRoute" in c, "path" in c)
              for c in report["checks"]}
    assert {("ok", False, False), ("warn", True, False), ("warn", False, False),
            ("warn", True, True), ("fail", True, True),
            ("fail", True, False)} <= shapes, shapes
    assert report == validate_profile()
    golden_files.check(
        CROSS_ENGINE_FIXTURE, written, variable=golden_files.CROSS_ENGINE,
        test_file="tests/test_profile_validate_repairs.py",
        label="profile-validate-report.json")


@pytest.fixture
def a_sourced_site_environment(monkeypatch):
    """Variables a developer's shell exports after sourcing a site's
    environment file, set before `site` clears the environment. None of them
    is one the fixture's site sets."""
    strays = {
        "STEERLAB_SLURM_WALLTIME": "12:00:00",
        "STEERLAB_MAX_LOADED_MODELS": "2",
        "STEERLAB_MAINTENANCE_CALENDAR": "/steerlab-fixture-site/calendar.ics",
        "STEERLAB_WORKSPACE_PARENT": "/steerlab-fixture-site",
        "STEERLAB_SERVICE_ROLE": "runner",
        "STEERLAB_LENS_LIBRARY_ROOT": "/steerlab-fixture-site/lenses",
        "STEERLAB_QUOTA_COMMAND": "quota -s",
        "STEERLAB_A_VARIABLE_ADDED_LATER": "1",
    }
    for name, value in strays.items():
        monkeypatch.setenv(name, value)
    return strays


def test_the_committed_report_does_not_depend_on_the_callers_shell(
        a_sourced_site_environment, site, monkeypatch, capsys):
    """The report carries the whole resolved profile, so the fixture test
    failed for anyone whose shell exported a variable the test did not think
    to clear (`STEERLAB_SLURM_WALLTIME` was the one found). Every
    `STEERLAB_` variable is cleared, including one nobody has added yet."""
    for name in a_sourced_site_environment:
        assert name not in os.environ, name
    _, written = _fixture_report(monkeypatch, capsys)
    with open(CROSS_ENGINE_FIXTURE, encoding="utf-8") as handle:
        assert written == handle.read()
