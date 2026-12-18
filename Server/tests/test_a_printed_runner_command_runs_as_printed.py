"""A command the Python client prints for a held merge runs as printed.

``runner status`` names the preview, the preview names the acceptance, and
the acceptance names the watch. Each of those commands was printed with the
job's id and ``--runner <url>`` alone. A caller who had reached the runner
with ``--token-file <path>``, ``--ca-bundle <path>``, and ``--timeout
<seconds>`` was handed commands that left all three out: the authenticated
preview worked, and the command copied from it was refused at the door (or
reached a runner the default trust store does not know, or gave up after the
default wait).

Each printed command now carries the connection options its own command was
given, quoted for a shell, so it can be pasted and run where nothing is
exported. What it carries is where the credential is, never the credential:
this client takes a token by path or from the environment, and a token from
the environment is in no command.

Driven through the real parser and envelope against a stand-in runner that
answers only a caller presenting the token, and that records what each
client was built with.
"""
import json
import os
import shlex

import httpx
import pytest

from steerlab_server import client_cli
from steerlab_server.client import runner as runner_module
from steerlab_server.experiment import sharding

import test_shards_under_different_environments_are_held_until_accepted as held

ACCEPT = "--accept-mixed-environment"
ENDPOINT = held.ENDPOINT
#: Distinctive enough that a search for it means something, and plainly not
#: a credential anyone could take for real.
TOKEN = "steerlab-replay-token-DO-NOT-LEAK-71c0aa"
#: The adapter itself, kept from before any test stands something in for it.
ADAPTER = runner_module.RunnerClient


class Runner:
    """A runner holding one job record. It answers 401 to any caller that
    does not present :data:`TOKEN`, and keeps what was asked of it and what
    each client that asked was built with."""

    def __init__(self, record):
        self.record = json.loads(json.dumps(record))
        self.sent: list = []
        self.built: list = []
        self.accepted: list = []
        self.turned_away = 0

    def respond(self, request):
        path = request.url.path
        self.sent.append((request.method, path))
        if request.headers.get("authorization") != f"Bearer {TOKEN}":
            self.turned_away += 1
            return httpx.Response(401, json={"detail": "missing or bad token"})
        if request.method == "POST" and path.endswith("/merge"):
            body = json.loads(request.content)
            self.accepted.append(body)
            waits = self.record["result"].pop("mergeHeld")
            self.record["status"], self.record["error"] = "merging", None
            return httpx.Response(200, json={
                "ok": True, "jobId": self.record["id"], "status": "merging",
                "accepted": sharding.needs_named(waits)})
        if path.endswith("/status"):
            waits = (self.record.get("result") or {}).get("mergeHeld")
            return httpx.Response(200, json={
                "jobId": self.record["id"], "status": self.record["status"],
                "notes": [], **({"mergeHeld": waits} if waits else {})})
        return httpx.Response(200, json=self.record)


def install(monkeypatch, runner):
    """Point the client's runner verbs at ``runner``. Only the transport is
    swapped: the CLI still reads the token file and builds its own client."""
    def build(**kwargs):
        runner.built.append({key: kwargs.get(key)
                             for key in ("base_url", "timeout", "verify")})
        return ADAPTER(**kwargs, http_client=httpx.Client(
            transport=httpx.MockTransport(runner.respond)))

    monkeypatch.setattr(runner_module, "RunnerClient", build)
    monkeypatch.setattr(ADAPTER, "capabilities",
                        lambda self: {"cluster": {"jobStatus": True}})


def run_printed(command, capsys):
    """Run a command exactly as it was printed: split the way a shell would,
    and handed to the client. Returns ``(exit code, envelope, stderr)``."""
    words = shlex.split(command)
    assert words[0] == "steerlab", command
    capsys.readouterr()
    code = client_cli.main(words[1:] + ["--json"])
    captured = capsys.readouterr()
    return code, json.loads(captured.out), captured.err


@pytest.fixture
def connection(tmp_path, monkeypatch):
    """A token file and a CA bundle whose paths contain spaces, and no token
    in the environment: the only way in is what the command says."""
    folder = tmp_path / "runner files (mine)"
    folder.mkdir()
    token_file = folder / "runner token"
    token_file.write_text(TOKEN + "\n", encoding="utf-8")
    os.chmod(token_file, 0o600)
    ca_bundle = folder / "site ca.pem"
    ca_bundle.write_text("-----BEGIN CERTIFICATE-----\n", encoding="utf-8")
    monkeypatch.delenv(client_cli.RUNNER_TOKEN_ENV, raising=False)
    return {"token_file": str(token_file), "ca_bundle": str(ca_bundle),
            "timeout": "7.5",
            "words": ["--token-file", str(token_file),
                      "--ca-bundle", str(ca_bundle), "--timeout", "7.5"]}


def carries(command, connection):
    """The printed command names the runner, and each connection option with
    the value it was given, as one shell word each."""
    words = shlex.split(command)
    for flag, value in (("--runner", ENDPOINT),
                        ("--token-file", connection["token_file"]),
                        ("--ca-bundle", connection["ca_bundle"]),
                        ("--timeout", connection["timeout"])):
        assert words.count(flag) == 1, (flag, command)
        assert words[words.index(flag) + 1] == value, (flag, command)
    assert TOKEN not in command
    return words


def test_the_preview_the_approval_and_the_watch_each_run_as_printed(
        monkeypatch, capsys, connection):
    """The whole walk, each step run from the text the step before printed."""
    runner = Runner(held.HELD_RECORD)
    install(monkeypatch, runner)
    review = sharding.review_named(held.HELD_RECORD["result"]["mergeHeld"])
    capsys.readouterr()

    code = client_cli.main(["runner", "status", "job-7", "--runner", ENDPOINT,
                            *connection["words"], "--json"])
    status = json.loads(capsys.readouterr().out)
    assert code == 0
    preview = status["nextAction"]["verb"]
    assert carries(preview, connection)[:4] == ["steerlab", "runner", "merge", "job-7"]

    code, shown, _err = run_printed(preview, capsys)
    assert code == 11 and shown["state"] == "needsApproval"
    assert shown["error"]["code"] == "mergeNeedsAcceptance"
    assert runner.accepted == []
    approval = shown["error"]["repairAction"]
    words = carries(approval, connection)
    assert words[:4] == ["steerlab", "runner", "merge", "job-7"]
    assert ACCEPT in words and words[words.index("--review") + 1] == review

    code, done, _err = run_printed(approval, capsys)
    assert code == 0 and done["changed"] is True
    assert runner.accepted == [{"acceptMixedEnvironment": True, "review": review}]
    watch = done["nextAction"]["verb"]
    assert carries(watch, connection)[:4] == ["steerlab", "runner", "status", "job-7"]

    code, watched, _err = run_printed(watch, capsys)
    assert code == 0
    assert watched["result"]["response"]["status"] == "merging"

    # Every one of them was let in, on what its own text said.
    assert runner.turned_away == 0
    assert len(runner.built) == 4
    for built in runner.built:
        assert built == {"base_url": ENDPOINT, "timeout": 7.5,
                         "verify": connection["ca_bundle"]}


def test_a_printed_command_says_where_the_token_is_and_never_what_it_is(
        monkeypatch, capsys, connection):
    runner = Runner(held.HELD_RECORD)
    install(monkeypatch, runner)
    capsys.readouterr()
    for verb, flags in (("status", ()), ("merge", ()), ("merge", (ACCEPT,))):
        client_cli.main(["runner", verb, "job-7", *flags, "--runner", ENDPOINT,
                         *connection["words"], "--json"])
        captured = capsys.readouterr()
        assert TOKEN not in captured.out and TOKEN not in captured.err
        assert connection["token_file"] in json.dumps(json.loads(captured.out))


def test_a_token_from_the_environment_is_in_no_printed_command(
        monkeypatch, capsys, connection):
    """Nothing to carry: the next command finds it where this one did."""
    runner = Runner(held.HELD_RECORD)
    install(monkeypatch, runner)
    monkeypatch.setenv(client_cli.RUNNER_TOKEN_ENV, TOKEN)
    capsys.readouterr()
    code = client_cli.main(["runner", "merge", "job-7", "--runner", ENDPOINT,
                            "--json"])
    captured = capsys.readouterr()
    shown = json.loads(captured.out)
    assert code == 11
    assert shown["error"]["repairAction"] == held.CLIENT_COMMAND
    assert TOKEN not in captured.out and TOKEN not in captured.err
    assert "--token-file" not in captured.out


def test_the_printed_command_for_a_changed_review_runs_as_printed_too(
        monkeypatch, capsys, connection):
    """A command carrying a stale review still accepts nothing when the hold
    has changed, and the command that answer prints is one that can be run."""
    earlier = sharding.review_named(held.HELD_RECORD["result"]["mergeHeld"])
    now = json.loads(json.dumps(held.HELD_RECORD))
    now["result"]["mergeHeld"]["differences"] = {"card": [
        {"shards": [0], "value": "card A"}, {"shards": [1], "value": "card C"}]}
    runner = Runner(now)
    install(monkeypatch, runner)
    current = sharding.review_named(now["result"]["mergeHeld"])
    assert current != earlier
    capsys.readouterr()

    code = client_cli.main(["runner", "merge", "job-7", ACCEPT, "--review",
                            earlier, "--runner", ENDPOINT,
                            *connection["words"], "--json"])
    answer = json.loads(capsys.readouterr().out)
    assert code == 11 and answer["error"]["code"] == "mergeReviewChanged"
    assert runner.accepted == []
    words = carries(answer["error"]["repairAction"], connection)
    assert words[words.index("--review") + 1] == current

    code, done, _err = run_printed(answer["error"]["repairAction"], capsys)
    assert code == 0
    assert runner.accepted == [{"acceptMixedEnvironment": True, "review": current}]
    assert runner.turned_away == 0


def test_a_command_that_is_refused_as_malformed_names_one_that_can_be_run(
        monkeypatch, capsys, connection):
    runner = Runner(held.HELD_RECORD)
    install(monkeypatch, runner)
    capsys.readouterr()
    code = client_cli.main(["runner", "merge", "job-7", "--review", "ab" * 32,
                            "--runner", ENDPOINT, *connection["words"], "--json"])
    refused = json.loads(capsys.readouterr().out)
    assert code == 64
    code, shown, _err = run_printed(refused["error"]["repairAction"], capsys)
    assert code == 11 and shown["error"]["code"] == "mergeNeedsAcceptance"
    assert runner.turned_away == 0


@pytest.mark.parametrize("given, printed", [
    ((), ""),
    (("--timeout", "30"), " --timeout 30"),
    (("--ca-bundle", "ca.pem"), " --ca-bundle ca.pem"),
    (("--ca-bundle", "my ca.pem", "--timeout", "30"),
     " --ca-bundle 'my ca.pem' --timeout 30"),
    (("--ca-bundle", "it's.pem"), " --ca-bundle 'it'\"'\"'s.pem'"),
])
def test_only_what_was_given_is_carried_and_only_what_needs_quoting_is_quoted(
        monkeypatch, capsys, given, printed):
    """With none given the commands are the ones this client always printed."""
    runner = Runner(held.HELD_RECORD)
    install(monkeypatch, runner)
    monkeypatch.setenv(client_cli.RUNNER_TOKEN_ENV, TOKEN)
    capsys.readouterr()
    code = client_cli.main(["runner", "merge", "job-7", "--runner", ENDPOINT,
                            *given, "--json"])
    shown = json.loads(capsys.readouterr().out)
    assert code == 11
    assert shown["error"]["repairAction"] == held.CLIENT_COMMAND + printed
