"""An awaiting sweep has one accepted judgment, whoever completes it.

Two processes that completed one awaiting sweep with different valid answers
both reported success: each looked for an earlier judgment before either had
sealed its own. The reader then took the first folder by name, the draft kept
the second's winner, and a freeze ran a winner the accepted judgment said did
not exist (tenth review, P3).

The completions here are real processes running the server command line. The
driver below stops one of them at a chosen point by replacing a function in
that process only; nothing in the product reads a test setting. Scripted
outputs only; no model is loaded.
"""
from __future__ import annotations

import json
import multiprocessing
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time

import pytest

from steerlab_server import cli
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import judgment_evidence, paired_judge
from steerlab_server.experiment import promote as promote_mod
from steerlab_server.experiment import sweep_evidence, tasks
from steerlab_server.experiment.manifest import Manifest, effective_conditions

from test_a_judged_deferred_sweep_is_promoted import (
    _deferred_study, _emit, _parses)
from test_a_sweep_from_before_the_answer_rules import _fresh_memo, _json  # noqa: F401

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#: The engine as it was before this change.
BEFORE = "5210357e"
NAME = "dj"
IN_PROGRESS = "is in progress"

DRIVER = r'''
import os, signal, sys, time
package, how, gate = sys.argv[1:4]
sys.path.insert(0, package)
import steerlab_server
assert steerlab_server.__file__.startswith(package), steerlab_server.__file__
from steerlab_server import cli
from steerlab_server.experiment import sweep_evidence
if how == "pause before sealing":
    real = sweep_evidence._record_judgment_replacements
    def paused(*args, **kwargs):
        real(*args, **kwargs)
        open(gate + ".reached", "w").close()
        while not os.path.exists(gate + ".go"):
            time.sleep(0.02)
    sweep_evidence._record_judgment_replacements = paused
elif how == "stop before the draft":
    def stop(*args, **kwargs):
        os.kill(os.getpid(), signal.SIGKILL)
    sweep_evidence._project_judgment_conditions = stop
else:
    assert how == "plain"
sys.exit(cli.main(sys.argv[4:]))
'''


class Completion:
    """One ``experiment complete-sweep-judgment`` process."""

    def __init__(self, bench, label, answers, how="plain"):
        self.gate = os.path.join(bench.aside, label)
        rows = bench.rows(label, answers)
        self.errors = self.gate + ".stderr"
        with open(self.errors, "w", encoding="utf-8") as errors, \
                open(self.gate + ".stdout", "w", encoding="utf-8") as output:
            self.process = subprocess.Popen(
                [sys.executable, "-I", bench.driver, os.path.join(REPO, "Server"), how,
                 self.gate, "experiment", "complete-sweep-judgment", NAME,
                 "--awaiting-run", bench.sweep, "--judgments", rows,
                 "--root", bench.root, "--json"], stdout=output, stderr=errors)

    def _until(self, ready, what):
        deadline = time.monotonic() + 90
        while not ready():
            assert time.monotonic() < deadline, f"never {what}: {self._text()}"
            time.sleep(0.02)

    def _text(self):
        with open(self.errors, encoding="utf-8") as handle:
            return handle.read()

    def paused(self):
        self._until(lambda: os.path.exists(self.gate + ".reached")
                    or self.process.poll() is not None, "paused")
        assert self.process.poll() is None, self._text()
        return self

    def finished_or_waiting(self):
        self._until(lambda: self.process.poll() is not None
                    or IN_PROGRESS in self._text(), "finished or waited")
        return self

    def go(self):
        open(self.gate + ".go", "w").close()
        return self

    def kill(self):
        self.process.kill()
        self.process.wait()

    def result(self):
        """``(exit code, the envelope)``."""
        code = self.process.wait(timeout=90)
        with open(self.gate + ".stdout", encoding="utf-8") as handle:
            return code, json.loads(handle.read())


class Bench:
    def __init__(self, tmp_path, monkeypatch, alphas=None):
        self.root = str(tmp_path / "workspace")
        self.aside = str(tmp_path / "aside")
        os.makedirs(self.root)
        os.makedirs(self.aside)
        self.driver = os.path.join(self.aside, "driver.py")
        with open(self.driver, "w", encoding="utf-8") as handle:
            handle.write(DRIVER)
        _deferred_study(self.root, NAME, monkeypatch)
        if alphas is not None:
            study = es.load_raw(NAME, self.root)
            study["sweep"]["alphas"] = alphas
            es.save_raw(study, self.root)
        self.sweep_dir = _emit(self.root, NAME, monkeypatch)
        self.sweep = os.path.basename(self.sweep_dir)

    def answers(self, which):
        """``wins``: the steered side everywhere. ``ties``: no winner."""
        return [{"packetID": pid, "judge": "opus-judge",
                 "winner": "tie" if which == "ties" else "B" if meta["baselineIsA"] else "A",
                 "model": paired_judge.DEFAULT_JUDGE_MODEL}
                for pid, meta in _json(self.sweep_dir, "judging-map.json")["packets"].items()]

    def rows(self, label, which):
        path = os.path.join(self.aside, label + ".json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.answers(which), handle)
        return path

    def judged(self):
        """The folders any reader takes for a completed judgment."""
        runs = os.path.join(self.root, "runs")
        return sorted(e for e in os.listdir(runs)
                      if os.path.exists(os.path.join(runs, e, "judgment-source.json")))

    def unsealed(self):
        runs = os.path.join(self.root, "runs")
        return sorted(e for e in os.listdir(runs)
                      if e.endswith("-sweep-judgment") and e not in self.judged())

    def files(self):
        """The study's file and every run file, without the claim."""
        found = {}
        for top in ("experiments", "runs"):
            for where, _, names in os.walk(os.path.join(self.root, top)):
                for name in names:
                    with open(os.path.join(where, name), "rb") as handle:
                        found[os.path.relpath(os.path.join(where, name), self.root)] = \
                            handle.read()
        return found

    def agrees_on(self, which):
        """The workspace holds one accepted judgment, that of ``which``, and
        the reader, the draft, both promotions, and what a freeze would run
        all follow it. Returns its folder's name."""
        [judged] = self.judged()
        folder = os.path.join(self.root, "runs", judged)
        accepted, _ = judgment_evidence.find_judgment_run(NAME, self.sweep, self.root)
        assert os.path.basename(accepted) == judged
        with open(os.path.join(folder, "judgments.jsonl"), encoding="utf-8") as handle:
            recorded = {r["packetID"]: r["winner"] for r in map(json.loads, handle)}
        assert recorded == {r["packetID"]: r["winner"] for r in self.answers(which)}
        assert tasks.list_awaiting_judgment(NAME, self.root) == []
        block = _json(folder, "recommendations.json")["fear"]
        conditions = {c["name"]: c for c in es.load_raw(NAME, self.root)["conditions"]}
        # What a freeze would run, from a copy that is frozen. The fixture's
        # model has no reasoning switch, which a freeze refuses even when
        # forced, so the copy declares none; the conditions are untouched.
        frozen = shutil.copytree(self.root, os.path.join(self.aside, "frozen"))
        copy = es.load_raw(NAME, frozen)
        copy["reasoningEffort"] = "off"
        copy.pop("reasoningMaxTokens", None)
        es.save_raw(copy, frozen)
        es.freeze(NAME, force=True, root=frozen)
        executed = {c.name: c for c in effective_conditions(Manifest.load(NAME, frozen))}
        routes = (None, promote_mod.PromotionPins(sweep_run=self.sweep))
        if which == "ties":
            assert isinstance(block, str)
            assert "fear-recommended" not in conditions
            assert set(executed) == {"baseline"}
            for pins in routes:
                with pytest.raises(promote_mod.PromoteError, match="selected no cell"):
                    promote_mod.promote(NAME, "fear", root=self.root, pins=pins,
                                        log=lambda *_: None)
            return judged
        cell = block["winningCell"]
        assert conditions["fear-recommended"]["selection"] == block
        assert block["judgmentRun"] == judged
        [slot] = executed["fear-recommended"].slots
        assert (slot.layer, slot.alpha) == (cell["layer"], cell["alpha"])
        assert set(executed) == {"baseline", "fear-recommended"}
        for pins in routes:
            out = promote_mod.promote(NAME, "fear", root=self.root, pins=pins,
                                      log=lambda *_: None)
            with open(out["path"], encoding="utf-8") as handle:
                agent = json.load(handle)
            assert agent["promotion"]["judgmentRun"] == judged
            assert [(i["layer"], i["alpha"]) for i in agent["injections"]] \
                == [(cell["layer"], cell["alpha"])]
        return judged


@pytest.fixture
def bench(tmp_path, monkeypatch):
    return Bench(tmp_path, monkeypatch)


def _refused_for(envelope, judged, bench):
    """The refusal names the accepted judgment and when it was made, and both
    commands it prints are the engine's."""
    assert envelope["state"] == "refused" and envelope["changed"] is False
    reason, repair = envelope["error"]["reason"], envelope["error"]["repairAction"]
    stamp = judged[:15]
    made = (f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} "
            f"{stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]} UTC")
    assert (f"sweep run '{bench.sweep}' already has an accepted judgment, run "
            f"'{judged}', made {made}, and ") in reason
    again, sweep = re.findall(r"steerlab-server experiment .*?(?=\. To judge again|$)", repair)
    assert _parses(sweep) == ["experiment", "sweep", NAME]
    return _parses(again)


# --- two processes ---------------------------------------------------------------


@pytest.mark.parametrize("first, second", [("ties", "wins"), ("wins", "ties")])
def test_different_answers_at_once_leave_one_accepted_judgment(bench, first, second):
    """The reviewer's sequence, in both arrival orders: the first process is
    stopped just before it seals, and the second completes meanwhile."""
    holding = Completion(bench, "first", first, "pause before sealing").paused()
    late = Completion(bench, "second", second).finished_or_waiting()
    code, done = holding.go().result()
    late_code, refused = late.result()
    assert len(bench.judged()) == 1, "two accepted judgments of one sweep"
    assert (code, late_code) == (0, 65)
    judged = bench.agrees_on(first)
    assert os.path.basename(done["result"]["runDirectory"]) == judged
    assert done["result"]["reused"] is False
    _refused_for(refused, judged, bench)
    assert bench.unsealed() == []


def test_the_same_answers_at_once_are_one_judgment(bench):
    holding = Completion(bench, "first", "wins", "pause before sealing").paused()
    late = Completion(bench, "second", "wins").finished_or_waiting()
    code, done = holding.go().result()
    late_code, repeated = late.result()
    assert (code, late_code) == (0, 0)
    judged = bench.agrees_on("wins")
    assert bench.unsealed() == []
    assert {os.path.basename(e["result"]["runDirectory"]) for e in (done, repeated)} \
        == {judged}
    assert (done["result"]["reused"], repeated["result"]["reused"]) == (False, True)


def test_a_writer_killed_while_it_held_the_claim_blocks_nobody(bench):
    """Its folder has no marker, so nothing reads it as a judgment, and the
    next completion goes ahead at once."""
    holding = Completion(bench, "first", "ties", "pause before sealing").paused()
    holding.kill()
    [partial] = bench.unsealed()
    assert bench.judged() == []
    assert [r["run"] for r in tasks.list_awaiting_judgment(NAME, bench.root)] == [bench.sweep]
    second = Completion(bench, "second", "wins")
    code, _ = second.result()
    assert code == 0 and IN_PROGRESS not in second._text()
    assert bench.agrees_on("wins") != partial
    assert bench.unsealed() == [partial]


def test_a_writer_stopped_after_sealing_is_finished_by_its_own_answers(bench):
    """Sealed, then killed before the draft write. Different answers are
    refused; the command that refusal prints writes the draft."""
    stopped = Completion(bench, "first", "wins", "stop before the draft")
    stopped.process.wait(timeout=90)
    [judged] = bench.judged()
    before = bench.files()
    assert not es.load_raw(NAME, bench.root).get("conditions")
    code, refused = Completion(bench, "second", "ties").result()
    assert code == 65, "different answers were accepted after the judgment was sealed"
    assert bench.files() == before
    argv = _refused_for(refused, judged, bench)
    assert cli.main(argv + ["--root", bench.root]) in (0, None)
    assert bench.agrees_on("wins") == judged


def test_the_retry_after_sealing_writes_the_draft(bench):
    """A guard: the same answers again finish the draft, as before."""
    Completion(bench, "first", "wins", "stop before the draft").process.wait(timeout=90)
    [judged] = bench.judged()
    assert not es.load_raw(NAME, bench.root).get("conditions")
    code, done = Completion(bench, "second", "wins").result()
    assert code == 0 and done["result"]["reused"] is True and done["changed"] is True
    assert bench.agrees_on("wins") == judged


# --- the HTTP route --------------------------------------------------------------


def _client(bench, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from steerlab_server.api.routes import ServiceState, build_router
    monkeypatch.setenv("STEERLAB_ROOT", bench.root)
    app = FastAPI()
    app.include_router(build_router(ServiceState()))
    return TestClient(app)


def test_the_route_waits_for_the_command_line_and_refuses_other_answers(
        bench, monkeypatch):
    client = _client(bench, monkeypatch)
    holding = Completion(bench, "first", "ties", "pause before sealing").paused()
    answered = []

    def post(which):
        return client.post(f"/api/experiment/{NAME}/sweep/complete-judgment",
                           json={"sweepRun": bench.sweep, "judgments": bench.answers(which)})

    asking = threading.Thread(target=lambda: answered.append(post("wins")))
    asking.start()
    asking.join(timeout=2)  # it waits here; before this change it answered
    assert holding.go().result()[0] == 0
    asking.join(timeout=90)
    assert len(bench.judged()) == 1, "two accepted judgments of one sweep"
    judged = bench.agrees_on("ties")
    [response] = answered
    assert response.status_code == 409
    assert f"already has an accepted judgment, run '{judged}'" in response.json()["detail"]
    assert "To judge again, sweep again" in response.json()["detail"]
    # The accepted answers again are the same judgment.
    again = post("ties")
    assert again.status_code == 200
    assert os.path.basename(again.json()["runDirectory"]) == judged


# --- the claim -------------------------------------------------------------------


def _claimed_elsewhere(bench, *, age):
    """A claim another machine's process took ``age`` seconds ago."""
    from steerlab_server.experiment import completion_claims as claims
    import hashlib
    directory = claims._folder(bench.root)
    key = hashlib.sha256(bench.sweep.encode()).hexdigest()
    path = claims._path(directory, key, 3)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"host": "elsewhere", "pid": 1, "process": "x", "token": "y"}, handle)
    then = time.time() - age
    os.utime(path, (then, then))


def _complete_here(bench, which, log=lambda *_: None):
    return tasks.complete_sweep_judgment(NAME, bench.sweep, bench.answers(which),
                                         bench.root, log=log)


def test_a_wait_that_ends_says_so_and_writes_nothing(bench, monkeypatch):
    from steerlab_server.experiment import completion_claims as claims
    monkeypatch.setattr(claims, "WAIT_SECONDS", 0.5)
    _claimed_elsewhere(bench, age=5)
    before, logs = bench.files(), []
    with pytest.raises(sweep_evidence.SweepCompletionConflict) as refused:
        _complete_here(bench, "wins", logs.append)
    assert "a process on another machine" in str(refused.value)
    assert "had not finished after 0.5 seconds. Nothing was written" in str(refused.value)
    assert "its claim no longer counts after " in refused.value.repair_action
    command = re.search(r"steerlab-server .*?<reviewed-file>", refused.value.repair_action)
    _parses(command.group(0))
    assert [line for line in logs if IN_PROGRESS in line] == logs and len(logs) == 1
    assert bench.files() == before


def test_an_old_claim_from_another_machine_no_longer_counts(bench):
    from steerlab_server.experiment import completion_claims as claims
    _claimed_elsewhere(bench, age=claims.STALE_SECONDS + 5)
    _complete_here(bench, "wins")
    bench.agrees_on("wins")


def test_a_writer_that_was_overtaken_seals_nothing(bench, monkeypatch):
    """It held the claim for so long that another took over and completed the
    sweep: on waking it leaves an unsealed folder, and says so."""
    from steerlab_server.experiment import completion_claims as claims
    real = sweep_evidence._record_judgment_replacements

    def overtaken(*args, **kwargs):
        real(*args, **kwargs)
        monkeypatch.setattr(sweep_evidence, "_record_judgment_replacements", real)
        directory = claims._folder(bench.root)
        [mine] = [e for e in os.listdir(directory) if e.endswith(".json")]
        then = time.time() - claims.STALE_SECONDS - 5
        os.utime(os.path.join(directory, mine), (then, then))
        assert Completion(bench, "other", "wins").result()[0] == 0

    monkeypatch.setattr(sweep_evidence, "_record_judgment_replacements", overtaken)
    with pytest.raises(sweep_evidence.SweepCompletionConflict) as refused:
        _complete_here(bench, "ties")
    [partial] = bench.unsealed()
    assert f"its folder '{partial}' has no judgment-source.json" in str(refused.value)
    assert not [f for f in os.listdir(os.path.join(bench.root, "runs", partial))
                if f.startswith("judgment-source")]
    assert bench.agrees_on("wins") != partial
    # The command again says what was accepted.
    with pytest.raises(sweep_evidence.SweepCompletionConflict, match="already has an accepted"):
        _complete_here(bench, "ties")


def _contend(root, inside, bad, start):
    from steerlab_server.experiment import completion_claims as claims
    claims.POLL_SECONDS = 0.001
    start.wait()
    for turn in range(40):
        with claims.hold(root, "a-sweep", waiting=lambda held: None) as claim:
            try:
                os.mkdir(inside)
            except FileExistsError:
                bad.set()
                return
            if not claim.held():
                bad.set()
            os.rmdir(inside)


def test_only_one_process_holds_the_claim(tmp_path):
    """Eight processes, forty turns each, starting from a dead holder's
    claim: never two inside at once, and one claim file is left."""
    from steerlab_server.experiment import completion_claims as claims
    root, inside = str(tmp_path), str(tmp_path / "inside")
    context = multiprocessing.get_context("spawn")
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    import hashlib
    key = hashlib.sha256(b"a-sweep").hexdigest()
    with open(claims._path(claims._folder(root), key, 1), "w", encoding="utf-8") as handle:
        json.dump({"host": claims._this_host(), "pid": dead.pid}, handle)
    bad, start = context.Event(), context.Event()
    workers = [context.Process(target=_contend, args=(root, inside, bad, start))
               for _ in range(8)]
    for worker in workers:
        worker.start()
    start.set()
    for worker in workers:
        worker.join(timeout=120)
    assert [w.exitcode for w in workers] == [0] * 8 and not bad.is_set()
    left = [e for e in os.listdir(claims._folder(root)) if e != ".gitignore"]
    assert left == [f"{key}.{1 + 8 * 40}.json"]


# --- what is written, and what a repeat may say ----------------------------------

ALONE = r'''
import os, sys
package, root, name, run, rows = sys.argv[1:6]
sys.path.insert(0, package)
import steerlab_server
assert steerlab_server.__file__.startswith(package), steerlab_server.__file__
import json
from steerlab_server.experiment import paths, tasks
def folder(slug, r=None):
    made = os.path.join(root, "runs", "20261221T000000000-" + slug)
    os.makedirs(made)
    return made
paths.make_unique_run_directory = folder
with open(rows, encoding="utf-8") as handle:
    tasks.complete_sweep_judgment(name, run, json.load(handle), root)
'''


@pytest.mark.parametrize("which", ["wins", "ties"])
def test_one_completion_alone_writes_what_it_always_wrote(bench, tmp_path, which):
    """A guard: judgment folder, draft, and log, byte for byte, against the
    engine as it was."""
    if shutil.which("git") is None or subprocess.run(
            ["git", "-C", REPO, "cat-file", "-e", f"{BEFORE}^{{commit}}"],
            capture_output=True).returncode != 0:
        pytest.skip(f"this checkout does not hold {BEFORE}")
    archive = subprocess.run(["git", "-C", REPO, "archive", BEFORE, "Server/steerlab_server"],
                             capture_output=True, check=True)
    (tmp_path / "before").mkdir()
    subprocess.run(["tar", "-x", "-C", str(tmp_path / "before")], input=archive.stdout,
                   check=True)
    driver = tmp_path / "alone.py"
    driver.write_text(ALONE, encoding="utf-8")
    rows = bench.rows("alone", which)
    pristine = shutil.copytree(bench.root, str(tmp_path / "pristine"))
    outcomes = []
    for package in (str(tmp_path / "before" / "Server"), os.path.join(REPO, "Server")):
        shutil.rmtree(bench.root)
        shutil.copytree(pristine, bench.root)
        done = subprocess.run([sys.executable, "-I", str(driver), package, bench.root, NAME,
                               bench.sweep, rows], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-3000:]
        written = bench.files()
        config = f"runs/{bench.judged()[0]}/config.json"
        # When it ran, and which engine it was, are the run's own facts.
        written[config] = re.sub(
            rb'"(appVersion|createdAt|gitCommit|timestamp)": '
            rb'"[^"]*"', b"", written[config])
        outcomes.append((written, done.stdout))
    (old, said), (new, says) = outcomes
    assert sorted(old) == sorted(new) and said == says
    for path in old:
        assert old[path] == new[path], path


def test_a_repeat_with_other_reasons_is_the_same_judgment_and_says_so(bench):
    first = _complete_here(bench, "wins")
    before, logs = bench.files(), []
    rows = [{**row, "confidence": 0.9} for row in bench.answers("wins")]
    assert tasks.complete_sweep_judgment(NAME, bench.sweep, rows, bench.root,
                                         log=logs.append) == first
    assert len([line for line in logs if "were not recorded" in line]) == 1
    assert bench.files() == before


# --- a sweep with one packet and one judge ----------------------------------------


def test_the_printed_command_reads_an_accepted_judgment_of_one_row(tmp_path, monkeypatch):
    """One packet and one judge: the accepted run's ``judgments.jsonl`` is one
    line, which is one JSON object. Sealed, then stopped before the draft; the
    command the refusal prints, run as printed, writes the draft."""
    bench = Bench(tmp_path, monkeypatch, alphas=[0.4])
    assert len(bench.answers("wins")) == 1
    Completion(bench, "first", "wins", "stop before the draft").process.wait(timeout=90)
    [judged] = bench.judged()
    folder = {path: data for path, data in bench.files().items() if judged in path}
    code, refused = Completion(bench, "second", "ties").result()
    assert code == 65
    printed = re.search(r"steerlab-server (experiment complete-sweep-judgment .*?jsonl)",
                        refused["error"]["repairAction"]).group(1)
    assert not es.load_raw(NAME, bench.root).get("conditions")
    done = subprocess.run([sys.executable, "-m", "steerlab_server.cli", *shlex.split(printed)],
                          env={**os.environ, "STEERLAB_ROOT": bench.root},
                          cwd=os.path.join(REPO, "Server"), capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert bench.agrees_on("wins") == judged
    assert {path: data for path, data in bench.files().items() if judged in path} == folder


ROW = {"packetID": "p", "judge": "j", "winner": "A"}
OTHER = {**ROW, "packetID": "q"}


@pytest.mark.parametrize("text, rows, instructions", [
    (json.dumps([ROW]), [ROW], None),
    (json.dumps([ROW, OTHER]), [ROW, OTHER], None),
    (json.dumps(ROW) + "\n" + json.dumps(OTHER) + "\n", [ROW, OTHER], None),
    (json.dumps({"judgments": [ROW]}), [ROW], None),
    (json.dumps({"judgments": [ROW], "instructionsSha256": "ab"}), [ROW], "ab"),
    (json.dumps({"judgments": [ROW], **OTHER}), [ROW], None),
])
def test_every_judgments_file_read_before_is_read_the_same(
        tmp_path, text, rows, instructions):
    """A guard."""
    path = tmp_path / "judgments"
    path.write_text(text, encoding="utf-8")
    assert cli._load_judgments(str(path)) == (rows, instructions)


@pytest.mark.parametrize("text", [
    "", "[]", "{}", "3", "[3]", "{", '{"judgments": []}', '{"judgments": 3}',
    json.dumps({"packetID": "p", "judge": "j"}),
    json.dumps({"instructionsSha256": "ab"}),
    json.dumps({**ROW, "judgments": None}),
    json.dumps({**ROW, "instructionsSha256": "ab"}),
])
def test_every_judgments_file_refused_before_is_still_refused(tmp_path, text):
    """A guard."""
    path = tmp_path / "judgments"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="judgments file"):
        cli._load_judgments(str(path))


def test_the_routes_refusal_names_the_accepted_run_for_the_mac(bench, monkeypatch):
    """The shape the Mac reads (``SweepAlreadyJudged``)."""
    with open(os.path.join(REPO, "Tests", "Fixtures", "cross-engine",
                           "sweep-already-judged.json"), encoding="utf-8") as handle:
        shared = json.load(handle)
    judged = os.path.basename(_complete_here(bench, "wins"))
    response = _client(bench, monkeypatch).post(
        f"/api/experiment/{NAME}/sweep/complete-judgment",
        json={"sweepRun": bench.sweep, "judgments": bench.answers("ties")})
    assert response.status_code == shared["status"]
    body = response.json()
    assert sorted(body) == sorted(shared["body"])
    assert (body["code"], body["judgmentRun"]) == (shared["body"]["code"], judged)
    assert f"already has an accepted judgment, run '{judged}'" in body["detail"]


def test_a_completion_still_in_progress_is_not_called_already_judged(bench, monkeypatch):
    """A guard: the route's other 409 carries no accepted run."""
    from steerlab_server.experiment import completion_claims as claims
    monkeypatch.setattr(claims, "WAIT_SECONDS", 0.2)
    _claimed_elsewhere(bench, age=5)
    response = _client(bench, monkeypatch).post(
        f"/api/experiment/{NAME}/sweep/complete-judgment",
        json={"sweepRun": bench.sweep, "judgments": bench.answers("wins")})
    assert response.status_code == 409 and list(response.json()) == ["detail"]
