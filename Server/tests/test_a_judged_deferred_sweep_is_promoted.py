"""A deferred sweep whose judging is complete is promoted like any other.

A deferred sweep writes blinded packets and leaves its own
``recommendations.json`` entry at "awaiting judgment"; the selection is
computed later, in a judgment run. Promotion read only the sweep's own entry,
so a real, completed winner could not be promoted (ninth review, R5). Both
routes, with no run named and pinned to the sweep run, now read the sweep's
verified completion, under everything promotion already checks.

The second half is a note, never a refusal (N2): promotion with no run named
says so when the run it uses is not the concept's most recent sweep.

Scripted outputs only; no model is loaded.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys

import pytest

from steerlab_server import cli_envelope
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import promote as promote_mod
from steerlab_server.experiment import sweep_selection as sel
from steerlab_server.experiment import tasks

from test_a_sweep_from_before_the_answer_rules import (
    ANSWERED, PLAIN, _continue, _earlier_sweep, _json, _study, earlier_engine,  # noqa: F401
    _fresh_memo)  # noqa: F401
from test_a_sweep_generates_as_its_study_runs import _graded_sweep

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#: The commit the inline comparison below is made against.
BEFORE = "82b4b14d"


def _quiet(*_):
    return None


def _deferred_study(root, name, monkeypatch):
    """The graded study with a judged objective and no judge credential, so
    its sweep emits packets and waits."""
    from test_sweep_promote import _write
    _study(root, name)
    d = es.load_raw(name, root)
    d["sweep"]["selection"] = {"objective": {"metric": "judgeScore"},
                               "constraints": {"coherenceFloor": 0.0}}
    d["judgeRubricFile"] = "prompts/rubrics/r.md"
    d["judgeRubricHash"] = _write(os.path.join(root, "prompts", "rubrics", "r.md"),
                                  "Which response is better?\n")
    d["judges"] = [{"name": "opus-judge", "kind": "claude"}]
    es.save_raw(d, root)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("STEERLAB_JUDGE_KEY_FILE", os.path.join(root, "no-such-key"))


def _emitted(root, name, monkeypatch):
    """A deferred sweep, emitted by the current engine."""
    _deferred_study(root, name, monkeypatch)
    return _emit(root, name, monkeypatch)


def _emit(root, name, monkeypatch):
    run_dir, _ = _graded_sweep(root, name, monkeypatch)
    entry = _json(run_dir, "recommendations.json")["fear"]
    assert isinstance(entry, str) and entry.startswith("awaiting judgment")
    return run_dir


def _complete(root, name, run_dir, *, steered_wins=True):
    """Judge every packet and complete the sweep; the judgment run's folder."""
    from steerlab_server.experiment import paired_judge
    packets = _json(run_dir, "judging-map.json")["packets"]
    judgments = [{"packetID": pid, "judge": "opus-judge",
                  "winner": ("tie" if not steered_wins
                             else "B" if meta["baselineIsA"] else "A"),
                  "model": paired_judge.DEFAULT_JUDGE_MODEL}
                 for pid, meta in packets.items()]
    return tasks.complete_sweep_judgment(
        name, os.path.basename(run_dir), judgments, root, log=_quiet)


def _route(route, name, run_dir, root, log=_quiet, **kwargs):
    pins = (promote_mod.PromotionPins(sweep_run=os.path.basename(run_dir))
            if route == "pinned" else None)
    return promote_mod.promote(name, "fear", root=root, log=log, pins=pins, **kwargs)


def _agents(root):
    return [entry for entry in os.listdir(os.path.join(root, "runs"))
            if "variant" in entry]


def _refused(route, name, run_dir, root, **kwargs):
    with pytest.raises(promote_mod.PromoteError) as refused:
        _route(route, name, run_dir, root, **kwargs)
    assert refused.value.gate == "promotionEvidence"
    assert _agents(root) == []
    return refused.value


def _parses(command):
    """``command`` (with its placeholders) is one the engine's own parser
    accepts: every flag declared, every required one present."""
    words = shlex.split(command.replace("<", "").replace(">", ""))
    assert words[0] == "steerlab-server"
    argv = words[1:]
    spec = next(v for v in cli_envelope.VERB_SPECS
                if (v.family, v.verb) == tuple(argv[:2]))
    flags = [w for w in argv if w.startswith("--")]
    assert set(flags) <= set(spec.value_flags) | set(spec.boolean_flags)
    assert set(spec.required_flags) <= set(flags)
    return argv


# --- the two routes ------------------------------------------------------------

ROUTES = ("no run named", "pinned")


@pytest.mark.parametrize("route", ROUTES)
def test_a_completed_deferred_winner_is_promoted(tmp_path, monkeypatch, route):
    """The reviewer's sequence: emitted, judged, and completed on current
    code, with a real winner."""
    root = str(tmp_path)
    run_dir = _emitted(root, "dw", monkeypatch)
    judgment_dir = _complete(root, "dw", run_dir)
    block = _json(judgment_dir, "recommendations.json")["fear"]
    out = _route(route, "dw", run_dir, root)
    with open(out["path"], encoding="utf-8") as handle:
        written = json.load(handle)
    promotion = written["promotion"]
    assert promotion["promotedBy"] == "criterion"
    assert promotion["sweepRun"] == os.path.basename(run_dir)
    assert promotion["judgmentRun"] == os.path.basename(judgment_dir)
    assert promotion["winningCell"] == block["winningCell"]
    assert promotion["metrics"] == block["metrics"]
    assert promotion["criterion"] == block["criterion"]
    assert sel.SCORED_BEFORE_RULES_KEY not in promotion
    assert written["injections"][0]["layer"] == block["winningCell"]["layer"]
    assert written["injections"][0]["alpha"] == block["winningCell"]["alpha"]
    # The sweep's cells ran at the study's level; so does the agent.
    assert written["reasoningEffort"] == "low"
    # A retry is the same promotion.
    assert _route(route, "dw", run_dir, root)["idempotentReuse"] is True
    # The sweep's own folder is never rewritten.
    assert isinstance(_json(run_dir, "recommendations.json")["fear"], str)


def test_a_study_that_cannot_hold_the_projection_is_promoted_too(tmp_path, monkeypatch):
    """With no projected condition (what a frozen study has), the newest
    sweep is read, and a completed deferred one is a candidate."""
    root = str(tmp_path)
    run_dir = _emitted(root, "fz", monkeypatch)
    judgment_dir = _complete(root, "fz", run_dir)
    d = es.load_raw("fz", root)
    d["conditions"] = [c for c in d["conditions"] if c["name"] != "fear-recommended"]
    es.save_raw(d, root)
    out = _route("no run named", "fz", run_dir, root)
    promotion = out["variant"]["promotion"]
    assert promotion["promotedBy"] == "criterion"
    assert promotion["judgmentRun"] == os.path.basename(judgment_dir)
    assert "notes" not in out


def test_the_projection_need_not_name_its_judgment_run(tmp_path, monkeypatch):
    """A client may save the draft without the key: the sweep run is enough
    to find the completion."""
    root = str(tmp_path)
    run_dir = _emitted(root, "nk", monkeypatch)
    judgment_dir = _complete(root, "nk", run_dir)
    d = es.load_raw("nk", root)
    for condition in d["conditions"]:
        condition.get("selection", {}).pop("judgmentRun", None)
    es.save_raw(d, root)
    out = _route("no run named", "nk", run_dir, root)
    assert out["variant"]["promotion"]["judgmentRun"] == os.path.basename(judgment_dir)


@pytest.mark.parametrize("route", ROUTES)
def test_a_sweep_still_awaiting_judgment_says_how_to_complete_it(
        tmp_path, monkeypatch, route):
    root = str(tmp_path)
    run_dir = _emitted(root, "aw", monkeypatch)
    refused = _refused(route, "aw", run_dir, root)
    run = os.path.basename(run_dir)
    assert "is awaiting judgment for 'fear'" in str(refused)
    assert "only way to promote" not in str(refused)
    for text in (str(refused), refused.repair_action):
        command = re.search(r"steerlab-server experiment complete-sweep-judgment "
                            r".*?<judgments-file>", text).group(0)
        argv = _parses(command)
        assert argv[2:5] == ["aw", "--awaiting-run", run]
    promote_again = refused.repair_action.split("promote again: ")[1]
    argv = _parses(promote_again)
    assert argv[:4] == ["experiment", "promote", "aw", "fear"]
    assert (argv[4:] == ["--sweep-run", run]) is (route == "pinned")


@pytest.mark.parametrize("route", ROUTES)
def test_the_printed_completion_command_completes_the_sweep(
        tmp_path, monkeypatch, route):
    """The command, run through the engine's own entry point with a real
    judgments file, and then the same promotion."""
    from steerlab_server import cli
    from steerlab_server.experiment import paired_judge
    root = str(tmp_path)
    run_dir = _emitted(root, "cc", monkeypatch)
    refused = _refused(route, "cc", run_dir, root)
    command = re.search(r"steerlab-server (experiment complete-sweep-judgment "
                        r".*?<judgments-file>)", str(refused)).group(1)
    rows = os.path.join(root, "rows.json")
    with open(rows, "w", encoding="utf-8") as handle:
        json.dump([{"packetID": pid, "judge": "opus-judge",
                    "winner": "B" if meta["baselineIsA"] else "A",
                    "model": paired_judge.DEFAULT_JUDGE_MODEL}
                   for pid, meta in _json(run_dir, "judging-map.json")["packets"].items()],
                  handle)
    argv = shlex.split(command.replace("<judgments-file>", shlex.quote(rows)))
    assert cli.main(argv + ["--root", root]) in (0, None)
    assert _route(route, "cc", run_dir, root)["variant"]["promotion"]["judgmentRun"]


# --- a completion that cannot be verified ------------------------------------


def _alter_marker(judgment_dir, **changes):
    marker = _json(judgment_dir, "judgment-source.json")
    marker.update(changes)
    with open(os.path.join(judgment_dir, "judgment-source.json"), "w",
              encoding="utf-8") as handle:
        json.dump(marker, handle)


def _break(judgment_dir, how):
    if how == "marker":
        _alter_marker(judgment_dir, experiment="another-study")
    elif how == "packet pin":
        _alter_marker(judgment_dir, packetsSha256="0" * 64)
    else:
        with open(os.path.join(judgment_dir, "judgments.jsonl"), "a",
                  encoding="utf-8") as handle:
            handle.write("{}\n")


BREAKS = {"marker": "experiment 'another-study', expected 'bad'",
          "judgments": "judgments.jsonl does not hash to its stamp",
          "packet pin": "packet pin does not match the sweep's judging manifest"}


@pytest.mark.parametrize("how", sorted(BREAKS))
@pytest.mark.parametrize("route", ROUTES)
def test_a_completion_that_fails_verification_is_refused(
        tmp_path, monkeypatch, route, how):
    root = str(tmp_path)
    run_dir = _emitted(root, "bad", monkeypatch)
    judgment_dir = _complete(root, "bad", run_dir)
    _break(judgment_dir, how)
    refused = _refused(route, "bad", run_dir, root)
    assert BREAKS[how] in str(refused)
    assert os.path.basename(judgment_dir) in str(refused)
    assert "awaiting judgment for" not in str(refused)


@pytest.mark.parametrize("route", ROUTES)
def test_a_copied_judgment_run_does_not_speak_for_itself(tmp_path, monkeypatch, route):
    """Its files verify, but its block names the folder it was copied from."""
    root = str(tmp_path)
    run_dir = _emitted(root, "cp", monkeypatch)
    judgment_dir = _complete(root, "cp", run_dir)
    os.rename(judgment_dir, judgment_dir + "-copy")
    refused = _refused(route, "cp", run_dir, root)
    assert "does not name itself" in str(refused)


def test_by_hand_after_an_unusable_completion_says_so(tmp_path, monkeypatch):
    """An explicit cell and reason still mint; the certificate states what the
    sweep's evidence was, and claims no metrics from it."""
    root = str(tmp_path)
    run_dir = _emitted(root, "bh", monkeypatch)
    _break(_complete(root, "bh", run_dir), "judgments")
    for route in ROUTES:
        promotion = _route(route, "bh", run_dir, root, cell=(2, 0.4), agent_name=route[:2],
                           override_reason="read the grid")["variant"]["promotion"]
        assert promotion["promotedBy"] == "manualOverride"
        assert "does not hash to its stamp" in promotion["selectionOutcome"]
        assert "metrics" not in promotion and "judgmentRun" not in promotion


def test_a_judgment_that_selected_nothing_says_why(tmp_path, monkeypatch):
    root = str(tmp_path)
    run_dir = _emitted(root, "nw", monkeypatch)
    judgment_dir = _complete(root, "nw", run_dir, steered_wins=False)
    reason = _json(judgment_dir, "recommendations.json")["fear"]
    assert isinstance(reason, str)
    for route in ROUTES:
        with pytest.raises(promote_mod.PromoteError) as refused:
            _route(route, "nw", run_dir, root)
        assert f"selected no cell for 'fear': {reason}" in str(refused.value)
    assert _agents(root) == []
    out = _route("pinned", "nw", run_dir, root, cell=(2, 0.4), override_reason="mine")
    promotion = out["variant"]["promotion"]
    assert promotion["selectionOutcome"] == reason
    assert promotion["sweepRun"] == os.path.basename(run_dir)
    assert promotion["judgmentRun"] == os.path.basename(judgment_dir)


def test_a_condition_whose_judgment_run_is_not_here_says_to_fetch_it(
        tmp_path, monkeypatch):
    root = str(tmp_path)
    run_dir = _emitted(root, "nh", monkeypatch)
    judgment_dir = _complete(root, "nh", run_dir)
    shutil.rmtree(judgment_dir)
    refused = _refused("no run named", "nh", run_dir, root)
    assert os.path.basename(judgment_dir) in str(refused)
    assert "not in this workspace's runs/ folder" in str(refused)
    # Completing again would be refused (the draft has changed since the
    # sweep), so that command is not offered.
    assert "complete-sweep-judgment" not in refused.repair_action


def test_a_damaged_marker_elsewhere_is_passed_over(tmp_path, monkeypatch):
    root = str(tmp_path)
    run_dir = _emitted(root, "dm", monkeypatch)
    _complete(root, "dm", run_dir)
    other = os.path.join(root, "runs", "20200101T000000000-exp-x-sweep-judgment")
    os.makedirs(other)
    with open(os.path.join(other, "judgment-source.json"), "w", encoding="utf-8") as h:
        h.write("[]")
    assert _route("pinned", "dm", run_dir, root)["variant"]["promotion"]["judgmentRun"]


# --- two judgment runs, and a changed study ------------------------------------


@pytest.mark.parametrize("route", ROUTES)
def test_the_canonical_judgment_run_is_the_one_used(tmp_path, monkeypatch, route):
    """A second judgment run of the same sweep, valid in itself, that selects
    another cell: the one completion treats as canonical is used."""
    root = str(tmp_path)
    run_dir = _emitted(root, "two", monkeypatch)
    judgment_dir = _complete(root, "two", run_dir)
    second = os.path.join(root, "runs", "20991231T000000000-exp-two-sweep-judgment")
    shutil.copytree(judgment_dir, second)
    recommendations = _json(second, "recommendations.json")
    cell = recommendations["fear"]["winningCell"]
    other = {"layer": 2, "alpha": next(a for a in (0.2, 0.4) if a != cell["alpha"])}
    recommendations["fear"].update(winningCell=other,
                                   judgmentRun=os.path.basename(second))
    body = json.dumps(recommendations).encode()
    with open(os.path.join(second, "recommendations.json"), "wb") as handle:
        handle.write(body)
    _alter_marker(second, recommendationsSha256=hashlib.sha256(body).hexdigest())
    from steerlab_server.experiment import judgment_evidence
    canonical, _ = judgment_evidence.find_judgment_run(
        "two", os.path.basename(run_dir), root)
    promotion = _route(route, "two", run_dir, root)["variant"]["promotion"]
    assert promotion["judgmentRun"] == os.path.basename(canonical) \
        == os.path.basename(judgment_dir)
    assert promotion["winningCell"] == cell


def test_a_study_changed_since_the_sweep_is_still_refused(tmp_path, monkeypatch):
    root = str(tmp_path)
    run_dir = _emitted(root, "ep", monkeypatch)
    _complete(root, "ep", run_dir)
    d = es.load_raw("ep", root)
    d["reasoningMaxTokens"] = 999
    es.save_raw(d, root)
    with pytest.raises(promote_mod.PromoteError) as refused:
        _route("pinned", "ep", run_dir, root)
    assert refused.value.gate == "promotionEpoch"


def test_a_pinned_cell_is_checked_against_the_judged_winner(tmp_path, monkeypatch):
    root = str(tmp_path)
    run_dir = _emitted(root, "pc", monkeypatch)
    _complete(root, "pc", run_dir)
    pins = promote_mod.PromotionPins(sweep_run=os.path.basename(run_dir),
                                     winning_cell=(1, 0.9))
    with pytest.raises(promote_mod.PromoteError, match="the plan is stale"):
        promote_mod.promote("pc", "fear", root=root, log=_quiet, pins=pins)


# --- the answer rules ----------------------------------------------------------


@pytest.mark.parametrize("route", ROUTES)
def test_a_held_deferred_winner_is_still_held(
        tmp_path, monkeypatch, earlier_engine, route):  # noqa: F811
    """Emitted by an engine from before the answer rules, completed here."""
    root = str(tmp_path)
    _deferred_study(root, "hd", monkeypatch)
    run_dir = _earlier_sweep(earlier_engine, root, "hd", steered=[ANSWERED])
    judgment_dir = _complete(root, "hd", run_dir)
    cell = _json(judgment_dir, "recommendations.json")["fear"]["winningCell"]
    refused = _refused(route, "hd", run_dir, root)
    assert "before the answer rules" in str(refused)
    assert f"--cell {cell['layer']}:{cell['alpha']:g} --reason" in refused.repair_action
    promotion = _route(route, "hd", run_dir, root, cell=(cell["layer"], cell["alpha"]),
                       override_reason="read by hand")["variant"]["promotion"]
    assert promotion["promotedBy"] == "manualOverride"
    assert promotion[sel.SCORED_BEFORE_RULES_KEY] is True
    assert promotion["judgmentRun"] == os.path.basename(judgment_dir)


# --- an inline sweep is untouched ----------------------------------------------

COMPARE = r'''
import json, os, sys
package, root, route = sys.argv[1:4]
sys.path.insert(0, package)
import steerlab_server
assert steerlab_server.__file__.startswith(package), steerlab_server.__file__
from steerlab_server.experiment import model_variant, paths, promote
class Clock:
    @staticmethod
    def now(tz): return Clock()
    def strftime(self, form): return "2026-12-21T00:00:00Z"
promote.datetime = Clock
promote.engine_version = lambda: "compared"
paths.make_unique_run_directory = lambda name, r=None: (
    os.makedirs(os.path.join(root, "runs", "minted-" + name)),
    os.path.join(root, "runs", "minted-" + name))[1]
model_variant.paths = paths
run = [r for r in sorted(os.listdir(os.path.join(root, "runs"))) if r.endswith("-sweep")][-1]
kwargs = {"no run named": {}, "sweep_run": {"sweep_run": run},
          "pinned": {"pins": promote.PromotionPins(sweep_run=run)},
          "by hand": {"cell": (2, 0.2), "override_reason": "mine"}}[route]
logs = []
out = promote.promote("in", "fear", root=root, log=logs.append, **kwargs)
print(json.dumps({"out": out, "logs": logs, "file": open(out["path"]).read()}))
'''


@pytest.fixture(scope="module")
def before(tmp_path_factory):
    """The engine's package as it was before this change."""
    if shutil.which("git") is None or subprocess.run(
            ["git", "-C", REPO, "cat-file", "-e", f"{BEFORE}^{{commit}}"],
            capture_output=True).returncode != 0:
        pytest.skip(f"this checkout does not hold {BEFORE}")
    where = tmp_path_factory.mktemp("before")
    archive = subprocess.run(["git", "-C", REPO, "archive", BEFORE,
                              "Server/steerlab_server"], capture_output=True, check=True)
    subprocess.run(["tar", "-x", "-C", str(where)], input=archive.stdout, check=True)
    return str(where / "Server")


@pytest.mark.parametrize("route", ["no run named", "sweep_run", "pinned", "by hand"])
def test_an_inline_sweeps_promotion_is_byte_identical(
        tmp_path, monkeypatch, before, route):
    """A guard: result, log, and agent file, in two processes, against the
    engine as it was."""
    root = str(tmp_path / "workspace")
    os.makedirs(root)
    _study(root, "in")
    _graded_sweep(root, "in", monkeypatch)
    pristine = str(tmp_path / "pristine")
    shutil.copytree(root, pristine)
    driver = tmp_path / "compare.py"
    driver.write_text(COMPARE, encoding="utf-8")
    printed = []
    for package in (before, os.path.join(REPO, "Server")):
        shutil.rmtree(root)
        shutil.copytree(pristine, root)
        done = subprocess.run([sys.executable, "-I", str(driver), package, root, route],
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-3000:]
        printed.append(done.stdout)
    assert printed[0] == printed[1]
    assert "judgmentRun" not in printed[1] and '"notes"' not in printed[1]


# --- N2: the run used is not the most recent ------------------------------------


def _winner_then(root, name, monkeypatch):
    """Sweep A, inline, with a winner the draft now names."""
    _study(root, name)
    run_dir, _ = _graded_sweep(root, name, monkeypatch)
    condition = next(c for c in es.load_raw(name, root)["conditions"]
                     if c["name"] == "fear-recommended")
    return os.path.basename(run_dir), condition


def _promoted_with_note(root, name, used, newer):
    logs: list[str] = []
    out = promote_mod.promote(name, "fear", root=root, log=logs.append)
    assert out["variant"]["promotion"]["sweepRun"] == used
    [note] = out["notes"]
    assert f"'{used}'" in note and f"'{newer}'" in note
    assert [line for line in logs if note in line]
    # The note is about this promotion, not a property of the agent.
    assert "notes" not in out["variant"] and "notes" not in out["variant"]["promotion"]
    argv = _parses(re.search(r"steerlab-server .*$", note).group(0)) \
        if "steerlab-server" in note else None
    return note, argv


def test_the_newer_sweep_found_no_winner(tmp_path, monkeypatch):
    root = str(tmp_path)
    used, _ = _winner_then(root, "n", monkeypatch)
    # Sweep B of the same study: every cell now ties the baseline.
    newer = os.path.basename(_continue(root, "n", None, monkeypatch, steered=PLAIN))
    assert isinstance(_json(os.path.join(root, "runs", newer),
                            "recommendations.json")["fear"], str)
    note, _ = _promoted_with_note(root, "n", used, newer)
    assert "found no eligible winner" in note


def test_the_newer_sweeps_winner_was_held_back(
        tmp_path, monkeypatch, earlier_engine):  # noqa: F811
    root = str(tmp_path)
    used, condition = _winner_then(root, "h", monkeypatch)
    parked = _earlier_sweep(earlier_engine, root, "h", steered=[ANSWERED], park_after=4)
    _continue(root, "h", parked, monkeypatch)
    newer = os.path.basename(parked)
    assert sel.SCORED_BEFORE_RULES_KEY in _json(parked, "recommendations.json")["fear"]
    # The draft names sweep A's winner, whatever B's own projection did.
    es.project_sweep_conditions("h", [condition], [], root)
    note, _ = _promoted_with_note(root, "h", used, newer)
    assert "held back" in note and "before the answer rules" in note


def test_the_newer_sweep_is_awaiting_judgment(tmp_path, monkeypatch):
    root = str(tmp_path)
    run_a = _emitted(root, "w", monkeypatch)
    _complete(root, "w", run_a)
    run_b = _emit(root, "w", monkeypatch)
    note, _ = _promoted_with_note(
        root, "w", os.path.basename(run_a), os.path.basename(run_b))
    assert "awaiting judgment" in note


def test_the_newer_sweep_was_judged_and_selected_nothing(tmp_path, monkeypatch):
    root = str(tmp_path)
    run_a = _emitted(root, "j", monkeypatch)
    _complete(root, "j", run_a)
    run_b = _emit(root, "j", monkeypatch)
    _complete(root, "j", run_b, steered_wins=False)
    note, _ = _promoted_with_note(
        root, "j", os.path.basename(run_a), os.path.basename(run_b))
    assert "found no eligible winner" in note


def test_the_command_line_and_its_envelope_carry_the_note(tmp_path, monkeypatch, capsys):
    from steerlab_server import cli
    root = str(tmp_path)
    used, _ = _winner_then(root, "e", monkeypatch)
    newer = os.path.basename(_continue(root, "e", None, monkeypatch, steered=PLAIN))
    capsys.readouterr()
    assert cli.main(["experiment", "promote", "e", "fear", "--root", root, "--json"]) \
        in (0, None)
    printed = capsys.readouterr()
    result = json.loads(printed.out)["result"]
    [note] = result["notes"]
    assert used in note and newer in note
    assert note in printed.err


@pytest.mark.parametrize("deferred", [False, True])
def test_no_note_when_the_newest_sweep_is_the_one_used(tmp_path, monkeypatch, deferred):
    root = str(tmp_path)
    if deferred:
        _complete(root, "q", _emitted(root, "q", monkeypatch))
        run_dir = _emit(root, "q", monkeypatch)
        # A second completion cannot project over the first; the pinned route
        # and the study with no projection both use the newest.
        d = es.load_raw("q", root)
        d["conditions"] = []
        es.save_raw(d, root)
    else:
        _winner_then(root, "q", monkeypatch)
        run_dir, _ = _graded_sweep(root, "q", monkeypatch)
    if deferred:
        with pytest.raises(promote_mod.PromoteError, match="awaiting judgment"):
            _route("no run named", "q", run_dir, root)
        return
    for route in ROUTES:
        logs: list[str] = []
        out = _route(route, "q", run_dir, root, log=logs.append)
        assert "notes" not in out
        assert out["variant"]["promotion"]["sweepRun"] == os.path.basename(run_dir)
        assert not [line for line in logs if "most recent" in line]


# --- a damaged newer folder never costs a promotion -------------------------------

NEWER = "29990101T000000000-exp-dn-sweep"
#: Damage to the newer folder, and what the note says of it (None: nothing,
#: the folder is passed over). ``{file: text}``; None removes the file.
NOT_USED = "still names the earlier run"
DAMAGED = {
    "snapshot is a list": ({"experiment.json": "[]"}, NOT_USED),
    "snapshot is a number": ({"experiment.json": "5"}, NOT_USED),
    "snapshot is not JSON": ({"experiment.json": "{"}, NOT_USED),
    "snapshot is missing": ({"experiment.json": None}, NOT_USED),
    "snapshot names no study": ({"experiment.json": "{}"}, NOT_USED),
    "recommendations are null": ({"recommendations.json": "null"}, None),
    "recommendations are a number": ({"recommendations.json": "5"}, None),
    "recommendations are a list": ({"recommendations.json": '["fear"]'}, None),
    "recommendations are text": ({"recommendations.json": '"fear"'}, None),
    "recommendations are not JSON": ({"recommendations.json": "{"}, None),
    "recommendations are missing": ({"recommendations.json": None}, None),
    "entry is a number": ({"recommendations.json": '{"fear": 5}'}, None),
    "entry is null": ({"recommendations.json": '{"fear": null}'}, None),
    "entry is a list": ({"recommendations.json": '{"fear": []}'}, None),
    "entry has no winning cell": (
        {"recommendations.json": '{"fear": {"sweepRun": "%s"}}' % NEWER}, None),
    "entry's winning cell is a number": (
        {"recommendations.json":
         '{"fear": {"sweepRun": "%s", "winningCell": 5}}' % NEWER}, None),
    "entry cannot be printed": ({"recommendations.json": '{"fear": "\\ud800"}'}, None),
    "config is missing": ({"config.json": None}, NOT_USED),
    "config is a list": ({"config.json": "[]"}, NOT_USED),
    "config names an odd engine": ({"config.json": '{"substrate": [1]}'}, NOT_USED),
    "grid is missing": ({"sweep.csv": None}, None),
}


def _newer_copy(root, used):
    """The used sweep again, as a later run of its own. Without the vector
    the scripted sweep keeps beside its results: promotion takes the newest
    matching vector, and which one that is is not this test's subject."""
    source, folder = (os.path.join(root, "runs", run) for run in (used, NEWER))
    shutil.copytree(source, folder,
                    ignore=shutil.ignore_patterns("fear.safetensors", "fear.json"))
    path = os.path.join(folder, "recommendations.json")
    entries = _json(folder, "recommendations.json")
    entries["fear"]["sweepRun"] = NEWER
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(entries, handle)
    return folder


@pytest.fixture
def still(monkeypatch):
    """The clock and the agent's folder name stand still, so two promotions
    can be compared byte for byte."""
    from steerlab_server.experiment import paths

    class Clock:
        @staticmethod
        def now(_tz):
            return Clock()

        def strftime(self, _form):
            return "2026-12-21T00:00:00Z"

    unique = paths.make_unique_run_directory

    def minted(name, root=None):
        if not name.startswith("variant-"):
            return unique(name, root)
        where = os.path.join(paths.runs_directory(root), "minted-" + name)
        os.makedirs(where)
        return where

    monkeypatch.setattr(promote_mod, "datetime", Clock)
    monkeypatch.setattr(paths, "make_unique_run_directory", minted)


def _promotion(root, name="dn"):
    """``(result, log, agent file)`` of one promotion, then undone."""
    logs: list[str] = []
    out = promote_mod.promote(name, "fear", root=root, log=logs.append)
    with open(out["path"], "rb") as handle:
        written = handle.read()
    [agent] = _agents(root)
    shutil.rmtree(os.path.join(root, "runs", agent))
    return out, logs, written


def _same_but_for_the_note(root, clean, said):
    out, logs, written = _promotion(root)
    assert written == clean[2]
    notes = out.pop("notes", [])
    assert out == clean[0]
    assert [line for line in logs if not any(n in line for n in notes)] == clean[1]
    if said is None:
        assert notes == []
    else:
        [note] = notes
        assert NEWER in note and said in note


@pytest.mark.parametrize("damage", sorted(DAMAGED))
def test_a_damaged_newer_sweep_changes_nothing(tmp_path, monkeypatch, still, damage):
    root = str(tmp_path)
    used, _ = _winner_then(root, "dn", monkeypatch)
    clean = _promotion(root)
    folder = _newer_copy(root, used)
    files, said = DAMAGED[damage]
    for file, text in files.items():
        path = os.path.join(folder, file)
        if os.path.exists(path):
            os.remove(path)
        if text is not None:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
    _same_but_for_the_note(root, clean, said)


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0,
                    reason="permissions do not bind this user")
def test_an_unreadable_newer_recommendation_changes_nothing(tmp_path, monkeypatch, still):
    root = str(tmp_path)
    used, _ = _winner_then(root, "dn", monkeypatch)
    clean = _promotion(root)
    path = os.path.join(_newer_copy(root, used), "recommendations.json")
    mode = os.stat(path).st_mode
    os.chmod(path, 0)
    try:
        _same_but_for_the_note(root, clean, None)
    finally:
        os.chmod(path, mode)


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0,
                    reason="permissions do not bind this user")
def test_the_note_passes_over_a_folder_that_cannot_be_opened(tmp_path, monkeypatch):
    """A guard on the note alone. The promotion itself still stops at such a
    folder, note or no note: the search for the concept's vector lists every
    run folder (``catalog.list_vectors``)."""
    root = str(tmp_path)
    used, _ = _winner_then(root, "dn", monkeypatch)
    folder = _newer_copy(root, used)
    mode = os.stat(folder).st_mode
    os.chmod(folder, 0)
    try:
        assert promote_mod.newer_sweep_note("dn", "fear", used, root) is None
    finally:
        os.chmod(folder, mode)


def test_a_damaged_newest_sweep_does_not_hide_the_newer_one_behind_it(
        tmp_path, monkeypatch, still):
    root = str(tmp_path)
    used, _ = _winner_then(root, "dn", monkeypatch)
    clean = _promotion(root)
    _newer_copy(root, used)
    damaged = os.path.join(root, "runs", "29990102T000000000-exp-dn-sweep")
    shutil.copytree(os.path.join(root, "runs", NEWER), damaged)
    with open(os.path.join(damaged, "recommendations.json"), "w") as handle:
        handle.write("null")
    _same_but_for_the_note(root, clean, NOT_USED)


def test_a_newer_judgment_with_no_winning_cell_is_not_called_a_winner(
        tmp_path, monkeypatch, still):
    root = str(tmp_path)
    used, _ = _winner_then(root, "dn", monkeypatch)
    clean = _promotion(root)
    folder = _newer_copy(root, used)
    judgment = "29990102T000000000-exp-dn-sweep-judgment"
    texts = {
        "recommendations.json": json.dumps({"fear": {"sweepRun": NEWER}}),
        "judgments.jsonl": "{}\n"}
    marker = {"schema": 1, "experiment": "dn", "sweepRun": NEWER,
              "packetsSha256": "p", "experimentHashAtJudgment": "e",
              "recommendationsSha256": hashlib.sha256(
                  texts["recommendations.json"].encode()).hexdigest(),
              "judgmentsSha256": hashlib.sha256(
                  texts["judgments.jsonl"].encode()).hexdigest()}
    os.makedirs(os.path.join(root, "runs", judgment))
    for where, file, text in [
            (folder, "recommendations.json", '{"fear": "awaiting judgment"}'),
            (folder, "judging-manifest.json",
             '{"packetsSha256": "p", "experimentHash": "e"}'),
            *((os.path.join(root, "runs", judgment), f, t) for f, t in texts.items()),
            (os.path.join(root, "runs", judgment), "judgment-source.json",
             json.dumps(marker))]:
        with open(os.path.join(where, file), "w", encoding="utf-8") as handle:
            handle.write(text)
    _same_but_for_the_note(root, clean, "could not be verified")


def test_the_command_line_promotes_past_a_damaged_newer_sweep(
        tmp_path, monkeypatch, capsys):
    from steerlab_server import cli
    root = str(tmp_path)
    used, _ = _winner_then(root, "dn", monkeypatch)
    folder = _newer_copy(root, used)
    with open(os.path.join(folder, "recommendations.json"), "w") as handle:
        handle.write("null")
    capsys.readouterr()
    assert cli.main(["experiment", "promote", "dn", "fear", "--root", root, "--json"]) \
        in (0, None)
    assert "notes" not in json.loads(capsys.readouterr().out)["result"]
    assert len(_agents(root)) == 1


def test_a_newest_sweep_that_names_another_run_is_still_refused_as_evidence(
        tmp_path, monkeypatch):
    """A guard: with no condition the newest sweep IS the evidence, and one
    whose entry names another run refuses rather than being passed over."""
    root = str(tmp_path)
    used, _ = _winner_then(root, "dn", monkeypatch)
    folder = _newer_copy(root, used)
    entries = _json(folder, "recommendations.json")
    entries["fear"]["sweepRun"] = used
    with open(os.path.join(folder, "recommendations.json"), "w") as handle:
        json.dump(entries, handle)
    d = es.load_raw("dn", root)
    d["conditions"] = []
    es.save_raw(d, root)
    with pytest.raises(promote_mod.PromoteError, match=used):
        promote_mod.promote("dn", "fear", root=root, log=_quiet)
    assert _agents(root) == []


@pytest.mark.parametrize("stamp", ["kept", "removed"])
@pytest.mark.parametrize("changed", [False, True])
def test_the_note_prints_a_command_only_where_it_works(
        tmp_path, monkeypatch, capsys, changed, stamp):
    """Sweep A wins; sweep B wins, of a study whose ``maxTokens`` was changed
    or not; the earlier draft is put back, so it names A again."""
    from steerlab_server import cli
    root = str(tmp_path)
    used, _ = _winner_then(root, "rv", monkeypatch)
    draft = os.path.join(root, "experiments", "rv", "experiment.json")
    with open(draft, encoding="utf-8") as handle:
        saved = handle.read()
    if changed:
        d = es.load_raw("rv", root)
        d["maxTokens"] = 77
        es.save_raw(d, root)
    newer_dir = _continue(root, "rv", None, monkeypatch, steered=ANSWERED)
    newer = os.path.basename(newer_dir)
    assert isinstance(_json(newer_dir, "recommendations.json")["fear"], dict)
    with open(draft, "w", encoding="utf-8") as handle:
        handle.write(saved)
    if stamp == "removed":
        os.remove(os.path.join(newer_dir, "experiment-hash.txt"))
        config = _json(newer_dir, "config.json")
        config.pop("experimentHash", None)
        with open(os.path.join(newer_dir, "config.json"), "w", encoding="utf-8") as handle:
            json.dump(config, handle)

    def ran(*argv):
        capsys.readouterr()
        code = cli.main([*argv, "--root", root, "--json"])
        return code, json.loads(capsys.readouterr().out)

    code, envelope = ran("experiment", "promote", "rv", "fear")
    assert code in (0, None)
    [note] = envelope["result"]["notes"]
    assert f"'{used}'" in note and f"'{newer}'" in note and NOT_USED in note
    if stamp == "removed":
        assert note.endswith("does not record which version of the study it swept")
    elif changed:
        assert note.endswith("and the study has changed since the newer sweep")
    if stamp == "removed" or changed:
        assert "steerlab-server" not in note and "--sweep-run" not in note
        # What the command would have met.
        code, _ = ran("experiment", "promote", "rv", "fear", "--sweep-run", newer)
        assert code == 65
        return
    before = set(_agents(root))
    code, _ = ran(*_parses(re.search(r"steerlab-server .*$", note).group(0)))
    assert code in (0, None)
    [agent] = set(_agents(root)) - before
    [record] = [f for f in os.listdir(os.path.join(root, "runs", agent))
                if f.endswith("-agent.json")]
    assert _json(os.path.join(root, "runs", agent), record)["promotion"]["sweepRun"] == newer
