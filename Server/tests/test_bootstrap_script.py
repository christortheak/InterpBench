"""WS5 provisioning scripts: bootstrap.sh --dry-run emits a parseable JSON
report; the controller-job template refuses unsafe starts and documents the
bind decision + resubmit chain."""

import hashlib
import json
import os
import pathlib
import re
import shutil
import signal
import stat
import subprocess
import time

import pytest

from private_name_guard import (
    assert_names_nothing_private, own_paths, private_names)

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "scripts")
BOOTSTRAP = os.path.join(SCRIPTS, "bootstrap.sh")
BOOTSTRAP_JOB = os.path.join(SCRIPTS, "submit-bootstrap-job.sh")
CONTROLLER = os.path.join(SCRIPTS, "controller-job.sbatch.template")

bash = shutil.which("bash")
pytestmark = pytest.mark.skipif(bash is None, reason="bash not available")


def test_bootstrap_dry_run_emits_parseable_json_report(tmp_path):
    proc = subprocess.run(
        [bash, BOOTSTRAP, "--dry-run",
         "--prefix", str(tmp_path / "env"),
         "--repo", str(tmp_path / "repo"),
         "--workspace", str(tmp_path / "ws"),
         "--hf-cache", str(tmp_path / "hf"),
         "--env-file", str(tmp_path / "cluster.env"),
         "--account", "lab1", "--hello"],
        text=True, capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert report["ok"] is True
    assert report["envFile"] == str(tmp_path / "cluster.env")
    assert report["prefix"] == str(tmp_path / "env")
    steps = report["steps"]
    assert set(steps) == {"condaDetect", "envCreate", "manifestCheck",
                          "torchInstall", "serverInstall", "jlensStage",
                          "envFile", "profileValidate", "helloJob"}
    # Dry run executes nothing: every requested step is only planned.
    assert steps["condaDetect"] == "planned"
    assert steps["helloJob"] == "planned"      # --hello was requested
    # No deployment-manifest.json in the tmp repo -> the packaged-payload
    # verification is honestly skipped (the dev-checkout push path).
    assert steps["manifestCheck"] == "skipped"
    assert not (tmp_path / "cluster.env").exists()


def test_bootstrap_dry_run_marks_skips(tmp_path):
    proc = subprocess.run(
        [bash, BOOTSTRAP, "--dry-run", "--no-torch",
         "--env-file", str(tmp_path / "cluster.env")],
        text=True, capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert report["steps"]["torchInstall"] == "skipped"
    assert report["steps"]["helloJob"] == "skipped"   # no --hello
    # J-lens staging is opt-in: a routine bootstrap must not install the
    # git-pinned reference package (it floors transformers>=5.5) or pull ~4 GB
    # of lens tensors as a side effect.
    assert report["steps"]["jlensStage"] == "skipped"


def test_bootstrap_dry_run_plans_jlens_stage_when_requested(tmp_path):
    proc = subprocess.run(
        [bash, BOOTSTRAP, "--dry-run", "--with-jlens",
         "--hf-cache", str(tmp_path / "hf"),
         "--env-file", str(tmp_path / "cluster.env")],
        text=True, capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert report["steps"]["jlensStage"] == "planned"
    # The plan names the acquisition verb and each model it will fetch. The
    # step DELEGATES rather than carrying its own downloader — pattern scoping,
    # landed-file verification, progress, cancel, and failure triage all live
    # in the verb, and a second copy here is how the two drift apart.
    assert "jlens acquire" in proc.stdout
    assert "acquire: google/gemma-3-27b-it" in proc.stdout
    assert "acquire: google/gemma-3-4b-it" in proc.stdout
    assert str(tmp_path / "hf") in proc.stdout
    assert not (tmp_path / "hf").exists()   # dry run downloads nothing


def test_bootstrap_jlens_step_delegates_instead_of_downloading_itself(tmp_path):
    """One implementation, two entry points (plan §11.0.1).

    Guards the specific regression of reintroducing a bootstrap-resident
    snapshot_download: it would duplicate the verb's scoping and verification,
    and the copy is what silently rots.
    """
    script = open(BOOTSTRAP, encoding="utf-8").read()
    assert "jlens acquire" in script
    assert "snapshot_download" not in script


def test_bootstrap_dry_run_plans_manifest_check_for_packaged_payloads(tmp_path):
    # A pushed PACKAGED payload carries deployment-manifest.json at the repo
    # root; the dry-run plan then includes the sha256 verification step.
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "deployment-manifest.json").write_text("{}")
    proc = subprocess.run(
        [bash, BOOTSTRAP, "--dry-run", "--repo", str(repo),
         "--env-file", str(tmp_path / "cluster.env")],
        text=True, capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert report["steps"]["manifestCheck"] == "planned"
    assert "verify" in proc.stdout


def _platform_lock_name():
    """The lock bootstrap.sh selects on THIS machine, or None (it maps only
    Linux-x86_64 and Darwin-arm64)."""
    import platform
    return {("Linux", "x86_64"): "requirements-linux-x86_64.lock",
            ("Darwin", "arm64"): "requirements-macos-arm64.lock"}.get(
                (platform.system(), platform.machine()))


def test_bootstrap_asks_the_site_index_for_the_locked_torch_version(tmp_path):
    """The BUILD is the site's (its --torch-index), the VERSION is the lock's.
    Plain `pip install torch` installed whatever the index had newest the day
    the node was bootstrapped, so every site drifted from the lock by
    construction (2026-10-20 smoke test: 2.11 against a pin of 2.13)."""
    lock = _platform_lock_name()
    if lock is None:
        pytest.skip("bootstrap.sh selects no lock on this platform")
    server = tmp_path / "repo" / "Server"
    server.mkdir(parents=True)
    (server / lock).write_text(
        "# comment\nnumpy==2.0.0\ntorch==9.8.7\n    # via steerlab-server\n"
        "transformers==5.15.0\n", encoding="utf-8")
    proc = subprocess.run(
        [bash, BOOTSTRAP, "--dry-run", "--repo", str(tmp_path / "repo"),
         "--env-file", str(tmp_path / "cluster.env"),
         "--torch-index", "https://example.invalid/whl/cu128"],
        text=True, capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert ("[torchInstall]    pip install torch==9.8.7 --index-url "
            "https://example.invalid/whl/cu128") in proc.stdout
    # The lock install still leaves the torch stack to the site, CUDA runtime
    # included, and holds the site's torch while it installs.
    assert "minus torch/nvidia-*/cuda-*/triton" in proc.stdout
    assert "the site's torch held" in proc.stdout


def test_without_a_lock_bootstrap_asks_for_the_index_default_torch(tmp_path):
    proc = subprocess.run(
        [bash, BOOTSTRAP, "--dry-run", "--repo", str(tmp_path / "repo"),
         "--env-file", str(tmp_path / "cluster.env"), "--no-lock",
         "--torch-index", "https://example.invalid/whl/cu128"],
        text=True, capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert ("[torchInstall]    pip install torch --index-url "
            "https://example.invalid/whl/cu128") in proc.stdout


def _torch_step_run(tmp_path, pinned_install, lock_text="torch==9.8.7\n"):
    """Run bootstrap.sh for real up to and past its torch step, with a fake
    conda on PATH and a stub `python` in the prefix that plays pip:
    `pip install torch==9.8.7` (the lock's version) answers
    ``pinned_install`` (stdout text, exit code); everything else, the
    fallback's own versioned install included, succeeds. Returns the process
    and the stub's argument log."""
    lock = _platform_lock_name()
    if lock is None:
        pytest.skip("bootstrap.sh selects no lock on this platform")
    server = tmp_path / "repo" / "Server"
    server.mkdir(parents=True)
    (server / lock).write_text(lock_text, encoding="utf-8")
    bindir = tmp_path / "fakebin"
    _scriptbin(bindir, "conda", "exit 0\n")
    calls = tmp_path / "pip-calls.log"
    message, status = pinned_install
    _scriptbin(tmp_path / "env" / "bin", "python", f"""
echo "$*" >> {calls}
case "$*" in
  *"pip install torch==9.8.7 "*) printf '%s\\n' {message!r}; exit {status} ;;
esac
exit 0
""")
    proc = subprocess.run(
        [bash, BOOTSTRAP, "--repo", str(tmp_path / "repo"),
         "--prefix", str(tmp_path / "env"),
         "--env-file", str(tmp_path / "cluster.env"),
         "--torch-index", "https://example.invalid/whl/cu128"],
        text=True, capture_output=True, check=False, timeout=120,
        env=_guardable_env(PATH=f"{bindir}:/usr/bin:/bin", HOME=str(tmp_path),
                           SLURM_JOB_ID="123456"))
    return proc, calls.read_text(encoding="utf-8").splitlines()


def test_only_a_missing_torch_version_falls_back_to_the_index_default(tmp_path):
    proc, calls = _torch_step_run(tmp_path, (
        "ERROR: Could not find a version that satisfies the requirement "
        "torch==9.8.7 (from versions: 2.5.1+cu128, 2.6.0+cu128)\n"
        "ERROR: No matching distribution found for torch==9.8.7", 1))
    assert _report(proc)["steps"]["torchInstall"] == "ok"
    # By number, the index's newest: plain `torch` would keep a torch installed
    # from elsewhere as "already satisfied" (2026-10-22).
    assert calls[:2] == [
        "-m pip install torch==9.8.7 --index-url https://example.invalid/whl/cu128",
        "-m pip install torch==2.6.0+cu128 --index-url https://example.invalid/whl/cu128"]
    assert "does not offer torch==9.8.7" in proc.stdout
    assert "installing that index's own newest, torch==2.6.0+cu128" in proc.stdout


def test_any_other_torch_failure_fails_the_step_without_an_unpinned_install(
        tmp_path):
    """A quota, a dropped download, or a resolver conflict on a version the
    index DOES carry is that failure — never quietly an unpinned torch."""
    proc, calls = _torch_step_run(tmp_path, (
        "ERROR: Could not install packages due to an OSError: "
        "[Errno 122] Disk quota exceeded", 1))
    assert _report(proc)["steps"]["torchInstall"] == "failed"
    assert not any(c.startswith("-m pip install torch --index-url") for c in calls)
    assert "does not offer" not in proc.stdout


def test_an_unreachable_index_fails_the_step_and_installs_nothing_unpinned(
        tmp_path):
    """No egress prints the same two lines with `(from versions: none)`: the
    index never answered, so nothing says the version is missing. A fallback
    there would keep an old torch while reporting success, or install the
    newest unpinned once the outage clears."""
    proc, calls = _torch_step_run(tmp_path, (
        "ERROR: Could not find a version that satisfies the requirement "
        "torch==9.8.7 (from versions: none)\n"
        "ERROR: No matching distribution found for torch==9.8.7", 1))
    assert _report(proc)["steps"]["torchInstall"] == "failed"
    assert not any(c.startswith("-m pip install torch --index-url") for c in calls)
    assert "does not offer" not in proc.stdout


def test_the_torch_pin_is_read_without_line_ends_hashes_or_markers(tmp_path):
    proc, calls = _torch_step_run(
        tmp_path, ("Successfully installed torch-9.8.7+cu128", 0),
        lock_text=("torch==9.8.7 ; sys_platform == 'linux' \\\r\n"
                   "    --hash=sha256:abc\r\n"))
    assert _report(proc)["steps"]["torchInstall"] == "ok"
    assert calls[0] == (
        "-m pip install torch==9.8.7 --index-url https://example.invalid/whl/cu128")


def test_bootstrap_rejects_unknown_flag():
    proc = subprocess.run([bash, BOOTSTRAP, "--frobnicate"],
                          text=True, capture_output=True, check=False)
    assert proc.returncode == 64
    assert "unknown flag" in proc.stderr


def test_bootstrap_syntax_ok():
    assert subprocess.run([bash, "-n", BOOTSTRAP]).returncode == 0
    assert subprocess.run([bash, "-n", BOOTSTRAP_JOB]).returncode == 0
    assert subprocess.run([bash, "-n", CONTROLLER]).returncode == 0


def test_bootstrap_job_dry_run_is_scheduler_free(tmp_path):
    """The app can review the exact plan from a login host without sbatch;
    only the confirmed real run crosses into a CPU allocation."""
    proc = subprocess.run(
        [bash, BOOTSTRAP_JOB,
         "--bootstrap-script", BOOTSTRAP,
         "--job-workspace", str(tmp_path / "ws"),
         "--job-partition", "batch",
         "--job-cpus", "4", "--job-memory", "16G",
         "--job-walltime", "02:00:00", "--dry-run", "--",
         "--repo", str(tmp_path / "repo"),
         "--workspace", str(tmp_path / "ws"),
         "--hf-cache", str(tmp_path / "hf")],
        text=True, capture_output=True, check=False,
        env={**os.environ, "PATH": "/usr/bin:/bin"})
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert report["steps"]["envCreate"] == "planned"
    assert not (tmp_path / "ws").exists()


def test_bootstrap_job_runs_inside_cpu_allocation_and_streams_log(tmp_path):
    """--wait is the historical foreground follow, now opt-in."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake_bootstrap = tmp_path / "bootstrap.sh"
    fake_bootstrap.write_text(
        "#!/bin/bash\n"
        "echo bootstrap-on-${SLURM_JOB_ID:-none}\n"
        "echo '{\"ok\":true,\"steps\":{\"condaDetect\":\"ok\"},"
        "\"envFile\":\"/home/me/e\",\"prefix\":\"/home/me/p\"}'\n",
        encoding="utf-8")
    fake_bootstrap.chmod(fake_bootstrap.stat().st_mode | stat.S_IXUSR)

    # The fake scheduler executes synchronously but honors the generated log
    # directive. That is enough to exercise script rendering, status handoff,
    # log forwarding, and final exit propagation without a Slurm install.
    fake_sbatch = bindir / "sbatch"
    fake_sbatch.write_text(
        "#!/bin/bash\n"
        "job=\"${@: -1}\"\n"
        "log=$(sed -n 's/^#SBATCH --output=//p' \"$job\")\n"
        "SLURM_JOB_ID=4242 bash \"$job\" > \"$log\" 2>&1\n"
        "echo 4242\n",
        encoding="utf-8")
    fake_sbatch.chmod(fake_sbatch.stat().st_mode | stat.S_IXUSR)
    fake_squeue = bindir / "squeue"
    fake_squeue.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    fake_squeue.chmod(fake_squeue.stat().st_mode | stat.S_IXUSR)

    workspace = tmp_path / "workspace"
    env = {**os.environ, "PATH": f"{bindir}:/usr/bin:/bin",
           "HOME": str(tmp_path), "USER": "tester",
           "STEERLAB_BOOTSTRAP_POLL_SECONDS": "0"}
    proc = subprocess.run(
        [bash, BOOTSTRAP_JOB, "--wait",
         "--bootstrap-script", str(fake_bootstrap),
         "--job-workspace", str(workspace),
         "--job-partition", "batch", "--job-cpus", "4",
         "--job-memory", "16G", "--job-walltime", "02:00:00", "--"],
        text=True, capture_output=True, check=False, env=env)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert "STEERLAB_BOOTSTRAP_JOB_ID=4242" in proc.stdout
    assert "bootstrap-on-4242" in proc.stdout
    assert "completed successfully" in proc.stdout

    scripts = list(workspace.glob("steerlab-bootstrap.*.sbatch"))
    assert len(scripts) == 1
    rendered = scripts[0].read_text(encoding="utf-8")
    assert "#SBATCH --partition=batch" in rendered
    assert "#SBATCH --cpus-per-task=4" in rendered
    assert "#SBATCH --mem=16G" in rendered
    assert "#SBATCH --gres" not in rendered
    assert "#SBATCH --export=NONE" in rendered


def test_bootstrap_job_takes_the_setup_class_from_the_rendered_env_and_flags(tmp_path):
    """WP5 Step 9 (audit c19): the setup job's shape is SITE data.

    Two carriers, in this precedence: the app resolves `scheduler.setupJob` and
    passes flags (inside the reviewed plan hash), and a hand run on the login
    host picks the same facts out of the rendered env file it sourced. The
    script's own literals are only the floor under both. The class's own
    `--job-extra-sbatch` directives are emitted; the site-WIDE placement
    directives deliberately are not (audit §6.x item 1: a CPU-only job pinned
    to GPU node features queues forever)."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in ("sbatch", "squeue"):
        stub = bindir / name
        stub.write_text("#!/bin/bash\necho 4242\n", encoding="utf-8")
        stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    fake_bootstrap = tmp_path / "bootstrap.sh"
    fake_bootstrap.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")

    def submit(workspace, *extra, **env_extra):
        env = {**os.environ, "PATH": f"{bindir}:/usr/bin:/bin",
               "HOME": str(tmp_path), "USER": "tester", **env_extra}
        proc = subprocess.run(
            [bash, BOOTSTRAP_JOB, "--bootstrap-script", str(fake_bootstrap),
             "--job-workspace", str(workspace), "--job-partition", "batch",
             *extra, "--"],
            text=True, capture_output=True, check=False, env=env)
        return proc, workspace

    # 1. The rendered env file's setup keys, with no flags at all.
    proc, workspace = submit(
        tmp_path / "ws-env",
        STEERLAB_SETUP_CPUS="6", STEERLAB_SETUP_MEMORY="32G",
        STEERLAB_SETUP_WALLTIME="03:00:00",
        STEERLAB_SETUP_EXTRA_SBATCH="--hint=nomultithread --nice=50")
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    script = next(workspace.glob("steerlab-bootstrap.*.sbatch")).read_text()
    assert "#SBATCH --cpus-per-task=6" in script
    assert "#SBATCH --mem=32G" in script
    assert "#SBATCH --time=03:00:00" in script
    assert "#SBATCH --hint=nomultithread" in script
    assert "#SBATCH --nice=50" in script

    # 2. Flags win over the environment, and REPLACE its directive list.
    proc, workspace = submit(
        tmp_path / "ws-flags", "--job-cpus", "2", "--job-memory", "8G",
        "--job-extra-sbatch", "--nice=100",
        STEERLAB_SETUP_CPUS="6", STEERLAB_SETUP_EXTRA_SBATCH="--hint=nomultithread")
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    script = next(workspace.glob("steerlab-bootstrap.*.sbatch")).read_text()
    assert "#SBATCH --cpus-per-task=2" in script
    assert "#SBATCH --mem=8G" in script
    assert "#SBATCH --nice=100" in script
    assert "nomultithread" not in script

    # 3. A directive that is not one is refused, not written into a job script.
    proc, _ = submit(tmp_path / "ws-bad", "--job-extra-sbatch", "; rm -rf /")
    assert proc.returncode == 64
    assert "invalid --job-extra-sbatch" in proc.stderr


def test_bootstrap_job_honors_queue_seam_and_does_not_mistake_query_error_for_exit(
        tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    query_marker = tmp_path / "query.seen"
    fake_bootstrap = tmp_path / "bootstrap.sh"
    fake_bootstrap.write_text(
        "#!/bin/bash\n"
        f"while [ ! -f {query_marker!s} ]; do sleep 0.01; done\n"
        "echo '{\"ok\":true,\"steps\":{},\"envFile\":null,\"prefix\":null}'\n",
        encoding="utf-8")
    fake_bootstrap.chmod(fake_bootstrap.stat().st_mode | stat.S_IXUSR)

    fake_sbatch = bindir / "sbatch"
    fake_sbatch.write_text(
        "#!/bin/bash\n"
        "job=\"${@: -1}\"\n"
        "log=$(sed -n 's/^#SBATCH --output=//p' \"$job\")\n"
        "(SLURM_JOB_ID=4343 bash \"$job\" > \"$log\" 2>&1) &\n"
        "echo 4343\n",
        encoding="utf-8")
    fake_sbatch.chmod(fake_sbatch.stat().st_mode | stat.S_IXUSR)
    query_log = tmp_path / "query.log"
    queue_wrapper = bindir / "queue-wrapper"
    queue_wrapper.write_text(
        "#!/bin/bash\n"
        f"echo \"$*\" >> {query_log!s}\n"
        # Release the job only once the FOLLOW loop's own `-j` query has run
        # (the pre-submit adoption guard asks a different, by-name question),
        # so the wait loop is guaranteed to meet the failing query.
        f'case "$*" in *" -j "*) touch {query_marker!s} ;; esac\n'
        "echo temporarily-unavailable >&2\n"
        "exit 2\n",
        encoding="utf-8")
    queue_wrapper.chmod(queue_wrapper.stat().st_mode | stat.S_IXUSR)

    workspace = tmp_path / "workspace"
    env = {**os.environ, "PATH": f"{bindir}:/usr/bin:/bin",
           "HOME": str(tmp_path), "USER": "tester",
           "STEERLAB_SLURM_SQUEUE": "queue-wrapper",
           "STEERLAB_BOOTSTRAP_POLL_SECONDS": "0.01",
           "STEERLAB_BOOTSTRAP_HEARTBEAT_POLLS": "2"}
    proc = subprocess.run(
        [bash, BOOTSTRAP_JOB, "--wait",
         "--bootstrap-script", str(fake_bootstrap),
         "--job-workspace", str(workspace),
         "--job-partition", "batch", "--job-cpus", "1",
         "--job-memory", "1G", "--job-walltime", "00:10:00", "--"],
        text=True, capture_output=True, check=False, env=env, timeout=5)

    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert "queue query failed; job 4343 may still be active" in proc.stderr
    assert "completed successfully" in proc.stdout
    assert "-h -j 4343 -o %T" in query_log.read_text(encoding="utf-8")


# --- submit/wait split + durable adoption (review finding 5) ---------------
#
# The defect: the helper submitted and then held the SSH session open for the
# whole bootstrap. A sleeping Mac or a dropped connection between sbatch and
# the end of the poll loop lost every record of a job that was really
# submitted, so a retry queued a SECOND bootstrap.


def _scriptbin(directory, name, body):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text("#!/bin/bash\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _detached_slurm(tmp_path):
    """A fake scheduler that ACCEPTS the job and leaves it queued forever, plus
    a squeue whose answer is driven by env vars. This is the shape the defect
    lives in: the job exists, but nothing about it has finished."""
    bindir = tmp_path / "bin"
    fake_bootstrap = tmp_path / "bootstrap.sh"
    fake_bootstrap.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    fake_bootstrap.chmod(fake_bootstrap.stat().st_mode | stat.S_IXUSR)
    _scriptbin(bindir, "sbatch",
               'echo "$@" >> "$FAKE_SBATCH_CALLS"\necho 5150\n')
    # `-n <name>` is the by-name backstop query; anything else is `-j <id>`.
    _scriptbin(bindir, "squeue",
               'case "$*" in *" -n "*) printf "%s" "${FAKE_BY_NAME:-}"'
               ' ; [ -n "${FAKE_BY_NAME:-}" ] && echo ; exit 0 ;; esac\n'
               '[ "${FAKE_SQUEUE_FAILS:-0}" = "1" ] && '
               '{ echo unavailable >&2; exit 2; }\n'
               # What Slurm answers for a job it no longer remembers.
               '[ "${FAKE_SQUEUE_FORGOT:-0}" = "1" ] && '
               '{ echo "slurm_load_jobs error: Invalid job id specified" >&2;'
               ' exit 1; }\n'
               'printf "%s" "${FAKE_STATE:-}"\n'
               '[ -n "${FAKE_STATE:-}" ] && echo\nexit 0\n')
    return bindir, fake_bootstrap


def _submit(tmp_path, bindir, fake_bootstrap, workspace, *extra, **env_extra):
    env = {**os.environ, "PATH": f"{bindir}:/usr/bin:/bin",
           "HOME": str(tmp_path), "USER": "tester",
           "FAKE_SBATCH_CALLS": str(tmp_path / "sbatch.calls"),
           **env_extra}
    return subprocess.run(
        [bash, BOOTSTRAP_JOB, *extra,
         "--bootstrap-script", str(fake_bootstrap),
         "--job-workspace", str(workspace),
         "--job-partition", "batch", "--job-cpus", "1",
         "--job-memory", "1G", "--job-walltime", "00:10:00", "--"],
        text=True, capture_output=True, check=False, env=env, timeout=10)


def _status(tmp_path, bindir, workspace, *extra, **env_extra):
    env = {**os.environ, "PATH": f"{bindir}:/usr/bin:/bin",
           "HOME": str(tmp_path), "USER": "tester", **env_extra}
    return subprocess.run(
        [bash, BOOTSTRAP_JOB, "--status", "--job-workspace", str(workspace),
         *extra],
        text=True, capture_output=True, check=False, env=env, timeout=10)


def _verdict(proc):
    for line in proc.stdout.splitlines():
        if line.startswith("STEERLAB_BOOTSTRAP_STATUS="):
            return line.split("=", 1)[1].split(" ", 1)[0]
    return None


def _breadcrumb(workspace):
    text = (workspace / "steerlab-bootstrap.pending").read_text(encoding="utf-8")
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


def test_bootstrap_job_submits_and_returns_without_holding_the_connection(
        tmp_path):
    """The default no longer waits: sbatch, print the durable handles, exit.

    The job id and its status file must be on stdout BEFORE anything can be
    interrupted — that is the whole recovery contract with the caller.
    """
    bindir, fake_bootstrap = _detached_slurm(tmp_path)
    workspace = tmp_path / "workspace"
    proc = _submit(tmp_path, bindir, fake_bootstrap, workspace,
                   FAKE_STATE="PENDING")
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert "STEERLAB_BOOTSTRAP_JOB_ID=5150" in proc.stdout
    assert "STEERLAB_BOOTSTRAP_STATUS_FILE=" in proc.stdout
    assert "submitted and detached" in proc.stdout
    # It did NOT follow the job.
    assert "completed successfully" not in proc.stdout
    assert "state PENDING" not in proc.stdout

    crumb = _breadcrumb(workspace)
    assert crumb["jobID"] == "5150"
    assert crumb["statusFile"].endswith(".status")
    assert crumb["log"].endswith(".log")
    # The breadcrumb points at the job the caller was told about.
    assert f"STEERLAB_BOOTSTRAP_STATUS_FILE={crumb['statusFile']}" in proc.stdout


def test_bootstrap_status_reads_the_queue_then_the_status_file(tmp_path):
    bindir, fake_bootstrap = _detached_slurm(tmp_path)
    workspace = tmp_path / "workspace"
    _submit(tmp_path, bindir, fake_bootstrap, workspace, FAKE_STATE="PENDING")
    status_file = pathlib.Path(_breadcrumb(workspace)["statusFile"])

    # Queued, then running: read from the scheduler.
    assert _verdict(_status(tmp_path, bindir, workspace,
                            FAKE_STATE="PENDING")) == "pending"
    assert _verdict(_status(tmp_path, bindir, workspace,
                            FAKE_STATE="RUNNING")) == "running"
    # The job's own status file outranks the queue, in both directions.
    status_file.write_text("0\n", encoding="utf-8")
    assert _verdict(_status(tmp_path, bindir, workspace,
                            FAKE_STATE="RUNNING")) == "completed-ok"
    status_file.write_text("17\n", encoding="utf-8")
    assert _verdict(_status(tmp_path, bindir, workspace,
                            FAKE_STATE="")) == "completed-code-17"
    # Gone from the queue with no status record: the job died unrecorded.
    status_file.unlink()
    assert _verdict(_status(tmp_path, bindir, workspace,
                            FAKE_STATE="")) == "vanished"
    # A FAILED query is never proof of death — the repository's standing rule.
    assert _verdict(_status(tmp_path, bindir, workspace,
                            FAKE_SQUEUE_FAILS="1")) == "unknown"


def test_a_job_the_scheduler_has_forgotten_has_left_the_queue(tmp_path):
    """Slurm forgets a finished job within minutes, and then answers a query
    by id with "Invalid job id specified" and a non-zero status. That is an
    answer about the job, not a failed query. A job that ended without
    recording its exit (cancelled, or killed at its walltime) was `unknown`
    from then on: the caller polled it for hours and no verb could close the
    record of it. It is `vanished`, as a job the queue has dropped is.

    Not for a job submitted within the last five minutes: a scheduler keeps a
    finished job in view at least that long, so those words about so young a
    job mean the query's view lags the submission, and the job may be alive."""
    bindir, fake_bootstrap = _detached_slurm(tmp_path)
    workspace = tmp_path / "workspace"
    _submit(tmp_path, bindir, fake_bootstrap, workspace, FAKE_STATE="PENDING")
    crumb = workspace / "steerlab-bootstrap.pending"
    status_file = pathlib.Path(_breadcrumb(workspace)["statusFile"])
    calls = tmp_path / "sbatch.calls"

    def submissions():
        return len(calls.read_text(encoding="utf-8").splitlines())

    # Just submitted: the job cannot have been forgotten yet. Unknown, as
    # every failed query is, and a retry adopts it and submits nothing.
    assert _verdict(_status(tmp_path, bindir, workspace,
                            FAKE_SQUEUE_FORGOT="1")) == "unknown"
    _submit(tmp_path, bindir, fake_bootstrap, workspace, FAKE_SQUEUE_FORGOT="1")
    assert submissions() == 1

    # Ten minutes on, the same answer is the scheduler having forgotten it.
    then = time.time() - 600
    os.utime(crumb, (then, then))
    assert _verdict(_status(tmp_path, bindir, workspace,
                            FAKE_SQUEUE_FORGOT="1")) == "vanished"
    # The job's own status file still outranks the queue.
    status_file.write_text("0\n", encoding="utf-8")
    assert _verdict(_status(tmp_path, bindir, workspace,
                            FAKE_SQUEUE_FORGOT="1")) == "completed-ok"
    status_file.unlink()
    # Any other failed query is still no evidence that the job ended.
    assert _verdict(_status(tmp_path, bindir, workspace,
                            FAKE_SQUEUE_FAILS="1")) == "unknown"
    # A job named by id that is not the breadcrumb's is not known to be young.
    assert _verdict(_status(tmp_path, bindir, workspace, "--job-id", "77",
                            FAKE_SQUEUE_FORGOT="1")) == "vanished"

    # The pre-submit guard reads the same answers: a retry adopts a job whose
    # query failed, and does not adopt one the scheduler has forgotten.
    held = _submit(tmp_path, bindir, fake_bootstrap, workspace,
                   FAKE_SQUEUE_FAILS="1")
    assert submissions() == 1, held.stdout
    again = _submit(tmp_path, bindir, fake_bootstrap, workspace,
                    FAKE_SQUEUE_FORGOT="1")
    assert again.returncode == 0, (again.stdout, again.stderr)
    assert submissions() == 2


def test_bootstrap_status_forwards_the_job_log_so_the_report_survives(tmp_path):
    """The caller used to parse bootstrap's JSON report out of the streamed
    log. With the wait removed, a terminal status must carry that log tail —
    or a detached bootstrap could never report which step failed."""
    bindir, fake_bootstrap = _detached_slurm(tmp_path)
    workspace = tmp_path / "workspace"
    _submit(tmp_path, bindir, fake_bootstrap, workspace, FAKE_STATE="PENDING")
    crumb = _breadcrumb(workspace)
    pathlib.Path(crumb["log"]).write_text(
        "installing…\n"
        '{"ok":true,"steps":{"condaDetect":"ok"},"envFile":"/home/me/e",'
        '"prefix":"/home/me/p"}\n', encoding="utf-8")
    pathlib.Path(crumb["statusFile"]).write_text("0\n", encoding="utf-8")

    proc = _status(tmp_path, bindir, workspace, FAKE_STATE="")
    assert proc.returncode == 0, proc.stderr
    assert _verdict(proc) == "completed-ok"
    # The report is the LAST json line, exactly as the transcript parser wants.
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert report["prefix"] == "/home/me/p"


def test_bootstrap_job_adopts_an_in_flight_job_instead_of_resubmitting(
        tmp_path):
    """The heart of the fix: a retry after a dropped connection must find the
    job that is already queued, not queue a second one."""
    bindir, fake_bootstrap = _detached_slurm(tmp_path)
    workspace = tmp_path / "workspace"
    _submit(tmp_path, bindir, fake_bootstrap, workspace, FAKE_STATE="PENDING")
    calls = (tmp_path / "sbatch.calls").read_text(encoding="utf-8")
    assert len(calls.splitlines()) == 1

    again = _submit(tmp_path, bindir, fake_bootstrap, workspace,
                    FAKE_STATE="RUNNING")
    assert again.returncode == 0, (again.stdout, again.stderr)
    assert "STEERLAB_BOOTSTRAP_ADOPT=5150" in again.stdout
    assert "STEERLAB_BOOTSTRAP_JOB_ID=5150" in again.stdout
    assert _verdict(again) == "running"
    # Nothing was submitted the second time.
    assert (tmp_path / "sbatch.calls").read_text(encoding="utf-8") == calls

    # An unreadable queue adopts too: an unproven death never licenses a
    # resubmit (the same doctrine the controller layer already enforces).
    unreadable = _submit(tmp_path, bindir, fake_bootstrap, workspace,
                         FAKE_SQUEUE_FAILS="1")
    assert "STEERLAB_BOOTSTRAP_ADOPT=5150" in unreadable.stdout
    assert (tmp_path / "sbatch.calls").read_text(encoding="utf-8") == calls

    # --force-new is the operator's override.
    forced = _submit(tmp_path, bindir, fake_bootstrap, workspace, "--force-new",
                     FAKE_STATE="RUNNING")
    assert "STEERLAB_BOOTSTRAP_ADOPT" not in forced.stdout
    assert len((tmp_path / "sbatch.calls").read_text(
        encoding="utf-8").splitlines()) == 2


def test_bootstrap_job_resubmits_once_the_recorded_job_has_finished(tmp_path):
    bindir, fake_bootstrap = _detached_slurm(tmp_path)
    workspace = tmp_path / "workspace"
    _submit(tmp_path, bindir, fake_bootstrap, workspace, FAKE_STATE="PENDING")
    pathlib.Path(_breadcrumb(workspace)["statusFile"]).write_text(
        "0\n", encoding="utf-8")
    again = _submit(tmp_path, bindir, fake_bootstrap, workspace, FAKE_STATE="")
    assert "STEERLAB_BOOTSTRAP_ADOPT" not in again.stdout
    assert len((tmp_path / "sbatch.calls").read_text(
        encoding="utf-8").splitlines()) == 2


def test_bootstrap_job_falls_back_to_the_queue_when_the_breadcrumb_is_gone(
        tmp_path):
    """A cleaned scratch directory loses the breadcrumb but not the job. Only
    then is the broader by-name query asked (it could match another
    workspace's bootstrap, which is why it is the backstop, not the rule)."""
    bindir, fake_bootstrap = _detached_slurm(tmp_path)
    workspace = tmp_path / "workspace"
    _submit(tmp_path, bindir, fake_bootstrap, workspace, FAKE_STATE="PENDING")
    (workspace / "steerlab-bootstrap.pending").unlink()
    again = _submit(tmp_path, bindir, fake_bootstrap, workspace,
                    FAKE_BY_NAME="5150 RUNNING", FAKE_STATE="RUNNING")
    assert "STEERLAB_BOOTSTRAP_ADOPT=5150" in again.stdout
    assert len((tmp_path / "sbatch.calls").read_text(
        encoding="utf-8").splitlines()) == 1


def test_bootstrap_status_refuses_without_a_job_to_report_on(tmp_path):
    bindir, _ = _detached_slurm(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    proc = _status(tmp_path, bindir, workspace)
    assert proc.returncode == 64
    assert "no job breadcrumb" in proc.stderr
    assert _verdict(_status(tmp_path, bindir, workspace, "--job-id", "77",
                            FAKE_STATE="PENDING")) == "pending"


def test_controller_template_refuses_without_token(tmp_path):
    env_file = tmp_path / "cluster.env"
    env_file.write_text(
        "export STEERLAB_SERVER_PROFILE=cluster\n"
        "export STEERLAB_EXECUTOR=slurm\n", encoding="utf-8")
    proc = subprocess.run(
        [bash, CONTROLLER], text=True, capture_output=True, check=False,
        env={**os.environ, "STEERLAB_ENV_FILE": str(env_file),
             "STEERLAB_AUTH_TOKEN": ""})
    assert proc.returncode == 64
    assert "refusing to bind 0.0.0.0 without STEERLAB_AUTH_TOKEN" in proc.stderr


def _controller_without_token(tmp_path, home, **extra):
    """Run the controller template with no token in its environment and
    `home` as the account's home."""
    env_file = tmp_path / "cluster.env"
    env_file.write_text(
        "export STEERLAB_SERVER_PROFILE=cluster\n"
        "export STEERLAB_EXECUTOR=slurm\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items()
           if k not in ("STEERLAB_AUTH_TOKEN", "STEERLAB_AUTH_TOKEN_FILE")}
    env.update({"STEERLAB_ENV_FILE": str(env_file), "HOME": str(home),
                "STEERLAB_AUTH_TOKEN": "", **extra})
    proc = subprocess.run(
        [bash, CONTROLLER], text=True, capture_output=True, check=False,
        env=env)
    return proc, env_file


def test_controller_template_never_tells_a_site_to_replace_its_token(tmp_path):
    """The refusal used to say `openssl rand -hex 32 > ~/.steerlab-token`,
    which replaces a token that exists, and the Mac holds a copy of that
    token. With a token file there, the cause is an environment file that
    does not export it: the message says so, tells the reader not to make a
    new one, and gives the line to add, and no command that writes the
    file."""
    home = tmp_path / "home"
    home.mkdir()
    token = home / ".steerlab-token"
    token.write_text("the-token-the-mac-holds\n", encoding="utf-8")
    proc, env_file = _controller_without_token(tmp_path, home)
    assert proc.returncode == 64
    assert "refusing to bind 0.0.0.0 without STEERLAB_AUTH_TOKEN" in proc.stderr
    assert f"A token file is there ({token})" in proc.stderr
    assert f"{env_file} does not export STEERLAB_AUTH_TOKEN from it" in proc.stderr
    assert "Do not make a new token" in proc.stderr
    assert f'export STEERLAB_AUTH_TOKEN="$(cat "{token}")"' in proc.stderr
    assert "openssl" not in proc.stderr
    assert "There is no token file" not in proc.stderr
    # Nothing was written, and the token did not reach the output.
    assert token.read_text(encoding="utf-8") == "the-token-the-mac-holds\n"
    assert "the-token-the-mac-holds" not in proc.stdout + proc.stderr
    # The line it gives does export the token when it is sourced.
    line = next(ln.strip() for ln in proc.stderr.splitlines()
                if ln.strip().startswith("export STEERLAB_AUTH_TOKEN="))
    sourced = subprocess.run(
        [bash, "-c", line + '; printf %s "$STEERLAB_AUTH_TOKEN"'],
        text=True, capture_output=True, check=False,
        env={"HOME": str(home), "PATH": os.environ.get("PATH", "")})
    assert sourced.stdout == "the-token-the-mac-holds"


@pytest.mark.parametrize("empty", [False, True])
def test_controller_template_gives_a_command_that_only_writes_a_missing_token(
        tmp_path, empty):
    """With no token file, or an empty one, the message says that, and the
    command it gives makes a token only where there is none: run a second
    time, or against a token that is there, it changes nothing."""
    home = tmp_path / "home"
    home.mkdir()
    token = home / ".steerlab-token"
    if empty:
        token.write_text("", encoding="utf-8")
    proc, env_file = _controller_without_token(tmp_path, home)
    assert proc.returncode == 64
    assert f"There is no token file at {token}, or it is empty." in proc.stderr
    assert "only where there is none" in proc.stderr
    assert f"export STEERLAB_AUTH_TOKEN from it in {env_file}" in proc.stderr
    assert "A token file is there" not in proc.stderr
    command = next(ln.strip() for ln in proc.stderr.splitlines()
                   if ln.strip().startswith("[ -s "))
    assert command == (
        f'[ -s "{token}" ] || (umask 077 && openssl rand -hex 32 > '
        f'"{token}" && chmod 600 "{token}")')
    # The old, replacing form is gone from the message and from the file.
    assert "> ~/.steerlab-token" not in proc.stderr
    assert "> ~/.steerlab-token" not in open(CONTROLLER, encoding="utf-8").read()

    # The command, run as printed, with a stand-in for openssl so that the
    # test needs none: it writes a token where there was none…
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake = bindir / "openssl"
    fake.write_text('#!/bin/sh\necho "made-$$"\n', encoding="utf-8")
    fake.chmod(0o755)
    run_env = {"HOME": str(home),
               "PATH": f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}"}
    first = subprocess.run([bash, "-c", command], env=run_env, check=False)
    assert first.returncode == 0
    made = token.read_text(encoding="utf-8")
    assert made.startswith("made-")
    assert stat.S_IMODE(token.stat().st_mode) == 0o600
    # …and leaves a token that is there exactly as it is.
    second = subprocess.run([bash, "-c", command], env=run_env, check=False)
    assert second.returncode == 0
    assert token.read_text(encoding="utf-8") == made


def test_controller_template_names_the_token_file_the_engine_reads(tmp_path):
    """Where `STEERLAB_AUTH_TOKEN_FILE` names the token file, that is the
    file the message is about, in both situations."""
    home = tmp_path / "home"
    home.mkdir()
    elsewhere = tmp_path / "secrets" / "site.token"
    proc, _ = _controller_without_token(
        tmp_path, home, STEERLAB_AUTH_TOKEN_FILE=str(elsewhere))
    assert f"There is no token file at {elsewhere}, or it is empty." in proc.stderr
    elsewhere.parent.mkdir()
    elsewhere.write_text("kept\n", encoding="utf-8")
    proc, _ = _controller_without_token(
        tmp_path, home, STEERLAB_AUTH_TOKEN_FILE=str(elsewhere))
    assert f"A token file is there ({elsewhere})" in proc.stderr
    assert elsewhere.read_text(encoding="utf-8") == "kept\n"
    assert "environment.tokenFilePath" in proc.stderr


def test_controller_template_refuses_non_cluster_profile(tmp_path):
    env_file = tmp_path / "cluster.env"
    env_file.write_text("export STEERLAB_SERVER_PROFILE=local\n",
                        encoding="utf-8")
    proc = subprocess.run(
        [bash, CONTROLLER], text=True, capture_output=True, check=False,
        env={**os.environ, "STEERLAB_ENV_FILE": str(env_file)})
    assert proc.returncode == 64
    assert "STEERLAB_SERVER_PROFILE" in proc.stderr


def test_controller_template_documents_the_contract():
    text = open(CONTROLLER, encoding="utf-8").read()
    # The bind decision is deliberate and must stay documented in-file.
    assert "THE BIND DECISION" in text
    assert "STEERLAB_BIND=0.0.0.0" in text
    assert "STEERLAB_AUTH_MODE=token" in text
    # Resubmit chain (rewritten 2026-08-18, open-issues §1): a pre-expiry USR1
    # trap that queues one successor, replacing the `--dependency=afterany`
    # toggle nothing ever set. The two anchors `_chain_library` slices on must
    # stay put, and the billed-allocation opt-out must stay documented.
    assert CHAIN_START in text
    assert f"\n{CHAIN_END}\n" in text
    assert "chain_successor()" in text
    assert "STEERLAB_CONTROLLER_RESUBMIT" in text
    assert "serverd.chain.json" in text
    assert "serverd.no-chain" in text
    # The node-discovery contract the app-side tunnel manager reads.
    assert "serverd.host" in text


def test_controller_template_app_render_composes_headers_and_leaves_no_placeholders(
        tmp_path):
    """Mirror the app-side render command (ClusterProvisioner
    .controllerRemoteCommand) as WP5 Step 9 rewrote it: resolve $WS from the
    bootstrap env file, mkdir the log dir, PRINT the composed #SBATCH block
    (from the shared header renderer — here the block that renderer produces
    for a site with a `batch` partition and a `lab1` account) under the
    shebang, append the workspace-side log directives, and pipe the template's
    BODY (`tail -n +2`, so the file gets exactly one shebang) through the two
    body placeholders that remain.

    The rendered file must carry no unresolved placeholder on any active line
    — the defect where @WORKSPACE@ survived to sbatch and Slurm silently
    dropped the logs — and every directive must precede the first executable
    line, or sbatch stops reading them."""
    ws = tmp_path / "ws"
    env_file = tmp_path / "cluster.env"
    env_file.write_text(f'export STEERLAB_ROOT="{ws}"\n', encoding="utf-8")
    rendered = tmp_path / "controller-job.sbatch"
    headers = " ".join(
        f"'{line}'" for line in (
            "#!/usr/bin/env bash",
            "#SBATCH --job-name=steerlab-serverd",
            "#SBATCH --partition=batch",
            "#SBATCH --account=lab1",
            "#SBATCH --time=24:00:00",
            "#SBATCH --ntasks=1",
            "#SBATCH --cpus-per-task=1",
            "#SBATCH --mem=16G",
        ))

    def render_command(envfile):
        return (
            f'WS="$( . {envfile} 2>/dev/null; printf \'%s\' "${{STEERLAB_ROOT:-}}" )" && '
            '[ -n "$WS" ] || { echo "controller-job: no workspace root" >&2; exit 64; }; '
            f'mkdir -p {tmp_path}/meta "$WS/runs" && '
            # Render provenance, computed in the REMOTE shell (open-issues §1
            # field report, 2026-08-20). Every substitution exits 0 even when
            # the fact is missing, or this `&&` chain would skip the render.
            f'STEERLAB_TPL_SHA="$( {{ sha256sum "{CONTROLLER}" 2>/dev/null '
            f'|| shasum -a 256 "{CONTROLLER}" 2>/dev/null '
            '|| echo unknown; } | awk \'{print $1}\' )" && '
            'STEERLAB_RENDERED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ || echo unknown)" && '
            'STEERLAB_SOURCE_REV="$( { cat /nonexistent/BUILD_COMMIT 2>/dev/null '
            '|| echo unknown; } | head -n 1 )" && '
            "{ printf '%s\\n' " + headers + " "
            '"#SBATCH --output=$WS/runs/steerlab-serverd.%j.out" '
            '"#SBATCH --error=$WS/runs/steerlab-serverd.%j.err"; '
            f'tail -n +2 "{CONTROLLER}" '
            "| sed -e 's|@PYTHON@|/home/me/envs/steerlab/bin/python|g' "
            "-e 's|@PORT@|8080|g'"
            ' -e "s|@TEMPLATE_SHA256@|$STEERLAB_TPL_SHA|g"'
            ' -e "s|@RENDERED_AT@|$STEERLAB_RENDERED_AT|g"'
            ' -e "s|@SOURCE_REVISION@|$STEERLAB_SOURCE_REV|g"; } '
            f'> "{rendered}" && cd "$WS" && pwd'
        )

    proc = subprocess.run([bash, "-c", render_command(env_file)], text=True,
                          capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert (ws / "runs").is_dir()   # created BEFORE sbatch, or Slurm drops logs
    # sbatch would run from $WS (scratch side), not the login shell's cwd.
    assert proc.stdout.strip() == os.path.realpath(ws)
    text = rendered.read_text(encoding="utf-8")
    lines = text.splitlines()
    active = [ln for ln in lines
              if ln.startswith("#SBATCH ") or not ln.lstrip().startswith("#")]
    leftovers = [ln for ln in active if re.search(r"@[A-Z0-9_]+@", ln)]
    assert not leftovers, leftovers
    # Exactly one shebang, and it leads.
    assert lines[0] == "#!/usr/bin/env bash"
    assert [ln for ln in lines if ln.startswith("#!")] == ["#!/usr/bin/env bash"]
    # Every directive is above the first line sbatch stops reading at.
    first_code = next(i for i, ln in enumerate(lines[1:], 1)
                      if ln.strip() and not ln.lstrip().startswith("#"))
    directives = [i for i, ln in enumerate(lines) if ln.startswith("#SBATCH ")]
    assert directives and max(directives) < first_code
    # The site's declared facts, composed — not constants living in the script.
    assert "#SBATCH --partition=batch" in text
    assert "#SBATCH --account=lab1" in text
    assert "#SBATCH --mem=16G" in text
    assert "#SBATCH --ntasks=1" in text
    assert f"#SBATCH --output={ws}/runs/steerlab-serverd.%j.out" in text
    assert f"#SBATCH --error={ws}/runs/steerlab-serverd.%j.err" in text
    # The render stamp names the TEMPLATE's own bytes, and the chain marker
    # the server reads at boot carries the same digest (§1 field report).
    template_sha = hashlib.sha256(open(CONTROLLER, "rb").read()).hexdigest()
    stamp = next(ln for ln in lines
                 if ln.startswith("# steerlab-render-stamp:"))
    assert f"sha256={template_sha}" in stamp
    assert "renderedAt=20" in stamp and "source=unknown" in stamp
    assert (f'export STEERLAB_CONTROLLER_CHAIN="template-{template_sha}"'
            in text)
    # The body still runs: the refusals survive rendering.
    assert "refusing to bind 0.0.0.0" in text
    # The server is a background child, not an `exec` — the walltime chain's
    # USR1 trap cannot fire in a shell that has replaced itself (§1).
    assert '"/home/me/envs/steerlab/bin/python" -m steerlab_server.cli serve' in text
    assert 'wait "$STEERLAB_SERVER_PID"' in text
    # FAIL CLOSED when neither the site profile nor the env file names a
    # workspace: never a quiet $HOME fallback (job logs must not land /home).
    proc = subprocess.run([bash, "-c", render_command(tmp_path / "missing.env")],
                          text=True, capture_output=True, check=False,
                          env={**os.environ, "STEERLAB_ROOT": ""})
    assert proc.returncode == 64
    assert "no workspace root" in proc.stderr


def test_bootstrap_hello_job_headers_and_workspace_paths(tmp_path):
    """The hello job obeys the required-header rule (--ntasks) and keeps its
    script, working dir, and logs workspace-side — never a relative --output
    that lands wherever bootstrap ran (usually /home)."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake_sbatch = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "fakebin", "sbatch")
    target = bindir / "sbatch"
    shutil.copy(fake_sbatch, target)
    target.chmod(target.stat().st_mode | stat.S_IXUSR)
    # A stub conda satisfies detection; the pre-created prefix python makes
    # envCreate take its idempotent "env exists — reusing" path, so neither
    # stub is ever really executed. The default --repo has no Server/ under
    # this HOME, so serverInstall fails LOUDLY but the run continues to the
    # hello step (only conda/envCreate failures abort).
    for stub in (bindir / "conda", tmp_path / "env" / "bin" / "python"):
        stub.parent.mkdir(parents=True, exist_ok=True)
        stub.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
        stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    ws = tmp_path / "ws"
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("STEERLAB_") and not k.startswith("FAKE_")}
    # Inside an allocation (guard passes); PATH = stubs + system tools. The
    # fake sbatch logs its cwd — the submit must happen FROM the workspace
    # (--chdir moves the job's working dir, not the submit command's).
    log_dir = tmp_path / "calls"
    log_dir.mkdir()
    env.update(PATH=f"{bindir}:/usr/bin:/bin", SLURM_JOB_ID="123456",
               HOME=str(tmp_path), FAKE_SLURM_LOG=str(log_dir))
    proc = subprocess.run(
        [bash, BOOTSTRAP, "--hello", "--no-torch",
         "--workspace", str(ws),
         "--env-file", str(tmp_path / "cluster.env"),
         "--prefix", str(tmp_path / "env")],
        text=True, capture_output=True, check=False, env=env)
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert report["steps"]["helloJob"] == "ok", (proc.stdout, proc.stderr)
    script = (ws / "steerlab-hello.sbatch").read_text(encoding="utf-8")
    assert "#SBATCH --ntasks=1" in script
    assert f"#SBATCH --chdir={ws}" in script
    assert f"#SBATCH --output={ws}/%x.%j.out" in script
    assert "#SBATCH --output=%x.%j.out" not in script
    cwds = (log_dir / "sbatch-cwd.calls").read_text(encoding="utf-8").splitlines()
    assert cwds == [os.path.realpath(ws)]


def test_controller_template_carries_no_site_headers_of_its_own():
    """WP5 Step 9 (audit G6): the template is the controller's shell BODY.

    Its `#SBATCH` block used to be a fixed set with four @PLACEHOLDER@s, which
    meant partition, walltime, cores, memory and the account were the SCRIPT's
    facts — a site could declare `scheduler.controllerJob` and be ignored, and
    the required-header guarantee this test used to assert here was a guarantee
    about a constant. The block is now composed from the profile by the shared
    header renderer at render time, so the guarantee lives on the RENDERED file
    (asserted above); what must hold HERE is that no second, stale copy of
    those directives survives in the template to contradict it."""
    text = open(CONTROLLER, encoding="utf-8").read()
    directives = [ln for ln in text.splitlines() if ln.startswith("#SBATCH ")]
    assert not directives, directives
    # Only the body's own placeholders remain; the site-fact ones are gone.
    assert set(re.findall(r"@([A-Z]+)@", text)) <= {"PYTHON", "PORT", "PLACEHOLDER"}
    # …and the file says where the block now comes from, so a hand-runner is
    # not left with a script Slurm will reject for want of a partition.
    assert "RENDERED, NOT AUTHORED" in text
    assert "cluster preview --site <id> --job-class controller" in text
    # Job logs still belong /scratch-side (the workspace runs/ dir), never the
    # submit-time cwd on /home (don't park job data in /home).
    assert "#SBATCH --output=steerlab-serverd.%j.out" not in text
    assert "job data never lands in /home" in text


# --- the login/submit-node guard (the built-in fallback rule) --------------------------------

def _guardable_env(**extra):
    """An env with no Slurm allocation and a minimal PATH (no conda/mamba),
    so the guard decision — not this machine's toolchain — drives the test."""
    env = {k: v for k, v in os.environ.items()
           if k not in {"SLURM_JOB_ID"} and not k.startswith("STEERLAB_")}
    env.update(extra)
    return env


def test_bootstrap_refuses_outside_a_slurm_allocation(tmp_path):
    proc = subprocess.run(
        [bash, BOOTSTRAP, "--env-file", str(tmp_path / "cluster.env"),
         "--prefix", str(tmp_path / "env")],
        text=True, capture_output=True, check=False, env=_guardable_env())
    assert proc.returncode == 64
    assert "refusing to run" in proc.stderr
    # The remedy is part of the contract. Since WP5 step 12 it is GENERIC —
    # the script names `salloc`/`srun --pty` and points at the site's own
    # published wrapper, instead of hardcoding one institution's verb (the
    # site-declared branch already prints
    # environment.interactiveAllocationCommand).
    assert "get an allocation with your site's command" in proc.stderr
    assert "salloc / srun --pty" in proc.stderr
    assert "--force-login" in proc.stderr
    assert not (tmp_path / "cluster.env").exists()


def test_bootstrap_force_login_skips_the_guard(tmp_path):
    # With --force-login (the xfer-node pip-rerun path) the guard is skipped;
    # with an empty PATH the run then fails at conda detection — proof it got
    # PAST the guard without touching this machine.
    proc = subprocess.run(
        [bash, BOOTSTRAP, "--force-login",
         "--env-file", str(tmp_path / "cluster.env"),
         "--prefix", str(tmp_path / "env")],
        text=True, capture_output=True, check=False,
        env=_guardable_env(PATH=str(tmp_path)))
    assert proc.returncode == 1
    assert "refusing to run" not in proc.stderr
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert report["steps"]["condaDetect"] == "failed"


def test_bootstrap_slurm_allocation_passes_the_guard(tmp_path):
    # Inside an allocation (SLURM_JOB_ID set, as interact/batch do) no flag is
    # needed; the empty PATH again stops the run at conda detection.
    proc = subprocess.run(
        [bash, BOOTSTRAP, "--env-file", str(tmp_path / "cluster.env"),
         "--prefix", str(tmp_path / "env")],
        text=True, capture_output=True, check=False,
        env=_guardable_env(PATH=str(tmp_path), SLURM_JOB_ID="123456"))
    assert proc.returncode == 1
    assert "refusing to run" not in proc.stderr
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert report["steps"]["condaDetect"] == "failed"


def _policy_guard_run(tmp_path, hostname, env_text=None, **extra_env):
    """Run bootstrap.sh with a FAKE `hostname`, so the guard's decision is about
    the declared policy and not about the machine the suite runs on.

    PATH holds only that fakebin plus the handful of coreutils the guard itself
    needs — no conda, so a run that gets PAST the guard stops at conda
    detection and never touches this machine."""
    bindir = tmp_path / "guardbin"
    _scriptbin(bindir, "hostname", f'printf "%s\\n" {hostname}\n')
    for tool in ("sed", "tail", "grep", "id"):
        found = shutil.which(tool)
        if found:
            (bindir / tool).symlink_to(found)
    flags = []
    if env_text is not None:
        source = tmp_path / "rendered.env"
        source.write_text(env_text, encoding="utf-8")
        flags = ["--env-file-from", str(source)]
    return subprocess.run(
        [bash, BOOTSTRAP, "--env-file", str(tmp_path / "cluster.env"),
         "--prefix", str(tmp_path / "env"), *flags],
        text=True, capture_output=True, check=False, timeout=60,
        env=_guardable_env(PATH=str(bindir), HOME=str(tmp_path), **extra_env))


def test_bootstrap_guard_honors_a_site_declared_hostname_pattern(tmp_path):
    """WP5 step 10 (audit c35/c36): the guard is the SITE's, not the script's. A site
    that calls its login nodes `login*` is honoured on a host whose name the script's
    `^ss-sub` would never match — and the refusal names policy.loginNodes rather
    than the script's built-in rule."""
    declared = ("export STEERLAB_LOGIN_NODE_PATTERNS='^login ^submit[0-9]+'\n"
                "export STEERLAB_LOGIN_NODE_ALLOW_COMPUTE=0\n"
                "export STEERLAB_LOGIN_NODE_REQUIRE_ALLOCATION=0\n")
    refused = _policy_guard_run(tmp_path / "a", "login3.example.edu", declared,
                                SLURM_JOB_ID="4242")
    assert refused.returncode == 64
    assert "refusing to run on 'login3.example.edu'" in refused.stderr
    assert "policy.loginNodes" in refused.stderr
    assert "BUILT-IN FALLBACK" not in refused.stderr
    assert not (tmp_path / "a" / "cluster.env").exists()

    # A compute host at the same site is not a login node, so it runs: past the
    # guard, and only conda detection stops it.
    allowed = _policy_guard_run(tmp_path / "b", "c4-13.example.edu", declared)
    assert allowed.returncode == 1
    assert "refusing to run" not in allowed.stderr
    assert _report(allowed)["steps"]["condaDetect"] == "failed"


def test_bootstrap_guard_never_refuses_when_the_site_declares_no_login_nodes(tmp_path):
    """The other half of the audit's step-10 gate: an EMPTY pattern list never
    refuses. The site says nothing is a login node and no allocation is needed,
    so the historical `^ss-sub` host — outside any allocation — runs. This is
    what makes the guard the site's to turn off, which is the whole of c35."""
    proc = _policy_guard_run(
        tmp_path, "ss-sub1.example.edu",
        "export STEERLAB_LOGIN_NODE_ALLOW_COMPUTE=1\n"
        "export STEERLAB_LOGIN_NODE_REQUIRE_ALLOCATION=0\n")
    assert proc.returncode == 1
    assert "refusing to run" not in proc.stderr
    assert "permitted by this site's" in proc.stdout
    assert _report(proc)["steps"]["condaDetect"] == "failed"


def test_bootstrap_guard_falls_back_to_its_built_in_rule_without_a_profile(tmp_path):
    """No rendered policy reached this run — a hand-run bootstrap.sh — so the
    script applies the rule it has always applied, and says so. Same shape as
    step 7's fallback heredoc: the constants were demoted to defaults, not
    deleted, and the message labels them as such."""
    proc = _policy_guard_run(tmp_path, "ss-sub2.example.edu", SLURM_JOB_ID="4242")
    assert proc.returncode == 64
    assert "refusing to run on 'ss-sub2.example.edu'" in proc.stderr
    assert "BUILT-IN FALLBACK" in proc.stderr
    # The historical RULE survives (`^ss-sub`, stated as the script's own);
    # the historical remedy is now generic (WP5 step 12), because a wrapper
    # verb is one institution's, and a site that has one declares it.
    assert "'^ss-sub'" in proc.stderr
    assert "get an allocation with your site's command" in proc.stderr


def test_the_built_in_guard_refusal_names_no_private_site(tmp_path):
    """The same hand-run refusal, read for one institution's names. They are
    private, so they come from the private-name list (outside the repository)
    rather than being written here; with no list this guard is skipped."""
    names = private_names()
    proc = _policy_guard_run(tmp_path, "ss-sub2.example.edu", SLURM_JOB_ID="4242")
    assert proc.returncode == 64
    assert_names_nothing_private(
        proc.stderr, names, "the built-in login-node refusal",
        ignoring=own_paths(tmp_path))


def test_the_committed_v1_render_reproduces_the_historical_guard(tmp_path):
    """End to end, across the artifacts: the env file the RENDERER produces for
    a v1 (pre-schema-2) site carries the same guard the script used to hardcode.
    Materializing an existing site must not disarm it — which is why the v1
    default set states `^ss-sub` rather than leaving it to the script."""
    golden = (pathlib.Path(__file__).resolve().parent.parent.parent
              / "prompts" / "fixtures" / "cluster-site-profile"
              / "v1-maximal.env.golden.txt").read_text(encoding="utf-8")
    assert "export STEERLAB_LOGIN_NODE_PATTERNS='^ss-sub'" in golden
    refused = _policy_guard_run(tmp_path / "a", "ss-sub1.site.example", golden,
                                SLURM_JOB_ID="4242")
    assert refused.returncode == 64
    assert "policy.loginNodes" in refused.stderr
    # …and, as before schema 2, being outside an allocation refuses too.
    outside = _policy_guard_run(tmp_path / "b", "c4-13.example", golden)
    assert outside.returncode == 64
    assert "outside a Slurm allocation" in outside.stderr


def test_bootstrap_dry_run_works_anywhere(tmp_path):
    # --dry-run never reaches the guard — it must work on a login node.
    proc = subprocess.run(
        [bash, BOOTSTRAP, "--dry-run",
         "--env-file", str(tmp_path / "cluster.env")],
        text=True, capture_output=True, check=False, env=_guardable_env())
    assert proc.returncode == 0
    assert "refusing to run" not in proc.stderr


# --- WP5 steps 6-7: materialization (--env-file-from) ----------------------
#
# Step 6 added the flag; step 7 made it the path the app and steerlab-cli take
# by default and demoted the script's own heredoc to the MANUAL, no-profile
# fallback. Every test above still runs the fallback unmodified, which is the
# no-regression proof: a hand-run bootstrap.sh converges exactly as it always
# did. What changed is that the profile-driven path no longer consults the
# heredoc's constants at all, so the site's declared facts (audit a1-a7) are
# what land.

#: A file shaped like `ClusterEnvironmentRenderer.renderEnvFile` output — the
#: comment header, `export` lines in all three quotings, and the token as a
#: `$(cat …)` PATH indirection rather than a value.
RENDERED_ENV = (
    "# SteerLab cluster environment — rendered from the site profile.\n"
    "# Site: Example Slurm (profile schema 2, neutral defaults)\n"
    "export STEERLAB_SERVER_PROFILE=cluster\n"
    'export STEERLAB_ROOT="$HOME/ws"\n'
    "export STEERLAB_NODE_STAGE_DIR='/lscratch/$SLURM_JOB_ID'\n"
    'export STEERLAB_AUTH_TOKEN="$(cat "$HOME/.steerlab-token")"\n'
)


def _materialized_run(tmp_path, *, source_text=RENDERED_ENV, write_source=True,
                      sha256=None, extra=(), pre_existing_env=None,
                      materialize=True, python_body="exit 0\n", fakebin=None):
    """Drive bootstrap.sh all the way to the env-file step with fake tooling.

    conda, the env prefix's python, and the repo are all stand-ins: the steps
    before the env file must merely SUCCEED, so that what the test observes is
    the env-file step and nothing else. ``fakebin`` adds stand-ins (name →
    shell body) ahead of the real tools on PATH.
    """
    argv, env, env_file, source = _materialized_command(
        tmp_path, source_text=source_text, write_source=write_source, sha256=sha256,
        extra=extra, pre_existing_env=pre_existing_env, materialize=materialize,
        python_body=python_body, fakebin=fakebin)
    proc = subprocess.run(
        argv, text=True, capture_output=True, check=False, env=env, timeout=60)
    return proc, env_file, source


def _materialized_command(tmp_path, *, source_text=RENDERED_ENV, write_source=True,
                          sha256=None, extra=(), pre_existing_env=None,
                          materialize=True, python_body="exit 0\n", fakebin=None):
    """The command, environment, and files ``_materialized_run`` runs."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    prefix = tmp_path / "envprefix"
    repo = tmp_path / "repo"
    (repo / "Server").mkdir(parents=True, exist_ok=True)
    _scriptbin(prefix / "bin", "python", python_body)
    bindir = tmp_path / "fakebin"
    _scriptbin(bindir, "conda", "exit 0\n")
    for name, body in (fakebin or {}).items():
        _scriptbin(bindir, name, body)

    source = tmp_path / "rendered.env"
    if write_source:
        source.write_text(source_text, encoding="utf-8")
    env_file = tmp_path / "cluster.env"
    if pre_existing_env is not None:
        env_file.write_text(pre_existing_env, encoding="utf-8")

    flags = ["--env-file-from", str(source)] if materialize else []
    if sha256 is not None:
        flags += ["--env-file-sha256", sha256]
    env = {k: v for k, v in os.environ.items() if not k.startswith("STEERLAB_")}
    env.update({"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(home),
                "USER": "tester", "SLURM_JOB_ID": "424242"})
    argv = [bash, BOOTSTRAP, "--no-torch",
            "--prefix", str(prefix), "--repo", str(repo),
            "--workspace", str(tmp_path / "ws"), "--hf-cache", str(tmp_path / "hf"),
            "--env-file", str(env_file), *flags, *extra]
    return argv, env, env_file, source


def _report(proc):
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_env_file_from_installs_the_rendered_file_verbatim(tmp_path):
    """The whole point of materialization: what the renderer produced is what
    the cluster sources, byte for byte. A script that 'mostly' reproduced it
    would put the two engines' environments quietly out of step."""
    digest = hashlib.sha256(RENDERED_ENV.encode("utf-8")).hexdigest()
    proc, env_file, _ = _materialized_run(tmp_path, sha256=digest)
    assert proc.returncode == 0, proc.stderr
    report = _report(proc)
    assert report["steps"]["envFile"] == "ok"
    assert env_file.read_text(encoding="utf-8") == RENDERED_ENV
    assert "installed" in proc.stdout
    # None of the heredoc's own constants leaked in alongside it.
    assert "STEERLAB_SLURM_MEMORY" not in env_file.read_text(encoding="utf-8")


def test_env_file_from_refuses_a_digest_that_does_not_match_the_reviewed_plan(
        tmp_path):
    """The integrity half of the review gate. The digest in --env-file-sha256
    is inside the bootstrap plan hash the human approved, so a file that hashes
    to anything else is by definition not what was approved."""
    proc, env_file, _ = _materialized_run(tmp_path, sha256="00" * 32)
    assert proc.returncode == 1
    assert _report(proc)["steps"]["envFile"] == "failed"
    assert "does not match the reviewed plan" in proc.stderr
    # Nothing was installed: a refused verification leaves the site untouched.
    assert not env_file.exists()


def test_env_file_from_refuses_a_malformed_file(tmp_path):
    """A rendered env file is comments, blanks, and `export KEY=…`. Anything
    else is not a render — a truncated push, an error page, or something that
    would EXECUTE when the file is sourced."""
    proc, env_file, _ = _materialized_run(
        tmp_path,
        source_text=RENDERED_ENV + "rm -rf \"$HOME\"\n")
    assert proc.returncode == 1
    assert _report(proc)["steps"]["envFile"] == "failed"
    assert "not a rendered env file" in proc.stderr
    assert not env_file.exists()


def test_env_file_from_refuses_an_empty_or_missing_source(tmp_path):
    missing, env_file, _ = _materialized_run(tmp_path, write_source=False)
    assert missing.returncode == 1
    assert "does not exist" in missing.stderr
    assert not env_file.exists()

    empty, env_file2, _ = _materialized_run(
        tmp_path / "b", source_text="")
    assert empty.returncode == 1
    assert "is empty" in empty.stderr
    assert not env_file2.exists()


def test_env_file_from_keeps_the_no_clobber_rule(tmp_path):
    """An existing env file is a local edit until a reviewed plan says
    otherwise: without --replace-env-file it is kept."""
    proc, env_file, _ = _materialized_run(
        tmp_path, pre_existing_env="export STEERLAB_HAND_EDITED=1\n")
    assert proc.returncode == 0, proc.stderr
    assert _report(proc)["steps"]["envFile"] == "skipped"
    assert env_file.read_text(encoding="utf-8") == "export STEERLAB_HAND_EDITED=1\n"


# --- public issue #18: an installed env file is kept, and the report says so --
#
# `cluster bootstrap apply` could not pass --force, so on a site that had been
# bootstrapped once the render never landed, while the plan printed "install …
# verbatim" and the report said "ok". The script now decides one of four
# outcomes the same way in the dry run and in the run, names it in the report,
# and replaces a differing file only against the digest a reviewed plan saw.

HAND_KEPT_ENV = (
    "# generated by bootstrap.sh, then edited by hand\n"
    'export STEERLAB_ROOT="/scratch/tester/ws"\n'
    "export STEERLAB_MAX_LOADED_MODELS=2\n"
)


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_a_kept_file_is_reported_as_kept_with_both_digests(tmp_path):
    """The defect itself: the installed file differs from the render and is
    kept. That is a legitimate outcome, but it is never again just "ok": the
    step is skipped, the outcome is `kept`, and both digests are in the report
    so a caller can tell that the profile's render did not reach the site."""
    proc, env_file, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV), pre_existing_env=HAND_KEPT_ENV)
    assert proc.returncode == 0, proc.stderr
    report = _report(proc)
    assert report["ok"] is True
    assert report["steps"]["envFile"] == "skipped"
    assert report["envFileOutcome"] == "kept"
    assert report["envFileInstalledSha256"] == _sha(HAND_KEPT_ENV)
    assert report["envFileRenderSha256"] == _sha(RENDERED_ENV)
    assert "envFilePrevious" not in report
    assert env_file.read_text(encoding="utf-8") == HAND_KEPT_ENV
    assert "DIFFERS from the render" in proc.stdout
    assert "did NOT reach this site" in proc.stdout
    assert "--replace-env-file" in proc.stdout
    assert f"installed {env_file}" not in proc.stdout


def test_an_identical_installed_file_is_reported_unchanged(tmp_path):
    """The other honest reading of "a file is already there": it IS the
    render. Distinct from `kept`, because nothing about the site is out of
    step, and distinct from `installed`, because nothing was written."""
    proc, env_file, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV), pre_existing_env=RENDERED_ENV)
    assert proc.returncode == 0, proc.stderr
    report = _report(proc)
    assert report["steps"]["envFile"] == "ok"
    assert report["envFileOutcome"] == "unchanged"
    assert report["envFileInstalledSha256"] == _sha(RENDERED_ENV)
    assert env_file.read_text(encoding="utf-8") == RENDERED_ENV
    assert "identical to the render" in proc.stdout
    assert list(tmp_path.glob("cluster.env.previous-*")) == []


def test_a_first_install_is_reported_as_installed(tmp_path):
    proc, env_file, _ = _materialized_run(tmp_path, sha256=_sha(RENDERED_ENV))
    assert proc.returncode == 0, proc.stderr
    report = _report(proc)
    assert report["steps"]["envFile"] == "ok"
    assert report["envFileOutcome"] == "installed"
    assert report["envFileInstalledSha256"] == "absent"
    assert env_file.read_text(encoding="utf-8") == RENDERED_ENV


def test_force_does_not_replace_a_file_on_the_rendered_path(tmp_path):
    """--force was the one way to overwrite an installed file with a render,
    and it overwrote it unseen. On the rendered path it is now a usage error
    that names the reviewed way, and the installed file is untouched. (On the
    manual, no-profile path it means what it always did; see below.)"""
    proc, env_file, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV), pre_existing_env=HAND_KEPT_ENV,
        extra=("--force",))
    assert proc.returncode == 64
    assert "--replace-env-file" in proc.stderr
    assert "--expect-installed-env-sha256" in proc.stderr
    assert env_file.read_text(encoding="utf-8") == HAND_KEPT_ENV


def test_replace_env_file_replaces_the_file_the_plan_saw_and_keeps_the_old_one(tmp_path):
    """The reviewed replacement. The installed file hashes to the digest the
    plan saw, so it is replaced with the render, and the old bytes are kept
    beside it under a name made from their own digest."""
    proc, env_file, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV), pre_existing_env=HAND_KEPT_ENV,
        extra=("--replace-env-file",
               "--expect-installed-env-sha256", _sha(HAND_KEPT_ENV)))
    assert proc.returncode == 0, proc.stderr
    report = _report(proc)
    assert report["steps"]["envFile"] == "ok"
    assert report["envFileOutcome"] == "replaced"
    assert report["envFileInstalledSha256"] == _sha(HAND_KEPT_ENV)
    assert report["envFileRenderSha256"] == _sha(RENDERED_ENV)
    previous = tmp_path / f"cluster.env.previous-{_sha(HAND_KEPT_ENV)[:8]}"
    assert report["envFilePrevious"] == str(previous)
    assert env_file.read_text(encoding="utf-8") == RENDERED_ENV
    assert previous.read_text(encoding="utf-8") == HAND_KEPT_ENV
    assert list(tmp_path.glob("cluster.env*.tmp.*")) == []
    assert f"the old file is kept as {previous}" in proc.stdout


def test_replace_env_file_refuses_a_file_the_plan_did_not_see(tmp_path):
    """The plan compared one file; another is installed now. The replacement
    is refused by name before ANYTHING runs — conda detection is still
    pending — so the site is exactly as it was, and no copy is left behind."""
    proc, env_file, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV), pre_existing_env=HAND_KEPT_ENV,
        extra=("--replace-env-file",
               "--expect-installed-env-sha256", _sha("export OTHER=1\n")))
    assert proc.returncode == 1
    report = _report(proc)
    assert report["ok"] is False
    assert report["steps"]["envFile"] == "failed"
    assert report["steps"]["condaDetect"] == "pending"
    assert report["steps"]["serverInstall"] == "pending"
    assert report["envFileOutcome"] == "changed"
    assert report["envFileInstalledSha256"] == _sha(HAND_KEPT_ENV)
    assert "environmentFileChanged" in proc.stderr
    assert "Plan again" in proc.stderr
    assert env_file.read_text(encoding="utf-8") == HAND_KEPT_ENV
    assert list(tmp_path.glob("cluster.env.previous-*")) == []


def test_replace_env_file_catches_an_edit_made_while_the_run_installed(tmp_path):
    """The second check. The file was the reviewed one when the run started and
    is edited while pip runs (the stand-in interpreter appends a line). The
    env-file step hashes it again, refuses, and the hand edit survives."""
    target = tmp_path / "cluster.env"
    edit = f'printf "export LATE_EDIT=1\\n" >> "{target}"\nexit 0\n'
    proc, env_file, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV), pre_existing_env=HAND_KEPT_ENV,
        extra=("--replace-env-file",
               "--expect-installed-env-sha256", _sha(HAND_KEPT_ENV)),
        python_body=edit)
    assert proc.returncode == 1
    report = _report(proc)
    assert report["steps"]["serverInstall"] == "ok"     # the run got that far
    assert report["steps"]["envFile"] == "failed"
    assert report["envFileOutcome"] == "changed"
    assert "environmentFileChanged" in proc.stderr
    assert env_file.read_text(encoding="utf-8").startswith(HAND_KEPT_ENV)
    assert "export LATE_EDIT=1" in env_file.read_text(encoding="utf-8")
    assert "STEERLAB_SERVER_PROFILE" not in env_file.read_text(encoding="utf-8")
    assert list(tmp_path.glob("cluster.env.previous-*")) == []


def test_replace_env_file_never_writes_over_a_different_kept_file(tmp_path):
    """The kept copy is created once. A file already under that name with
    other bytes is not this file's copy and is never written over: the
    replacement stops, and both files are as they were."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    previous = tmp_path / f"cluster.env.previous-{_sha(HAND_KEPT_ENV)[:8]}"
    previous.write_text("export SOMEONE_ELSES=1\n", encoding="utf-8")
    proc, env_file, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV), pre_existing_env=HAND_KEPT_ENV,
        extra=("--replace-env-file",
               "--expect-installed-env-sha256", _sha(HAND_KEPT_ENV)))
    assert proc.returncode == 1
    report = _report(proc)
    assert report["steps"]["envFile"] == "failed"
    assert report["envFileOutcome"] == "failed"
    assert "never" in proc.stderr and "written over" in proc.stderr
    assert env_file.read_text(encoding="utf-8") == HAND_KEPT_ENV
    assert previous.read_text(encoding="utf-8") == "export SOMEONE_ELSES=1\n"


def test_replace_env_file_accepts_a_kept_file_that_is_already_the_copy(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    previous = tmp_path / f"cluster.env.previous-{_sha(HAND_KEPT_ENV)[:8]}"
    previous.write_text(HAND_KEPT_ENV, encoding="utf-8")
    proc, env_file, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV), pre_existing_env=HAND_KEPT_ENV,
        extra=("--replace-env-file",
               "--expect-installed-env-sha256", _sha(HAND_KEPT_ENV)))
    assert proc.returncode == 0, proc.stderr
    assert _report(proc)["envFileOutcome"] == "replaced"
    assert env_file.read_text(encoding="utf-8") == RENDERED_ENV
    assert previous.read_text(encoding="utf-8") == HAND_KEPT_ENV


def test_replace_env_file_with_nothing_installed_installs(tmp_path):
    """A plan made when no file existed says `absent`. Nothing is there to
    replace, so the render is installed — the same thing the run does without
    the flag."""
    proc, env_file, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV),
        extra=("--replace-env-file", "--expect-installed-env-sha256", "absent"))
    assert proc.returncode == 0, proc.stderr
    assert _report(proc)["envFileOutcome"] == "installed"
    assert env_file.read_text(encoding="utf-8") == RENDERED_ENV


def test_replace_env_file_refuses_a_file_that_appeared_after_the_plan(tmp_path):
    """…and a plan that saw NO file does not license replacing one that turned
    up afterwards: nobody compared it."""
    proc, env_file, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV), pre_existing_env=HAND_KEPT_ENV,
        extra=("--replace-env-file", "--expect-installed-env-sha256", "absent"))
    assert proc.returncode == 1
    assert _report(proc)["envFileOutcome"] == "changed"
    assert "the plan saw no file there" in proc.stderr
    assert f"it is now sha256 {_sha(HAND_KEPT_ENV)}" in proc.stderr
    assert env_file.read_text(encoding="utf-8") == HAND_KEPT_ENV


# ---- the fix round: inside the replacement, and what it will not replace -----

def _replace_flags(installed=HAND_KEPT_ENV):
    return ("--replace-env-file", "--expect-installed-env-sha256", _sha(installed))


def _cp_that_edits(target, *, when, before):
    """A stand-in ``cp`` that appends a hand edit to ``target`` when it is
    asked to make the copy whose destination matches ``when`` — before or
    after the real copy — and is otherwise the real ``cp``."""
    edit = f'printf "export LATE_EDIT=1\\n" >> "{target}"'
    body = ('for last in "$@"; do :; done\n'
            f'case "$last" in {when}) hit=1 ;; *) hit=0 ;; esac\n')
    if before:
        body += f'[ "$hit" -eq 1 ] && {edit}\n/bin/cp "$@"\n'
    else:
        body += f'/bin/cp "$@"; status=$?\n[ "$hit" -eq 1 ] && {edit}\nexit $status\n'
    return {"cp": body}


def test_the_kept_copy_takes_its_name_only_if_it_is_the_reviewed_file(tmp_path):
    """The FIRST hash inside the replacement: the copy that will be kept is
    hashed before it takes the kept name. The file holds other bytes at the
    moment it is copied (an editor saving it) and the reviewed bytes again a
    moment later, so the step's own check before it and the last hash after it
    both see the reviewed file — and only this hash knows that the copy is
    NOT it. Without it, bytes nobody reviewed would be kept under the reviewed
    file's digest, and the file replaced. With it the run refuses, and no copy
    is left."""
    target = tmp_path / "cluster.env"
    original = tmp_path / "original.copy"
    tmp_path.mkdir(parents=True, exist_ok=True)
    original.write_text(HAND_KEPT_ENV, encoding="utf-8")
    cp = ('for last in "$@"; do :; done\n'
          'case "$last" in *.previous-*.tmp.*)\n'
          f'  printf "export MID_SAVE=1\\n" >> "{target}"\n'
          '  /bin/cp "$@"; status=$?\n'
          f'  /bin/cat "{original}" > "{target}"\n'
          '  exit $status ;;\n'
          'esac\n/bin/cp "$@"\n')
    proc, env_file, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV), pre_existing_env=HAND_KEPT_ENV,
        extra=_replace_flags(), fakebin={"cp": cp})
    assert proc.returncode == 1
    report = _report(proc)
    assert report["steps"]["serverInstall"] == "ok"
    assert report["envFileOutcome"] == "changed"
    assert report["envFileInstalledSha256"] == _sha(HAND_KEPT_ENV + "export MID_SAVE=1\n")
    assert env_file.read_text(encoding="utf-8") == HAND_KEPT_ENV
    assert sorted(p.name for p in tmp_path.glob("cluster.env*")) == ["cluster.env"]


def test_the_last_hash_catches_an_edit_made_after_the_copy_and_removes_the_copy(tmp_path):
    """The LAST hash inside the replacement. The kept copy is made and is the
    reviewed file; the file is then edited, before the rename. The last hash
    refuses, the edit survives, and the copy this run made is removed, so a
    refusal leaves the folder as it found it."""
    target = tmp_path / "cluster.env"
    proc, env_file, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV), pre_existing_env=HAND_KEPT_ENV,
        extra=_replace_flags(),
        fakebin=_cp_that_edits(target, when="*cluster.env.tmp.*", before=False))
    assert proc.returncode == 1
    report = _report(proc)
    assert report["envFileOutcome"] == "changed"
    assert "environmentFileChanged" in proc.stderr
    # At the step, conda and pip have run: what is true is that the FILE is as
    # it was, and that is what is said.
    assert "so it was not replaced and the file is as it was" in proc.stderr
    assert "nothing was changed" not in proc.stderr
    assert env_file.read_text(encoding="utf-8") == HAND_KEPT_ENV + "export LATE_EDIT=1\n"
    assert sorted(p.name for p in tmp_path.glob("cluster.env*")) == ["cluster.env"]


def test_a_refused_replacement_keeps_a_copy_it_did_not_make(tmp_path):
    """…and only that copy: one that was already there (and is the reviewed
    file) is not this run's to remove."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    previous = tmp_path / f"cluster.env.previous-{_sha(HAND_KEPT_ENV)[:8]}"
    previous.write_text(HAND_KEPT_ENV, encoding="utf-8")
    proc, env_file, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV), pre_existing_env=HAND_KEPT_ENV,
        extra=_replace_flags(),
        fakebin=_cp_that_edits(tmp_path / "cluster.env", when="*cluster.env.tmp.*",
                               before=False))
    assert proc.returncode == 1
    assert _report(proc)["envFileOutcome"] == "changed"
    assert previous.read_text(encoding="utf-8") == HAND_KEPT_ENV


def test_an_early_refusal_says_nothing_was_changed(tmp_path):
    """Before conda runs, nothing HAS been changed, and the refusal says so."""
    proc, _, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV), pre_existing_env=HAND_KEPT_ENV,
        extra=_replace_flags("export OTHER=1\n"))
    assert _report(proc)["steps"]["condaDetect"] == "pending"
    assert "so it was not replaced and nothing was changed" in proc.stderr


@pytest.mark.parametrize("replace", [True, False])
def test_a_render_that_did_not_arrive_whole_is_never_installed(tmp_path, replace):
    """A copy that returns 0 after a short write. The copy is hashed before it
    takes the env file's name, so it never does: the installed file is as it
    was, nothing is reported as installed or replaced, and no temporary file
    or kept copy is left."""
    short = ('for last in "$@"; do :; done\n'
             'case "$last" in *cluster.env.tmp.*) printf "export TRUNC" > "$last"; exit 0 ;; esac\n'
             '/bin/cp "$@"\n')
    cat = ('if [ "$#" -eq 1 ] && [ "${1##*/}" = "rendered.env" ]; then '
           'printf "export TRUNC"; exit 0; fi\n/bin/cat "$@"\n')
    proc, env_file, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV),
        pre_existing_env=HAND_KEPT_ENV if replace else None,
        extra=_replace_flags() if replace else (),
        fakebin={"cat": cat} if replace else {"cp": short})
    assert proc.returncode == 1
    report = _report(proc)
    assert report["ok"] is False
    assert report["steps"]["envFile"] == "failed"
    assert report["envFileOutcome"] == "failed"
    assert "did not arrive whole" in proc.stderr
    if replace:
        assert env_file.read_text(encoding="utf-8") == HAND_KEPT_ENV
    else:
        assert not env_file.exists()
    assert sorted(p.name for p in tmp_path.glob("cluster.env*")) == (
        ["cluster.env"] if replace else [])


@pytest.mark.parametrize("mode", [0o600, 0o640, 0o400])
def test_a_replacement_keeps_the_old_files_mode(tmp_path, mode):
    """The new file has the mode the old one had — a file kept private stays
    private — and so does the kept copy."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    env_file = tmp_path / "cluster.env"
    env_file.write_text(HAND_KEPT_ENV, encoding="utf-8")
    env_file.chmod(mode)
    proc, env_file, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV), extra=_replace_flags())
    assert proc.returncode == 0, proc.stderr
    assert _report(proc)["envFileOutcome"] == "replaced"
    assert env_file.read_text(encoding="utf-8") == RENDERED_ENV
    assert stat.S_IMODE(env_file.stat().st_mode) == mode
    previous = tmp_path / f"cluster.env.previous-{_sha(HAND_KEPT_ENV)[:8]}"
    assert stat.S_IMODE(previous.stat().st_mode) == mode
    assert previous.read_text(encoding="utf-8") == HAND_KEPT_ENV


def _linked_env_file(tmp_path, text=HAND_KEPT_ENV):
    """An env file that is a symbolic link to a file kept elsewhere."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    shared = tmp_path / "shared"
    shared.mkdir()
    target = shared / "lab.env"
    if text is not None:
        target.write_text(text, encoding="utf-8")
    (tmp_path / "cluster.env").symlink_to(target)
    return target


def test_a_symbolic_link_is_never_replaced(tmp_path):
    """The env file is a link to a file kept by something else (a shared
    folder, a dotfiles checkout). A replacement is refused BY NAME, before
    anything runs: the link is still a link, its target is untouched, and the
    report says where it points."""
    target = _linked_env_file(tmp_path)
    proc, env_file, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV), extra=_replace_flags())
    assert proc.returncode == 1
    report = _report(proc)
    assert report["ok"] is False
    assert report["steps"]["envFile"] == "failed"
    assert report["steps"]["condaDetect"] == "pending"
    assert report["envFileOutcome"] == "isLink"
    assert report["envFileLinkTarget"] == str(target)
    assert "environmentFileIsLink" in proc.stderr
    assert f"is a symbolic link to {target}" in proc.stderr
    assert "remove the link yourself" in proc.stderr
    assert env_file.is_symlink()
    assert target.read_text(encoding="utf-8") == HAND_KEPT_ENV
    assert sorted(p.name for p in tmp_path.glob("cluster.env*")) == ["cluster.env"]

    # The dry run refuses in the same words, with the same exit.
    plan, paragraph, _ = _env_file_plan(tmp_path, extra=_replace_flags())
    assert plan.returncode == 1
    assert "REFUSED: environmentFileIsLink" in paragraph
    assert _report(plan)["envFileOutcome"] == "isLink"
    assert _report(plan)["steps"]["envFile"] == "failed"


def test_a_plan_that_keeps_a_linked_file_says_it_is_a_link(tmp_path):
    """Kept, as any differing file is — and the plan and the run both say that
    it is a link and where it points, and do not offer a replacement."""
    target = _linked_env_file(tmp_path)
    plan, paragraph, _ = _env_file_plan(tmp_path)
    assert plan.returncode == 0
    assert f"is a symbolic link to {target}" in paragraph
    assert "KEEP" in paragraph
    assert "A symbolic link is never" in paragraph
    assert "--replace-env-file" not in paragraph
    assert _report(plan)["envFileOutcome"] == "kept"
    assert _report(plan)["envFileLinkTarget"] == str(target)

    proc, env_file, _ = _materialized_run(tmp_path, sha256=_sha(RENDERED_ENV))
    assert proc.returncode == 0, proc.stderr
    report = _report(proc)
    assert report["envFileOutcome"] == "kept"
    assert report["envFileLinkTarget"] == str(target)
    assert f"is a symbolic link to {target}" in proc.stdout
    assert env_file.is_symlink()
    assert target.read_text(encoding="utf-8") == HAND_KEPT_ENV


def test_a_link_whose_file_is_the_render_is_unchanged(tmp_path):
    target = _linked_env_file(tmp_path, RENDERED_ENV)
    proc, env_file, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV), extra=_replace_flags(RENDERED_ENV))
    assert proc.returncode == 0, proc.stderr
    assert _report(proc)["envFileOutcome"] == "unchanged"
    assert env_file.is_symlink()
    assert target.read_text(encoding="utf-8") == RENDERED_ENV


@pytest.mark.parametrize("materialize", [True, False])
def test_a_link_to_nothing_is_not_written_through_or_over(tmp_path, materialize):
    """A link whose target is gone. Installing would put a file of this run's
    in the link's place (or, on the manual path, write through it into
    somebody else's folder). Neither: the step is refused by name."""
    target = _linked_env_file(tmp_path, None)
    proc, env_file, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV) if materialize else None,
        materialize=materialize)
    assert proc.returncode == 1
    report = _report(proc)
    assert report["envFileOutcome"] == "isLink"
    assert report["steps"]["envFile"] == "failed"
    assert env_file.is_symlink()
    assert not target.exists()


@pytest.mark.parametrize("materialize", [True, False])
def test_a_directory_at_the_path_is_a_failure_never_installed(tmp_path, materialize):
    """A directory where the env file should be. The render used to be moved
    INTO it and the report said `installed`. It is a failure of the step, by
    name, and nothing is put in the directory."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "cluster.env").mkdir()
    proc, env_file, _ = _materialized_run(
        tmp_path, sha256=_sha(RENDERED_ENV) if materialize else None,
        materialize=materialize)
    assert proc.returncode == 1
    report = _report(proc)
    assert report["ok"] is False
    assert report["steps"]["envFile"] == "failed"
    assert report["envFileOutcome"] == "isDirectory"
    assert "environmentFileIsDirectory" in proc.stderr
    assert "is a directory, not a file" in proc.stderr
    assert env_file.is_dir()
    assert list(env_file.iterdir()) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every file")
def test_an_unreadable_file_is_said_to_be_unreadable(tmp_path):
    """A file this account cannot read is not "no sha256 tool". A replacement
    of it is refused by name; a plan that keeps it says why it was not
    compared."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    env_file = tmp_path / "cluster.env"
    env_file.write_text(HAND_KEPT_ENV, encoding="utf-8")
    env_file.chmod(0o000)
    try:
        proc, _, _ = _materialized_run(
            tmp_path, sha256=_sha(RENDERED_ENV), extra=_replace_flags())
        assert proc.returncode == 1
        report = _report(proc)
        assert report["envFileOutcome"] == "unreadable"
        assert report["envFileInstalledSha256"] == "unreadable"
        assert "environmentFileUnreadable" in proc.stderr
        assert "this account cannot read" in proc.stderr
        assert "no sha256 tool" not in proc.stderr

        plan, paragraph, _ = _env_file_plan(tmp_path)
        assert plan.returncode == 0
        assert "this account cannot read it" in paragraph
        assert "no sha256 tool" not in paragraph
        assert _report(plan)["envFileOutcome"] == "kept"
    finally:
        env_file.chmod(0o600)
    assert env_file.read_text(encoding="utf-8") == HAND_KEPT_ENV


def test_no_sha256_tool_is_still_said_to_be_that(tmp_path):
    """…and a readable file with no tool to hash it is still `unverifiable`,
    in its own words."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    env_file = tmp_path / "cluster.env"
    env_file.write_text(HAND_KEPT_ENV, encoding="utf-8")
    emptybin = tmp_path / "emptybin"
    emptybin.mkdir()
    for tool in ("tr", "cut", "grep", "awk", "printf", "cat", "readlink", "uname", "date",
                 "head", "sed", "dirname", "basename", "rm", "cp", "mv", "ln", "cmp",
                 "id", "hostname", "sort", "wc", "mkdir", "chmod"):
        for folder in ("/usr/bin", "/bin"):
            real = pathlib.Path(folder) / tool
            if real.exists():
                (emptybin / tool).symlink_to(real)
                break
    env = {k: v for k, v in os.environ.items() if not k.startswith("STEERLAB_")}
    env.update({"PATH": str(emptybin), "HOME": str(tmp_path)})
    proc = subprocess.run(
        [bash, BOOTSTRAP, "--dry-run", "--env-file", str(env_file),
         "--env-file-from", str(tmp_path / "rendered.env"),
         "--env-file-sha256", _sha(RENDERED_ENV), *_replace_flags()],
        text=True, capture_output=True, check=False, env=env)
    assert proc.returncode == 1
    assert _report(proc)["envFileOutcome"] == "unverifiable"
    assert "environmentFileUnverifiable" in proc.stdout
    assert "no sha256 tool" in proc.stdout


def test_temporary_files_are_removed_when_the_run_is_interrupted(tmp_path):
    """The script removes its own temporary files on the signals a shell can
    catch. The run is stopped (SIGTERM, as a scheduler or a closed session
    sends it) while the render sits under its temporary name: afterwards no
    temporary file is left, the copy this run made is… still there (the run
    did not REFUSE; it was stopped), and the installed file is as it was."""
    marker = tmp_path / "reached"
    cat = ('if [ "$#" -eq 1 ] && [ "${1##*/}" = "rendered.env" ]; then '
           f'/bin/cat "$1"; : > "{marker}"; sleep 30; exit 0; fi\n/bin/cat "$@"\n')
    argv, env, env_file, _ = _materialized_command(
        tmp_path, sha256=_sha(RENDERED_ENV), pre_existing_env=HAND_KEPT_ENV,
        extra=_replace_flags(), fakebin={"cat": cat})
    proc = subprocess.Popen(
        argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True)
    try:
        deadline = time.time() + 30
        while not marker.exists() and time.time() < deadline:
            time.sleep(0.05)
        assert marker.exists(), "the run never reached the copy of the render"
        assert list(tmp_path.glob("cluster.env.tmp.*")), "the temporary file was not there"
        os.killpg(proc.pid, signal.SIGTERM)
        proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
    assert proc.returncode == 143
    assert list(tmp_path.glob("cluster.env*.tmp.*")) == []
    assert env_file.read_text(encoding="utf-8") == HAND_KEPT_ENV


def test_a_signal_outside_the_env_file_step_ends_the_run_as_it_always_did(tmp_path):
    """The traps that remove the step's temporary files are set for the
    env-file step alone. A trapped signal is acted on only when the command
    the shell is waiting for returns, so a trap held for the whole run would
    change what a cancelled job does during a conda solve or a pip install.
    Stopped while pip runs, the script dies of the signal itself, as it did
    before the traps existed: it does not go on to run a handler and exit
    with a status of its own."""
    marker = tmp_path / "reached"
    argv, env, env_file, _ = _materialized_command(
        tmp_path, sha256=_sha(RENDERED_ENV), pre_existing_env=HAND_KEPT_ENV,
        extra=_replace_flags(), python_body=f': > "{marker}"; sleep 30\n')
    proc = subprocess.Popen(
        argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True)
    try:
        deadline = time.time() + 30
        while not marker.exists() and time.time() < deadline:
            time.sleep(0.05)
        assert marker.exists(), "the run never reached the install step"
        os.kill(proc.pid, signal.SIGTERM)      # the script alone, not its child
        # The script, not its output: the stand-in for pip is still asleep and
        # still holds the pipes.
        returncode = proc.wait(timeout=10)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)   # the stand-in, and the script if it is there
        except ProcessLookupError:
            pass
        proc.communicate()
    assert returncode == -signal.SIGTERM
    assert list(tmp_path.glob("cluster.env*.tmp.*")) == []
    assert env_file.read_text(encoding="utf-8") == HAND_KEPT_ENV


@pytest.mark.parametrize("flags, needle", [
    (("--replace-env-file",), "requires --env-file-from"),
    (("--env-file-from", "x.env", "--replace-env-file"),
     "requires --expect-installed-env-sha256"),
    (("--env-file-from", "x.env", "--replace-env-file",
      "--expect-installed-env-sha256", "00" * 32), "requires --env-file-sha256"),
    (("--env-file-from", "x.env", "--expect-installed-env-sha256", "00" * 32),
     "requires --replace-env-file"),
    (("--env-file-from", "x.env", "--env-file-sha256", "00" * 32, "--replace-env-file",
      "--expect-installed-env-sha256", "not-a-digest"), "64-character sha256"),
    (("--env-file-from", "x.env", "--force"), "--replace-env-file"),
])
def test_there_is_no_way_to_replace_without_the_reviewed_digest(flags, needle):
    """Every combination that would replace a file nobody compared — or that
    looks like a replacement and would quietly keep the old file — is a usage
    error, in the dry run too."""
    proc = subprocess.run([bash, BOOTSTRAP, "--dry-run", *flags],
                          text=True, capture_output=True, check=False)
    assert proc.returncode == 64
    assert needle in proc.stderr


def _env_file_plan(tmp_path, *, installed=None, extra=()):
    """The dry run's env-file paragraph and report, for an installed file."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    env_file = tmp_path / "cluster.env"
    if installed is not None:
        env_file.write_text(installed, encoding="utf-8")
    proc = subprocess.run(
        [bash, BOOTSTRAP, "--dry-run", "--env-file", str(env_file),
         "--env-file-from", str(tmp_path / "rendered.env"),
         "--env-file-sha256", _sha(RENDERED_ENV), *extra],
        text=True, capture_output=True, check=False)
    lines = proc.stdout.splitlines()
    start = next(i for i, line in enumerate(lines) if "[envFile]" in line)
    end = next(i for i, line in enumerate(lines) if "[profileValidate]" in line)
    return proc, "\n".join(lines[start:end]), env_file


def test_the_dry_run_says_which_of_the_three_holds_for_an_installed_file(tmp_path):
    """A plan that tells the truth. The render is not pushed until apply, so
    the dry run compares the installed file with the digest the plan carries —
    and it never says `install` for a file it will keep."""
    identical, text, _ = _env_file_plan(tmp_path / "a", installed=RENDERED_ENV)
    assert identical.returncode == 0, identical.stderr
    assert "unchanged" in text and "identical to the render" in text
    assert "] install " not in text and "verbatim" not in text
    assert _report(identical)["envFileOutcome"] == "unchanged"
    assert _report(identical)["steps"]["envFile"] == "planned"

    kept, text, env_file = _env_file_plan(tmp_path / "b", installed=HAND_KEPT_ENV)
    assert kept.returncode == 0, kept.stderr
    assert f"KEEP {env_file}" in text and "DIFFERS from the render" in text
    assert f"installed sha256 {_sha(HAND_KEPT_ENV)}" in text
    assert f"render    sha256 {_sha(RENDERED_ENV)}" in text
    assert "] install " not in text and "verbatim" not in text
    assert _report(kept)["envFileOutcome"] == "kept"
    assert _report(kept)["steps"]["envFile"] == "skipped"
    assert _report(kept)["envFileInstalledSha256"] == _sha(HAND_KEPT_ENV)

    replaced, text, env_file = _env_file_plan(
        tmp_path / "c", installed=HAND_KEPT_ENV,
        extra=("--replace-env-file",
               "--expect-installed-env-sha256", _sha(HAND_KEPT_ENV)))
    assert replaced.returncode == 0, replaced.stderr
    assert f"REPLACE {env_file}" in text
    previous = f"{env_file}.previous-{_sha(HAND_KEPT_ENV)[:8]}"
    assert f"the old file is kept as {previous}" in text
    report = _report(replaced)
    assert report["envFileOutcome"] == "replaced"
    assert report["envFilePrevious"] == previous
    assert report["steps"]["envFile"] == "planned"
    # A dry run changes nothing, in any of the three cases.
    assert env_file.read_text(encoding="utf-8") == HAND_KEPT_ENV
    assert list((tmp_path / "c").glob("cluster.env.previous-*")) == []

    absent, text, env_file = _env_file_plan(tmp_path / "d")
    assert absent.returncode == 0, absent.stderr
    assert f"install {env_file} from" in text
    assert _report(absent)["envFileOutcome"] == "installed"
    assert _report(absent)["envFileInstalledSha256"] == "absent"


def test_the_dry_run_refuses_a_replacement_it_could_not_carry_out(tmp_path):
    """Asked to plan a replacement of a file that is not the one named, the
    dry run fails rather than printing a plan the run would refuse."""
    proc, text, env_file = _env_file_plan(
        tmp_path, installed=HAND_KEPT_ENV,
        extra=("--replace-env-file",
               "--expect-installed-env-sha256", _sha("export OTHER=1\n")))
    assert proc.returncode == 1
    assert "REFUSED" in text and "environmentFileChanged" in text
    report = _report(proc)
    assert report["ok"] is False
    assert report["steps"]["envFile"] == "failed"
    assert report["envFileOutcome"] == "changed"
    assert env_file.read_text(encoding="utf-8") == HAND_KEPT_ENV


def test_the_manual_path_keeps_force_and_its_dry_run_is_true_too(tmp_path):
    """--force keeps its meaning where there is no profile: the script's own
    fallback file is regenerated over an existing one. And the manual dry run
    no longer says `write` for a file it will keep."""
    env_file = tmp_path / "cluster.env"
    env_file.write_text(HAND_KEPT_ENV, encoding="utf-8")
    kept = subprocess.run(
        [bash, BOOTSTRAP, "--dry-run", "--env-file", str(env_file)],
        text=True, capture_output=True, check=False)
    assert kept.returncode == 0, kept.stderr
    assert f"KEEP {env_file}" in kept.stdout
    assert f"write {env_file}" not in kept.stdout
    assert _report(kept)["envFileOutcome"] == "kept"
    assert _report(kept)["steps"]["envFile"] == "skipped"

    forced = subprocess.run(
        [bash, BOOTSTRAP, "--dry-run", "--env-file", str(env_file), "--force"],
        text=True, capture_output=True, check=False)
    assert forced.returncode == 0, forced.stderr
    assert f"OVERWRITE (--force) {env_file}" in forced.stdout
    assert "BUILT-IN FALLBACK values" in forced.stdout
    assert _report(forced)["envFileOutcome"] == "replaced"

    run, run_file, _ = _materialized_run(
        tmp_path / "run", materialize=False, pre_existing_env=HAND_KEPT_ENV)
    assert run.returncode == 0, run.stderr
    assert _report(run)["envFileOutcome"] == "kept"
    assert run_file.read_text(encoding="utf-8") == HAND_KEPT_ENV
    assert "pass --force to regenerate" in run.stdout

    overwritten, over_file, _ = _materialized_run(
        tmp_path / "over", materialize=False, pre_existing_env=HAND_KEPT_ENV,
        extra=("--force",))
    assert overwritten.returncode == 0, overwritten.stderr
    assert _report(overwritten)["envFileOutcome"] == "replaced"
    assert "STEERLAB_MAX_LOADED_MODELS" not in over_file.read_text(encoding="utf-8")
    assert "FALLBACK" in over_file.read_text(encoding="utf-8")


def test_a_render_with_extra_exports_installs_and_sources_as_written(tmp_path):
    """environment.extraExports end to end (public issue #18): the committed
    render that carries a site's own variables passes the script's shape
    check, installs verbatim, and means what the profile says when sourced —
    the double-quoted value expands `$HOME`, the literal one keeps its `$`."""
    golden = (pathlib.Path(__file__).resolve().parent.parent.parent
              / "prompts" / "fixtures" / "cluster-site-profile"
              / "v2-extra-exports.env.golden.txt").read_text(encoding="utf-8")
    proc, env_file, _ = _materialized_run(
        tmp_path, source_text=golden, sha256=_sha(golden))
    assert proc.returncode == 0, proc.stderr
    assert _report(proc)["envFileOutcome"] == "installed"
    assert env_file.read_text(encoding="utf-8") == golden

    home = tmp_path / "home"
    (home / ".steerlab-token").write_text("not-a-real-token\n", encoding="utf-8")
    sourced = subprocess.run(
        [bash, "-c",
         f'. "{env_file}" && printf "%s\\n" "$STEERLAB_MAX_LOADED_MODELS" '
         '"$EXAMPLE_LAB_SCRATCH" "$EXAMPLE_LAB_JOB_TAG" "$EXAMPLE_LAB_NOTE"'],
        text=True, capture_output=True, check=False,
        env={"PATH": "/usr/bin:/bin", "HOME": str(home), "SLURM_JOB_ID": "77"})
    assert sourced.returncode == 0, sourced.stderr
    assert sourced.stdout.splitlines() == [
        "2",
        f"{home}/scratch/example-lab",
        "lab's-$SLURM_JOB_ID",
        'the lab\'s "shared" queue, not anyone\'s own',
    ]


def test_env_file_sha256_without_a_source_is_a_usage_error():
    """A digest with nothing to hash would silently disable the integrity
    check, so it refuses instead of being ignored."""
    proc = subprocess.run(
        [bash, BOOTSTRAP, "--dry-run", "--env-file-sha256", "00" * 32],
        text=True, capture_output=True, check=False)
    assert proc.returncode == 64
    assert "requires --env-file-from" in proc.stderr


def test_dry_run_plans_the_install_and_keeps_the_report_contract(tmp_path):
    """The reviewable half: the plan says which file will be installed and
    which digest it must hash to — and the machine-readable report keeps
    exactly the shape every existing caller parses."""
    source = tmp_path / "rendered.env"
    source.write_text(RENDERED_ENV, encoding="utf-8")
    digest = hashlib.sha256(RENDERED_ENV.encode("utf-8")).hexdigest()
    proc = subprocess.run(
        [bash, BOOTSTRAP, "--dry-run",
         "--env-file", str(tmp_path / "cluster.env"),
         "--env-file-from", str(source), "--env-file-sha256", digest],
        text=True, capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert f"install {tmp_path / 'cluster.env'} from {source}" in proc.stdout
    assert f"sha256 must equal {digest}" in proc.stdout
    # The plan must NOT advertise the heredoc's inputs — they are not consulted.
    assert "partition=gpu_p gres=" not in proc.stdout

    report = _report(proc)
    assert report["ok"] is True
    assert set(report["steps"]) == {"condaDetect", "envCreate", "manifestCheck",
                                    "torchInstall", "serverInstall", "jlensStage",
                                    "envFile", "profileValidate", "helloJob"}
    assert report["steps"]["envFile"] == "planned"
    assert report["envFile"] == str(tmp_path / "cluster.env")
    assert not (tmp_path / "cluster.env").exists()


# --- WP5 step 7: the constants are the FALLBACK, not the site's facts ------

#: Every value `bootstrap.sh`'s heredoc hardcodes that describes ONE site
#: rather than the product (audit a1-a7, c9, c13, c39, c44). A rendered
#: environment for some other site must contain none of them.
SCRIPT_FALLBACK_VALUES = (
    'export STEERLAB_SLURM_MEMORY="80G"',
    'export STEERLAB_SLURM_GPU_TYPES="L4,A100,H100"',
    'export STEERLAB_SLURM_GPU_VRAM="L4:24,A100:80,H100:80"',
    "export STEERLAB_SLURM_REQUEUE=1",
    "export STEERLAB_PURGE_DAYS=30",
    "export STEERLAB_PURGE_WARN_DAYS=20",
    "export STEERLAB_NODE_STAGE_DIR='/lscratch/$SLURM_JOB_ID'",
    'export STEERLAB_SLURM_PARTITION="gpu_p"',
    'export STEERLAB_SLURM_GRES="gpu:A100:1"',
)


def test_a_rendered_generic_site_installs_with_no_fallback_constant(tmp_path):
    """**The step-7 gate.** Render the committed generic (v2-neutral) profile
    with this engine's renderer, hand it to bootstrap.sh, and the file the
    cluster will source contains not one of the script's own site constants —
    the GPU vocabulary, the 80G job memory, the 30/20-day purge window, the
    node-staging template, the gpu_p partition. A generic site that declares
    none of them gets none of them, instead of silently inheriting one
    institution's shape through the heredoc."""
    from steerlab_server.api import site_environment
    from steerlab_server.api.site_profile import ClusterSiteProfile

    fixture = (pathlib.Path(__file__).resolve().parent.parent.parent
               / "prompts" / "fixtures" / "cluster-site-profile" / "v2-neutral.json")
    profile = ClusterSiteProfile.decode_json(fixture.read_text(encoding="utf-8"))
    rendered = site_environment.render_env_file(profile)
    digest = hashlib.sha256(rendered.encode("utf-8")).hexdigest()

    proc, env_file, _ = _materialized_run(
        tmp_path, source_text=rendered, sha256=digest)
    assert proc.returncode == 0, proc.stderr
    assert _report(proc)["steps"]["envFile"] == "ok"
    installed = env_file.read_text(encoding="utf-8")
    assert installed == rendered
    for constant in SCRIPT_FALLBACK_VALUES:
        assert constant not in installed, constant
    # …and the file still says what a cluster env file must say.
    assert "export STEERLAB_SERVER_PROFILE=cluster" in installed
    assert 'export STEERLAB_AUTH_TOKEN="$(cat "$HOME/.steerlab-token")"' in installed


def test_the_fallback_heredoc_keeps_its_values_but_says_they_are_fallbacks(tmp_path):
    """The other half of step 7: the constants were demoted, not deleted. A
    hand-run bootstrap.sh — no profile, no rendered file — still converges to
    exactly the environment it always wrote, so the manual path is unbroken.
    What changed is that the file, the console, and the plan all now say those
    values are this script's defaults rather than the site's declared facts, so
    nobody reads a fallback as a statement about the cluster."""
    proc, env_file, _ = _materialized_run(tmp_path, materialize=False)
    assert proc.returncode == 0, proc.stderr
    assert _report(proc)["steps"]["envFile"] == "ok"
    written = env_file.read_text(encoding="utf-8")
    for constant in SCRIPT_FALLBACK_VALUES:
        if "PARTITION" in constant or "GRES" in constant:
            continue  # supplied by flags in this run, not by the heredoc
        assert constant in written, constant
    assert 'export HF_HUB_OFFLINE=1' in written
    assert 'export STEERLAB_METADATA_ROOT="$HOME/.steerlab"' in written

    assert "FALLBACK" in written
    assert "--env-file-from" in written
    assert "BUILT-IN FALLBACK values" in proc.stdout

    plan = subprocess.run(
        [bash, BOOTSTRAP, "--dry-run", "--env-file", str(tmp_path / "planned.env")],
        text=True, capture_output=True, check=False)
    assert plan.returncode == 0, plan.stderr
    assert "BUILT-IN FALLBACK values" in plan.stdout
    # The plan-transcript contract the Swift consumers parse is untouched.
    assert _report(plan)["steps"]["envFile"] == "planned"


# --- WP5 step 11: the pre-stage free-space floor (audit c47) ------------------


def _stage_jlens_source() -> str:
    """The REAL `stage_jlens` body, lifted from the script by its own function
    header. The step is unreachable end-to-end without a conda install, so the
    function is exercised directly rather than re-implemented here — an
    anchored extraction fails loudly if the function is renamed, where a grep
    would quietly keep passing."""
    text = pathlib.Path(BOOTSTRAP).read_text(encoding="utf-8")
    start = text.index("stage_jlens() {")
    end = text.index("\n}\n", start) + len("\n}\n")
    return text[start:end]


def _run_stage_jlens(tmp_path, *, declared_gb=None, rendered=True,
                     free_floor_gb=None):
    """Drive `stage_jlens` with the surrounding script stubbed to the state it
    would be in at step 4b: a successful server install, a python that is a
    no-op, and either a pushed render or nothing at all."""
    cache = tmp_path / "hf"
    cache.mkdir(parents=True, exist_ok=True)
    rendered_line = ""
    ambient = ""
    if declared_gb is not None and rendered:
        rendered_line = (f'  [ "$1" = STEERLAB_PRESTAGE_MIN_FREE_GB ] '
                         f'&& printf "%s" {declared_gb}\n')
    elif declared_gb is not None:
        ambient = f"export STEERLAB_PRESTAGE_MIN_FREE_GB={declared_gb}\n"
    harness = tmp_path / "harness.sh"
    harness.write_text(
        "#!/usr/bin/env bash\n"
        f"{ambient}"
        f'HF_CACHE="{cache}"\n'
        'PYBIN=true\nREPO=/nowhere\n'
        'JLENS_MODELS="acme/one"\n'
        f'JLENS_MIN_FREE_KB={int((free_floor_gb or 8) * 1048576)}\n'
        'get_step() { printf ok; }\n'
        'set_step() { printf "SET %s %s\\n" "$1" "$2"; }\n'
        'fail_step() { printf "FAIL %s %s\\n" "$1" "$2"; }\n'
        'env_file_export_value() {\n'
        f"{rendered_line}"
        '  return 0\n'
        '}\n'
        + _stage_jlens_source()
        + "\nstage_jlens\n",
        encoding="utf-8")
    return subprocess.run([bash, str(harness)], text=True, capture_output=True,
                          check=False, timeout=60)


def test_prestage_floor_comes_from_the_render_when_the_site_declares_one(tmp_path):
    """Audit c47. The ~8 GiB floor is sized from SteerLab's own lens bytes, so
    it stays the script's fallback; what a site knows that the script cannot —
    a shared group quota, a thin node-local cache — arrives as
    STEERLAB_PRESTAGE_MIN_FREE_GB and wins. An absurd declared floor must
    refuse on a filesystem the built-in floor would have waved through."""
    proc = _run_stage_jlens(tmp_path / "a", declared_gb=10_000_000)
    assert "FAIL jlensStage" in proc.stdout
    assert "constraints.storage.prestageMinFreeGB" in proc.stdout
    assert "from the pushed render" in proc.stdout
    # A declared refusal speaks generically — it names the SITE's key, never
    # some other institution's filesystem (checked by name in
    # test_prestage_refusals_name_no_private_site below).

    # A floor the filesystem clears lets the step proceed to acquisition.
    ok = _run_stage_jlens(tmp_path / "b", declared_gb=1)
    assert "SET jlensStage ok" in ok.stdout


def test_prestage_floor_falls_back_to_the_scripts_own_and_says_so(tmp_path):
    """No render, no sourced site env — a hand run. The script applies the rule
    it has always applied, with the message it has always used — generic
    wording since WP5 step 12, which took the institutional names out of the
    shipped script while leaving the fallback rule itself untouched."""
    proc = _run_stage_jlens(tmp_path, free_floor_gb=10_000_000)
    assert "FAIL jlensStage" in proc.stdout
    assert "GROUP quota" in proc.stdout
    assert "constraints.storage.prestageMinFreeGB" not in proc.stdout


def test_prestage_refusals_name_no_private_site(tmp_path):
    """Both refusals above — the site-declared floor and the script's own
    fallback — read for one institution's names. The names are private, so
    they come from the private-name list (outside the repository); with no
    list this guard is skipped."""
    names = private_names()
    declared = _run_stage_jlens(tmp_path / "declared", declared_gb=10_000_000)
    assert "FAIL jlensStage" in declared.stdout
    assert_names_nothing_private(
        declared.stdout, names, "the site-declared pre-stage refusal",
        ignoring=own_paths(tmp_path))
    fallback = _run_stage_jlens(tmp_path / "fallback", free_floor_gb=10_000_000)
    assert "FAIL jlensStage" in fallback.stdout
    assert_names_nothing_private(
        fallback.stdout, names, "the built-in pre-stage refusal",
        ignoring=own_paths(tmp_path))


def test_prestage_floor_reads_a_sourced_site_environment_too(tmp_path):
    """The second link of the same chain the login-node guard uses: a hand run
    with the installed site env already sourced still gets the site's floor."""
    proc = _run_stage_jlens(tmp_path, declared_gb=10_000_000, rendered=False)
    assert "FAIL jlensStage" in proc.stdout
    assert "from the sourced site environment" in proc.stdout


# --- WP5 step 12: the module list is site data (audit c26) ---------------------


def _module_plan(tmp_path, *, rendered=None, sourced=None, flag=None):
    """The dry-run plan's condaDetect line, which names the resolved module
    list and where it came from. Dry run so nothing loads anything."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    argv = [bash, BOOTSTRAP, "--dry-run", "--env-file", str(tmp_path / "cluster.env")]
    env = dict(os.environ)
    env.pop("STEERLAB_MODULES", None)
    if rendered is not None:
        source = tmp_path / "rendered.env"
        source.write_text(
            f'export STEERLAB_MODULES="{rendered}"\n', encoding="utf-8")
        argv += ["--env-file-from", str(source)]
    if sourced is not None:
        env["STEERLAB_MODULES"] = sourced
    if flag is not None:
        argv += ["--modules", flag]
    proc = subprocess.run(argv, text=True, capture_output=True, check=False, env=env)
    assert proc.returncode == 0, proc.stderr
    return next(line for line in proc.stdout.splitlines() if "[condaDetect]" in line)


def test_module_list_resolves_from_the_site_before_the_scripts_fallback(tmp_path):
    """Audit c26. ``module load Miniforge3`` was one institution's way of
    providing conda, hardcoded for every site. It is now
    ``environment.modules``, resolved in the same four-step order as the
    login-node guard: an explicit flag, the pushed render, the sourced site
    environment, then the script's own fallback — which is labelled as one."""
    declared = _module_plan(tmp_path / "a", rendered="Python/3.12 CUDA/12.8")
    assert "module load Python/3.12 CUDA/12.8" in declared
    assert "the pushed render" in declared

    sourced = _module_plan(tmp_path / "b", sourced="SitePython")
    assert "module load SitePython" in sourced
    assert "the sourced site environment" in sourced

    # An explicit flag beats both, and an empty one means "load nothing" —
    # a site whose Python needs no module must be able to say so.
    flagged = _module_plan(tmp_path / "c", rendered="Ignored", flag="MyModule")
    assert "module load MyModule" in flagged and "Ignored" not in flagged
    assert _module_plan(tmp_path / "d", flag="") .endswith("no modules declared || use conda/mamba on PATH")

    fallback = _module_plan(tmp_path / "e")
    assert "module load Miniforge3" in fallback
    assert "(fallback)" in fallback


# --- controller pre-expiry successor chain (open-issues §1) -------------------
#
# The handler is bash inside the sbatch template, so "engine-pure" here means
# the real shell code with FAKE scheduler binaries under it: the same
# `tests/fakebin` doubles `test_fake_scheduler.py`'s `fake_slurm` fixture uses,
# driven by the same env protocol (FAKE_SLURM_LOG / FAKE_SBATCH_FAIL, plus the
# FAKE_SQUEUE_NAMED name-lookup this chain needs). No Slurm, no timing, no
# background server: the chain region is sliced out of the template and called
# synchronously, so every assertion is deterministic.

FAKEBIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fakebin")

#: The banner that opens the chain region and the trap line that closes it.
#: `test_controller_template_documents_the_contract` pins both, so renaming an
#: anchor fails loudly instead of silently slicing an empty library.
CHAIN_START = "# --- pre-expiry successor chain"
CHAIN_END = "trap chain_successor USR1"


def _chain_library(tmp_path):
    """The template's chain region, extracted verbatim into a sourceable file."""
    lines = open(CONTROLLER, encoding="utf-8").read().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(CHAIN_START))
    end = next(i for i, line in enumerate(lines) if line.startswith(CHAIN_END))
    assert start < end
    path = tmp_path / "chain-region.sh"
    path.write_text("\n".join(lines[start:end]) + "\n", encoding="utf-8")
    return path


def _fakebin(tmp_path):
    """Copy the committed doubles and re-assert the exec bit (iCloud sync can
    drop it) — `fake_slurm`'s own preamble, without the pytest fixture."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in ("sbatch", "squeue", "sacct", "scancel"):
        target = bindir / name
        shutil.copy(os.path.join(FAKEBIN, name), target)
        target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return bindir


def _run_chain(tmp_path, *, calls=1, metadata=None, job_id="47463858",
               job_name="steerlab-serverd", env=None):
    """Source the chain region and call ``chain_successor`` ``calls`` times."""
    metadata = metadata or (tmp_path / "meta")
    metadata.mkdir(exist_ok=True)
    log_dir = tmp_path / "calls"
    log_dir.mkdir(exist_ok=True)
    harness = tmp_path / "harness.sh"
    body = [f'. "{_chain_library(tmp_path)}"'] + ["chain_successor"] * calls
    harness.write_text("\n".join(body) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [bash, str(harness)], text=True, capture_output=True, check=False,
        env={
            **os.environ,
            "PATH": str(_fakebin(tmp_path)) + os.pathsep + os.environ.get("PATH", ""),
            "FAKE_SLURM_LOG": str(log_dir),
            "FAKE_SLURM_JOB_ID": "47999999",
            "STEERLAB_METADATA_ROOT": str(metadata),
            "SLURM_JOB_ID": job_id,
            "SLURM_JOB_NAME": job_name,
            **(env or {}),
        })
    submissions = []
    call_log = log_dir / "sbatch.calls"
    if call_log.exists():
        submissions = [line for line in call_log.read_text(encoding="utf-8").splitlines()
                       if line.strip()]
    marker = metadata / "serverd.chain.json"
    return proc, submissions, marker


def test_controller_chain_submits_one_successor_and_stamps_lineage(tmp_path):
    """§1's whole point: a pre-expiry USR1 must produce a successor job, and
    the successor must be traceable to the job that bore it."""
    proc, submissions, marker = _run_chain(tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert len(submissions) == 1, submissions
    # --export=NONE is deliberate: the running allocation's SLURM_* variables
    # outrank the successor's own #SBATCH directives.
    assert "--export=NONE" in submissions[0]
    assert submissions[0].endswith("controller-job.sbatch") or "harness.sh" in submissions[0]
    lineage = json.loads(marker.read_text(encoding="utf-8"))
    assert lineage["predecessor"] == "47463858"
    assert lineage["successor"] == "47999999"
    assert lineage["chainIndex"] == 1
    assert "successor queued: job 47999999" in proc.stdout


def test_controller_chain_is_idempotent_within_one_job(tmp_path):
    """Slurm can deliver the warning more than once, and the operator can send
    one by hand; the second call must be a no-op, not a second job."""
    proc, submissions, _ = _run_chain(tmp_path, calls=3)
    assert len(submissions) == 1, submissions
    assert proc.stdout.count("successor already submitted for job 47463858 — no-op") == 2


def test_controller_chain_no_ops_when_a_sibling_controller_is_already_queued(tmp_path):
    """A legacy `afterany` successor, or an operator-started controller, means
    a successor exists already — the guard asks squeue by job name."""
    proc, submissions, marker = _run_chain(
        tmp_path, env={"FAKE_SQUEUE_NAMED": "47463858\n48000001"})
    assert submissions == []
    assert not marker.exists()
    assert "already queued or running — no successor" in proc.stdout


def test_controller_chain_ignores_only_itself_in_the_squeue_answer(tmp_path):
    """Our own job is always in that answer (we are RUNNING); it must not read
    as "a successor already exists" or the chain would never fire at all."""
    _, submissions, _ = _run_chain(tmp_path, env={"FAKE_SQUEUE_NAMED": "47463858"})
    assert len(submissions) == 1


def test_controller_chain_respects_the_operator_veto_marker(tmp_path):
    metadata = tmp_path / "meta"
    metadata.mkdir()
    (metadata / "serverd.no-chain").write_text("", encoding="utf-8")
    proc, submissions, marker = _run_chain(tmp_path, metadata=metadata)
    assert submissions == []
    assert not marker.exists()
    assert "vetoed by" in proc.stdout


def test_controller_chain_respects_the_billed_allocation_toggle(tmp_path):
    proc, submissions, _ = _run_chain(
        tmp_path, env={"STEERLAB_CONTROLLER_RESUBMIT": "0"})
    assert submissions == []
    assert "chaining disabled" in proc.stdout


def test_controller_chain_defaults_to_on(tmp_path):
    """The historical toggle defaulted OFF and nothing ever set it — which is
    exactly why job 47463858 died with no successor. Absent env means ON."""
    proc, submissions, _ = _run_chain(tmp_path)
    assert len(submissions) == 1
    assert "chaining disabled" not in proc.stdout


def test_controller_chain_failure_is_loud_and_leaves_no_marker(tmp_path):
    """A site's queued-job cap is the expected failure. It must not look like
    success, and it must not poison the marker — the interim ops rule (cycle
    serverd by hand) is what applies next."""
    proc, submissions, marker = _run_chain(
        tmp_path, env={"FAKE_SBATCH_FAIL": "sbatch: error: QOSMaxSubmitJobPerUserLimit"})
    assert proc.returncode == 0, "a failed chain must not take the daemon down"
    assert not marker.exists()
    assert "WARNING: could not queue successor" in proc.stderr
    assert "QOSMaxSubmitJobPerUserLimit" in proc.stderr
    assert "steerlab-cli cluster controller start" in proc.stderr


def test_controller_chain_index_continues_the_lineage(tmp_path):
    """A generation that finds itself named as the previous marker's successor
    adopts that chain index, so the lineage counts generations rather than
    resetting to 1 every 24 h."""
    metadata = tmp_path / "meta"
    metadata.mkdir()
    (metadata / "serverd.chain.json").write_text(
        json.dumps({"predecessor": "47000000", "successor": "47463858",
                    "chainIndex": 3}), encoding="utf-8")
    proc, submissions, marker = _run_chain(tmp_path, metadata=metadata)
    assert len(submissions) == 1
    assert json.loads(marker.read_text(encoding="utf-8"))["chainIndex"] == 4
    assert "chained successor at chain index 3" in proc.stdout


def test_controller_template_traps_only_usr1_and_waits_on_the_server(tmp_path):
    """The two structural facts the chain depends on: TERM (what `scancel`
    sends) is NOT trapped, so a deliberate cancel ends the chain; and the
    server is a background child rather than an `exec`, because an exec'd
    process replaces the shell and no trap can fire."""
    text = open(CONTROLLER, encoding="utf-8").read()
    assert "\ntrap chain_successor USR1\n" in text
    assert "trap chain_successor USR1 TERM" not in text
    assert 'exec "@PYTHON@"' not in text
    assert '"@PYTHON@" -m steerlab_server.cli serve --port "$PORT" &' in text
    assert 'wait "$STEERLAB_SERVER_PID"' in text
    # The mechanism that never fired is gone, not merely disabled.
    assert "--dependency=afterany" not in text.split("HISTORY.")[1].split("NOW.")[1]


# --- node-local scratch gres (cluster-operator requirement, 2026-08-19) ------

def test_scratch_gres_flag_adds_the_line_to_the_synthesized_env(tmp_path):
    """``--scratch-gres`` is how a hand run states what the profile-driven path
    states as ``constraints.storage.nodeScratchGres``: node-local scratch
    requested as its own Slurm gres token."""
    proc, env_file, _ = _materialized_run(
        tmp_path, materialize=False, extra=["--scratch-gres", "lscratch:100"])
    assert proc.returncode == 0, proc.stderr
    installed = env_file.read_text(encoding="utf-8")
    assert 'export STEERLAB_SLURM_SCRATCH_GRES="lscratch:100"' in installed


def test_scratch_gres_is_absent_by_default(tmp_path):
    """Declare-or-omit: without the flag the synthesized file gains no line and
    nothing about an existing hand-bootstrapped site changes."""
    proc, env_file, _ = _materialized_run(tmp_path, materialize=False)
    assert proc.returncode == 0, proc.stderr
    assert "STEERLAB_SLURM_SCRATCH_GRES" not in env_file.read_text(encoding="utf-8")
