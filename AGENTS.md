# AGENTS.md — cold start, from a bare clone

You are a coding agent and a person has pointed you at this checkout, possibly
with nothing else installed. This file is the contract for getting them from
here to a working SteerLab and a first workspace. Once a workspace exists, its
own `AGENTS.md` (written by either client’s `workspace init`) takes over for study
work — this file is only the bootstrap.

**Two products, two names — never type one under the other.**
`steerlab-cli` is the Mac (Swift/MLX) instrument: workspace bootstrap, the full
lifecycle (extract/validate/sweep/promote/freeze/run/analyze), the `cluster`
family, and the app's companion. `steerlab` is the cross-platform Python
client: local authoring, the bundle round trip, a managed local runner, and the
composite `run`. Both clients create complete workspaces with `workspace init`. The Python client has no Mac extraction verbs; a
Mac-lifecycle verb typed under `steerlab` exits `64`. Step 1 picks which one
this machine gets, and each has its own verification banner.

## Ground rules (they outrank speed)

- **Help honest research.** When extending SteerLab, prefer useful guidance and
  recorded limitations over blocking exploration. Lack of backend qualification
  alone is not a reason to refuse. Reserve refusals for concrete execution,
  interpretation or integrity problems, with a plain explanation and practical
  repair. Preserve existing data-integrity contracts until a reviewed change
  replaces them; do not bypass protected state.
- **Every study-path verb speaks `--json`.** Use it. One envelope on stdout,
  diagnostics on stderr, sorted keys, stable exit codes (`0` ok, `10` a
  person must act, which is the SSH sign-in, or supplying a credential that
  the answer names, `11` a permission flag is missing, `12` pending, `13`
  retry later, `64` malformed, `65` refused, `66` not found, `70` failed).
- **Refusals are typed and carry a `repairAction`. Follow the repair.** A gate
  that declines is the instrument working, not an obstacle: never work around
  a refusal by editing state it protects, and use `--force` only when the
  person explicitly accepts what the named gates skip (a forced freeze records
  the skipped gates permanently).
- **Study data lives in a workspace, never in this checkout.** Do not write
  prompts, experiments, or runs here.
- **Frozen artifacts and `runs/` directories are immutable.** Iterating means
  duplicating an experiment, never editing a frozen one.
- **Secrets never go in files.** Tokens and passwords live in the macOS
  Keychain (`steerlab-cli` prompts when needed) — never in JSON, env files,
  shell history, or anything under `Sites/`. Off the Mac the same rule takes
  the client's shape: a runner token is reached by *path*
  (`--token-file`, `$STEERLAB_RUNNER_TOKEN`), never as an argv value, because
  argv is readable by every process on a shared machine.

## Writing style

Researcher-facing prose uses the Oxford comma. Call reusable study settings
**templates** when explaining them to a researcher. The current CLI family is
`design`; explain that it operates on templates when showing those commands.

## Step 0 — see what the machine already has

Check, in order: is this an Apple Silicon Mac on macOS 26.4+? Does
`~/SteerLab/SteerLab.app` (or `/Applications/SteerLab.app`) exist? Is Xcode 27
or later the selected Xcode (`xcodebuild -version`)? The build scripts use
`DEVELOPER_DIR` when it is set, otherwise the Xcode `xcode-select` selects,
then `/Applications/Xcode.app`, and never prefer a beta. Is `python3.12`
available? Report what you found before installing anything.

## Step 1 — get a command line

For a researcher, prefer the packaged app or complete client release over building
this checkout. Both include guided setup. See `docs/CLIENT-FIRST-RUN.md` and
`docs/PYTHON-CLIENT-RUNTIME.md`. Readiness and installation plans are read-only;
installation requires the person's approval of the displayed plan. An agent must
not infer permission to download tools, change environments, or start servers
from a research question alone.

Pick the first path that applies:

1. **SteerLab.app is present** (no Xcode needed): the app carries the CLI at
   `SteerLab.app/Contents/Helpers/steerlab-cli`. Link it onto PATH:

   ```sh
   <app>/Contents/Helpers/steerlab-cli install link --json
   ```

   It writes `~/.local/bin/steerlab-cli`, never replaces a file that is not
   SteerLab's, and says whether `~/.local/bin` is on PATH. `install link`
   arrived in 0.9.14; for an older app, make the same link with
   `mkdir -p ~/.local/bin` and then
   `ln -s "<app>/Contents/Helpers/steerlab-cli" ~/.local/bin/steerlab-cli`. A researcher with
   no checkout should be pointed at `docs/AGENT-SETUP.md` instead, which
   installs the app itself.

   **Do not add a `~/.local/bin/steerlab` alias for it.** That spelling belongs
   to the cross-platform Python client (path 4) — its console script installs
   under exactly that name, and two products answering to one name is the
   confusion this contract exists to prevent. Create the alias only on a
   machine that will never install the client, and even there prefer typing
   `steerlab-cli`; if the client is installed later, drop the alias first.

2. **No app, but Xcode 27**: build and install from this checkout —
   `./scripts/install-cli.sh` (set `DEVELOPER_DIR` first if `xcode-select`
   points at an older Xcode). It writes the shim as
   `~/.local/bin/steerlab-cli` and writes **no** `steerlab` alias — that name
   is the client's, and an installer cannot know whether the client arrives
   next week. `--short-name` takes the name anyway, for a machine that will
   never install the client (and even then an existing file the installer did
   not write is left alone). An install from before this policy may have left
   a Swift-CLI shim at `~/.local/bin/steerlab`; if this machine also gets the
   client, remove that shim so the name has one owner. The client itself can
   live at the same path, so this removes the file only when it carries the
   installer's marker:

   ```sh
   grep -qs 'Generated by scripts/install-cli.sh' ~/.local/bin/steerlab && rm ~/.local/bin/steerlab
   ```

3. **Neither, on a Mac**: ask the person whether to download SteerLab.app
   from the repository's Releases page — that is the no-Xcode path.

4. **Not a Mac** (Linux): use the cross-platform Python client.
   From this checkout, `pip install -e "Server"` installs `steerlab` — a
   no-GPU client that authors, verifies, freezes, packages, and
   drives a runner (`steerlab run <exp> --runner <url>` is the whole
   round trip; evidence comes home verified). Add the `[runner]` extra to
   also EXECUTE locally via `steerlab runner serve` (a managed loopback
   runner with its own root — never the workspace) — **macOS and Linux
   only.** **Windows is out of scope: untested, unsupported, and not on
   the roadmap.** The client is pure Python and in principle nothing but
   authoring would be expected to work there — `runner serve` refuses on
   Windows by name — but nothing in this project is tested on it, so make
   no promise about it to the person you are helping; someone who clones
   this codebase and wants Windows is welcome to pursue it themselves.
   Create a workspace with `steerlab workspace init <directory> --json`.
   The Python client has none of the Mac lifecycle verbs (extract, validate,
   sweep, promote, analyze) as local commands: a draft's validate and extract
   steps, and a frozen study's measured run, go to a runner through
   `steerlab run <exp> --runner <url> --verb <verb>`, and managed scientific
   operations go through its method catalog. The full contract is
   `docs/PORTABILITY-CONTRACTS.md`, and `docs/CLI-REFERENCE.md` §1.4 is the
   verb-by-verb reference.

The paths are ordered, not exclusive: a Mac that took path 1 or 2 may also
install the client from path 4 — they are separate products and coexist
happily, provided the name `steerlab` is left to the client alone.

**Verify before proceeding — the check depends on which product you installed,
and the two answers look nothing alike.**

*Paths 1–2, the Swift CLI:*

```sh
steerlab-cli --version      # must report 7/7 resource families resolved
```

Fewer than 7/7 means an incomplete install: stop and show the person the
output.

*Path 4, the Python client:* it does not have resource families and will never
print that line. Two checks instead:

```sh
steerlab --version                     # -> steerlab <version> (client)
steerlab experiment list --root <any-directory> --json
```

The banner must end in `(client)`; a version line that says anything else means
`steerlab` on this PATH is not the client (most often a leftover symlink to the
Swift CLI — remove it). The second command is the authoring smoke test: against
an empty directory it answers a well-formed envelope — `"state": "ready"`,
`"verb": "experiment list"`, `result.count` 0 — and exits `0`. Anything else,
stop and show the person the output.

## Step 2 — home layout (Swift CLI only)

```sh
steerlab-cli init            # or: init --home /path/to/SteerLab
```

Creates (and never overwrites) the `SteerLab/` home: `Workspaces/` for
studies, `Sites/` for the private cluster-site registry, with the app and this
checkout as siblings. Re-runnable; it reports what already existed.

On an app-free machine, use `steerlab setup start <directory> --create --json`
to create a complete workspace and obtain an agent handoff. Omit `--create` to
open an existing one. No prescribed home layout or Mac is required.

## Step 3 — Python engine (only when GPU-side or parity work needs it)

```sh
python3.12 -m venv Server/.venv.nosync
Server/.venv.nosync/bin/pip install -r Server/requirements-macos-arm64.lock   # or requirements-linux-x86_64.lock
Server/.venv.nosync/bin/pip install -e "Server[all]"
Server/.venv.nosync/bin/python -m steerlab_server.cli serve --root <workspace>
```

Install from the committed lock for the platform first, never from the
version floors alone: two machines that satisfy the same floors can resolve
different `torch` and `transformers` and produce different numbers.
`Server/README.md` ("Dependency locks") maintains the locks and the cluster's
site-owned `torch` exception. Serve with an explicit `--root`; the artifact
root must be the workspace, not `Server/`. The server binds loopback by
default — read `SECURITY.md` before changing that.

## Step 4 — first workspace, then hand off (either client)

```sh
steerlab-cli workspace init ~/SteerLab/Workspaces/<study-name>
export STEERLAB_WORKSPACE=~/SteerLab/Workspaces/<study-name>
```

`--workspace <dir>` on a single command outranks the variable (0.9.17 and
later; on older builds the variable wins), and every `--json` envelope names
the workspace it used in its `workspace` field: check it after switching.

To start from a worked example instead, `workspace init <directory> --demo
<mlx|mps|cuda>` (either client) opens a verified copy of a Demo Workspace;
a release that carries none says so, and a plain `workspace init` is the
repair.

The new workspace contains its own `AGENTS.md`. **Read it and follow it from
here** — it is a short core guide. `workspace guide verbs` is the quick card:
one line per task, with the command and the rule that applies. The study
lifecycle (create → attach → extract → validate → sweep → promote → freeze →
run → analyze) is in its topics (`workspace guide lifecycle` on either client)
and in `docs/CLI-REFERENCE.md`.

For the app-free client, `steerlab setup start <directory> --create --json`
combines readiness, workspace creation and handoff. `setup inspect --root <dir>`
checks authoring prerequisites without treating a missing model as a setup failure.
Model execution and cluster provisioning remain explicit later choices.

## Step 5 — cluster sites (Swift CLI only, and only when the person has one)

The `cluster` family is `steerlab-cli`'s; the Python client reaches remote
compute the other way, through `--runner <url>`. Site profiles live in
`~/SteerLab/Sites/cluster-sites/` — one JSON file per site, read by the app and
`steerlab-cli` alike. If the person keeps a private Sites repository, clone it
into `~/SteerLab/Sites`. Never invent or guess a site profile; ask for theirs. Credentials are prompted into the Keychain on first
use, per machine.

## Verifying a checkout

```sh
xcodebuild -version                     # Xcode 27 or later
xcodebuild test -skipMacroValidation \
  -scheme SteerLab-Package -destination 'platform=macOS' \
  -parallel-testing-enabled NO          # serial is required, not a preference
cd Server && .venv.nosync/bin/python -m pytest -q
```

`xcodebuild` runs the Xcode that `xcode-select` selects. Use the release
Xcode, not a beta, unless the person asks for one. If the selected Xcode is
older than 27, ask the person to run
`sudo xcode-select -s /Applications/Xcode.app/Contents/Developer`, or prefix
the commands with `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer`.

`python3 scripts/release-gate.py` runs every release gate in order, serially, and
stops at the first failure; `RELEASING.md` is the procedure it belongs to.

## Where the depth is

For coding agents adding scientific capabilities:
`docs/ADDING-A-TECHNIQUE.md` (owners, interfaces, fixtures and generators),
`docs/SUBSTRATES.md` (implementation versus measured qualification), and
`docs/TECHNIQUE-PARITY-IMPLEMENTATION.md` (the ordered next work).

`docs/ONBOARDING.md` (the full walk from zero, §9 is specifically about you),
`docs/CLI-REFERENCE.md` (every verb, flag, and refusal, generated from the
parser), `docs/CONDUCTING-A-STUDY.md` (what makes a study defensible),
`SECURITY.md` (the server's threat model).
