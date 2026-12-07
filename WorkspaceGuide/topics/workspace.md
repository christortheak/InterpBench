# The workspace folder

<!-- client: all -->

## What this folder is

A workspace is a plain folder. It is its own git repository, created with an
initial commit, whenever git is available at creation. Layout:

```
prompts/          git-versioned inputs (see "Where things live")
experiments/      experiment manifests — freezable recipes
runs/             immutable run outputs (gitignored)
catalog/          GENERATED navigation over runs/ (symlinks; gitignored)
adapters/         per-adapter training data and outputs
exports/          files written by `results export` (derived; gitignored)
playground/       playground transcripts (exploratory; never a study's evidence)
.steerlab/        this machine's working state (gitignored, except workspace.json)
WORKSPACE.md      the marker file that makes this a workspace
.gitignore        runs/, catalog/, exports/, adapters/**/*.safetensors,
                  .steerlab/* except workspace.json, .steerlab-local-server.pid,
                  .DS_Store
```

A folder counts as a workspace if it carries `WORKSPACE.md` or at least a
`prompts/` directory.

`.steerlab/` names servers and local paths, so it stays out of a workspace
someone may push; its `workspace.json`, the workspace's compute choice, is
shared. A workspace made by an earlier version lacks these rules: add the
lines `exports/`, `.steerlab/*`, `!.steerlab/workspace.json`, and
`.steerlab-local-server.pid` to its `.gitignore`, and stop tracking anything
already committed there with `git rm -r --cached <path>`, which leaves the
files on disk.

An experiment is a **recipe**, not results: it pins inputs by SHA-256 plus the
options used to derive vectors from them, and runs re-derive deterministically.
That pinning is the firewall — settings are chosen and frozen *before* behavior
is measured, so a result cannot be reverse-fitted to the settings that produced
it.

## Pointing the client at this workspace

<!-- client: mac -->

Resolution order, exactly: (1) `--workspace <dir>` on the command; (2)
`STEERLAB_WORKSPACE`; (3) the app's in-process override; (4) the app's persisted
choice, honored only while that directory still exists; (5) in a developer build
only, the source checkout it was built from. (Before 0.9.17 the variable came
first, so a variable left over from another workspace beat the flag.) With none of these, the command refuses with
`noWorkspace` (exit 65): run `steerlab-cli workspace init <dir>`, then pass
`--workspace <dir>` or set `STEERLAB_WORKSPACE`.

**Set the environment variable once at the start of your session** rather than
passing `--workspace` on every call:

```bash
export STEERLAB_WORKSPACE=/abs/path/to/this/workspace
```

<!-- client: python -->

The workspace is named with `--root <dir>` on each command, or with
`STEERLAB_WORKSPACE` once for the session; `--root` takes precedence over the
variable. There is no default: a command that
needs a workspace and was given none refuses with `error.code`
`workspaceNotSet` and changes nothing.

```bash
export STEERLAB_WORKSPACE=/abs/path/to/this/workspace
```

`workspace init` and `setup start` take their destination as a positional
argument, never through `--root`. The `runner`, `science`, `setup`, and
`authoring` families, and `workspace guide`, also run when no workspace is
named.

<!-- client: all -->

Every JSON response carries a top-level `workspace` field — a sibling of
`state`, never something under `result` — naming the root that answered, so you
can tell a wrong-workspace answer from a wrong answer. Check it on your first
command, and compare **resolved** paths: it echoes the path you configured with
symlinks intact, so `/tmp/ws` and `/private/tmp/ws` are one directory
disagreeing on paper. `realpath` both sides before concluding they differ.

<!-- client: mac -->

If this folder is not a workspace yet — no `WORKSPACE.md`, no `prompts/` — run
`steerlab-cli workspace init <path>` first. `experiment create` will *not* do
this for you: it will build a half-workspace and say nothing.

<!-- client: python -->

If this folder is not a workspace yet — no `WORKSPACE.md`, no `prompts/` — run
`steerlab workspace init <directory>` first. It needs a new or empty
directory, and it never replaces existing files.

<!-- client: all -->

### A Demo Workspace, for a first look

When the researcher wants to see a finished study before designing their
own, `{{cli}} workspace init <new-folder> --demo <backend>` opens a copy of a
Demo Workspace this install carries: `mlx` (this Mac, quick start), `mps`
(this Mac, full capabilities), or `cuda` (another machine). It copies the
demo, checks every copied file against the original and every study as
`experiment verify` would, sets the workspace to that backend, and commits
once. The original is never opened. Read the copy's `README.md` first; the
result's `nextAction` points there. A build may carry none, and then the verb
says so and changes nothing. A demo is a starting point to read and run, not
the researcher's study: their own work goes in a new workspace, or in a
`duplicate` of the demo's draft.

<!-- client: mac -->

## Keeping the Mac app current

Start each session with `steerlab-cli --version --json`. Its `result.update`
says whether a newer release is out: `state` is `releaseAvailable`,
`upToDate`, `newerSourceAvailable`, or `unknown` (with the `reason`), beside
`thisVersion` and `latestRelease`. An answer from an earlier check carries its
age, and `answerIsStale` when it is more than a day old. `appCopies` lists
the SteerLab.app copies in `/Applications`, `~/Applications`, the folder
holding this app, and `~/SteerLab`, with each one's version, the one
`~/.local/bin/steerlab-cli` runs, and any that is a different app
(`foreign`). The command asks GitHub at most once a day, and only while the
app's automatic update checks are on: it uses the app's own setting, so a
researcher who turned checks off in the app has turned them off here too. No
other command looks for updates. `--check` asks once now, as Check for
Updates… does in the app.

When the answer carries a `clientUpdateAvailable` advisory (`workspace guide`
and `setup inspect` carry it too, from the last recorded check), tell the
researcher, then show them the plan from `install update-plan --json`, run by
the full path the advisory names: that copy's own command line, which a bare
`steerlab-cli` may not be. The plan downloads nothing but the release lookup.
It says what will be downloaded and checked, which copy is replaced, where the
current one is kept, and what to bring up to date afterwards, including a
`cluster push` for each cluster site. Install only after the researcher
approves that plan, with the command its `apply` field gives
(`install update --expect <planSHA256> --yes --json`). If it answers
`planChanged`, the plan moved: review a fresh one with the researcher. It also
refuses, with a repair, while SteerLab is open, or while another `steerlab-cli`
command runs from that copy. An update replaces only the copy this command
line belongs to.

<!-- client: all -->

## Where things live

| Path | What goes there | Shape |
|---|---|---|
| `prompts/concepts/<name>/positive.jsonl` | contrastive stimuli, concept-present | `{"text": "…"}` per line |
| `prompts/concepts/<name>/negative.jsonl` | contrastive stimuli, matched control | `{"text": "…"}` per line |
| `prompts/concepts/<name>/validation.jsonl` | held-out probe (`workspace guide lifecycle`) | `{"text": "…", "expresses": true\|false}` per line |
| `prompts/concepts/<name>/markers.json` | optional marker word list | `{"words": ["…"]}` |
| `prompts/concepts/<name>/provenance.json` | where an imported concept came from: source files, SHA-256, counts, seed | written by `concept import-chat`; read-only |
| `prompts/tasks/*.jsonl` | the measured task prompts | `{"id", "prompt", ["options", "target"]}` per line; ids unique |
| `prompts/rubrics/*.md` | judging instruments (Markdown) | prose rubric; pinned by file, not inline text |
| `prompts/batteries/*.jsonl` | capability probes | `{"prompt", "answer", "grading"}`; grading ∈ `exact_number`, `yes_no`, `token_exact`, `exact_normalized`, `regex` |
| `prompts/neutral/corpus.jsonl` | neutral corpus that denominates norm-unit α | `{"text": "…"}` per line |
| `prompts/templates/`, `probes/`, `readers/`, `dev/`, `panels/`, `parsers/`, `generation/`, `emotions/` | other pinned inputs | per their loaders |
| `experiments/<name>/experiment.json` | the manifest | written by the CLI; edit through verbs, not by hand |
| `experiments/<name>/pinned/` | freeze-time snapshot of every pinned input | written by `freeze`; read-only |
| `runs/<timestamp>-<slug>/` | one immutable run | see "Immutability" in `AGENTS.md` |

A new workspace is born with generic INSTRUMENTS only — batteries, the neutral
corpus, dev prompts, the parser registry, judge-rubric and data templates, and
the dataset-generation prompts. It carries **no concepts**: `prompts/concepts/`
exists and is empty, and authoring or importing a concept is the first real
step. A worked example (stimuli, task prompts, a battery — a recipe, never
vectors or runs) ships separately as a sample workspace you open on purpose.
**None of the seeded content is study material — adapt it before any run you
intend to keep**, and every concept needs its own `validation.jsonl` or freeze
refuses (`workspace guide lifecycle`).
