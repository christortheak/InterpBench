# Installed environment file against the profile's render

Fixtures for the comparison `cluster bootstrap plan`, `cluster bootstrap
apply`, and the read-only `cluster` verbs make between the environment file
installed on a site and the one the site profile renders (public issue #18).
The comparison is `ClusterEnvironmentFileComparison.compare` in
`Sources/ExperimentKit/ClusterEnvironmentFileComparison.swift`, tested by
`Tests/ExperimentKitTests/ClusterEnvironmentFileComparisonTests.swift`.

## Files

- `hand-kept.installed.env.txt` — an installed file of the kind the issue was
  filed from: written by `bootstrap.sh` from its built-in fallback values at
  first setup, then edited by hand. It sets variables the profile does not
  declare, gives others a different value, quotes two the way the render does
  not, assigns one name twice, and carries four lines that are not a plain
  `export NAME=value`.
- The render it is compared with is
  `../cluster-site-profile/example-slurm-site.env.golden.txt`.
- `hand-kept.report.golden.json` — the structured block the JSON envelope
  carries as `environmentFile`: the state, both digests, the three lists, and
  the count of lines that were not compared.
- `hand-kept.difference.golden.txt` — the same difference as the text output
  prints it.
- `hand-kept.advisories.golden.txt` — the two advisories a differing file
  raises: `environmentFileKept` (an apply kept it) and `environmentFileDrift`
  (a read-only verb found it).

## Masked values

Two values in the installed file sit under secret-like names
(`STEERLAB_AUTH_TOKEN`, `EXAMPLE_PROVIDER_API_KEY`). They are made-up strings,
not credentials, and the test asserts that neither appears in any golden: a
value is masked whenever its variable's name contains `TOKEN`, `SECRET`,
`PASSWORD`, `PASSWD`, `CREDENTIAL`, `KEY`, `PASS`, `PWD`, or `AUTH`, in any
case. A value is also masked when it has the shape of a common credential, or
holds a secret-like `NAME=` of its own, whatever its variable is called; no
fixture here holds such a value, and the tests assemble them.

Masking for display is liberal; what the profile will carry is decided
precisely, and the two are kept apart so that the difference never tells a
person to do something the profile refuses:

- `EXAMPLE_PROVIDER_API_KEY` is a secret's name. The profile does not carry
  it (`environment.extraExports` refuses it), so its line names no field and
  says that a replacement drops it from the file.
- `TOKENIZERS_PARALLELISM` is masked for display, because its name holds
  `TOKEN`, and is not a secret's name. Its line says to declare it in
  `environment.extraExports`, and that its value is not shown.

## What is recorded

The goldens here are what is SHOWN: the difference with its values. What is
written to disk on the Mac is the same difference by variable name and
profile field only (`recordedDifferenceLines`, tested by
`theRecordedDifferenceHoldsNoValue`); it has no golden, because it holds
nothing these do not.

## Regenerating

```sh
STEERLAB_WRITE_ENV_FILE_GOLDENS=1 swift test --no-parallel \
  --filter ClusterEnvironmentFileComparisonTests
```

Regenerate only for a deliberate change to the comparison or its wording, and
read the diff.

## No institutional identifiers

Every name and path here is fictional (`/work/examplelab`, `EXAMPLE_…`).
