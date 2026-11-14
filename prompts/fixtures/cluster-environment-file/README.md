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
`PASSWORD`, `PASSWD`, `CREDENTIAL`, or `KEY`, in any case. A value is also
masked when it has the shape of a common credential, whatever its variable is
called; no fixture here holds such a value, and the test assembles them.

## Regenerating

```sh
STEERLAB_WRITE_ENV_FILE_GOLDENS=1 swift test --no-parallel \
  --filter ClusterEnvironmentFileComparisonTests
```

Regenerate only for a deliberate change to the comparison or its wording, and
read the diff.

## No institutional identifiers

Every name and path here is fictional (`/work/examplelab`, `EXAMPLE_…`).
