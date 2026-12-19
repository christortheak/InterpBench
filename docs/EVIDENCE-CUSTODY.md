# Local evidence custody

A successful Swift evidence import now retains the exact archive, verifies the
published run files, and writes a separate receipt. This applies to the shared
importer used by the app, auto-import and CLI. Runs and study manifests do not
receive custody or concurrency fields.

The receipt records the archive SHA-256, metadata SHA-256, imported run IDs,
expanded-file hashes, local workspace, and remote origin when the caller knows
it. Scientific completeness is optional: an absent metadata field stays unknown.
Failure evidence is retained and identified separately from complete evidence.
Logs or other members not expanded into a run remain in the retained archive.

## Public verification

`steerlab-cli remote import` returns `custodyReceipt`, `custodyReceiptSHA256` and
`archiveSHA256` in its JSON result. Keep the receipt digest from that result.
For later discovery, including receipts created by a chain import, use the run ID:

```sh
steerlab-cli data custody <run-id> --json
```

`result.inventory.entries` lists matching receipts, including archives carrying
that run as a pipeline stage. `issues` reports unreadable/corrupt receipts instead
of silently hiding them. An empty inventory does not establish that evidence is
missing: local runs and older imports may have no receipt. Listing validates the
receipt identity but does not read and verify all evidence bytes.

Then, with the originating workspace selected:

```sh
steerlab-cli data verify-custody <receipt-sha256> --json
```

This is a local, read-only operation. It checks the receipt's content address,
workspace identity, retained archive and every recorded expanded file. Success
returns `result.verified: true` and the receipt. Failure returns exit 65,
`custodyUnverified`, and a repair action. Missing arguments return a usage error.
The shared Swift API is `EvidenceCustodyStore.loadVerified(receiptSHA256:workspaceRoot:)`.

Reverification proves current local possession of the recorded bytes, not their
scientific validity, all possible study outputs, or permission to remove a remote
copy. A partial archive can have valid custody. Unknown remote origin cannot
establish the source identity required for cleanup. Use the digest from the import
result or import ledger; a hand-authored JSON document is not an import receipt.

## App and workbench HTTP

In the study's local Runs & Results, expand **Evidence retained locally** for the
selected run, then choose **Verify retained evidence**. The view uses the local
workspace from that displayed run's path, independent of compute selection.
Discovery and hashing run off the UI actor; a replaced view does not publish a
late verification result into a different run. Refresh clears the previous check.

The Swift workbench exposes the same read-only operations:

- `POST /api/evidence/custody/list`, body `workspaceRoot` (absolute path) and `runID`.
  Returns `ok` and `inventory`, with the same inventory as the CLI.
- `POST /api/evidence/custody/verify`, body `workspaceRoot` and `receiptSHA256`.
  Returns `ok`, `verified`, `receiptSHA256` and `receipt` on success.

Both require exactly the named fields. An invalid request returns 400
`invalidCustodyRequest`; a different workspace returns 409
`custodyWorkspaceChanged`; failed verification returns 409 `custodyUnverified`.
Each refusal includes a repair action. These routes never select a study, connect
compute or delete files. They capture the served workspace before background work.

## Storage and failure behavior

- Exact archives live under `.steerlab/evidence-archives/<sha256>.tar.gz`.
  Identical archive bytes share one retained copy. Archive hashing streams bytes.
- Receipts live under `.steerlab/evidence-custody/<sha256>.json`. Their filenames
  identify their exact JSON bytes. Verification never updates or repairs them.
- Auto-import's external ledger records the receipt and archive hashes. Explicit
  manual re-import can refresh a legacy entry by verifying existing evidence;
  polling still deduplicates a known origin and current bundle version.
- Receipt publication is part of successful import: failure rolls back newly
  published runs, preserving previously verified runs. A failed import may leave
  an unreferenced retained archive. Existing transport downloads are also retained.
- Archive links and special files refuse before run publication. Verification
  refuses symlinked custody storage or expanded evidence. A copied workspace has
  a different identity and does not inherit cleanup authority from these receipts.

## Automatic import bounds

The app's evidence auto-import (on by default for SSH sites; the health card's
per-site toggle turns it off) polls the connected controller's job list and
brings succeeded run bundles home through the verified importer above. A live
controller on 2026-09-13 showed what an unbounded version of that does: an
app launched for a build check connected through a live tunnel and began
fetching every succeeded job the local ledger had never seen — hundreds of
bundles — and the controller stopped answering when the app was killed
mid-transfer. The service is now bounded, and every decision it makes is a
row in its `events` feed (the Activity surfaces and the health card badge
read the same feed):

- **Settle window.** The first automatic pass transfers nothing until 60 s
  after the service starts (`Configuration.settleDelay`). The arming and the
  deferral are recorded once each. *Import now* and a job row's Import button
  are a person asking and run immediately, settle window or not.
- **Per-pass cap.** One automatic pass transfers at most five new bundles
  (`Configuration.maxImportsPerPass`); the rest are recorded as deferred and
  picked up by later passes, so a cold ledger against months of jobs works
  through them visibly, a few per minute, instead of all at once.
- **Concurrency.** At most two bundle downloads are in flight from the app at
  once, whoever asks (`EvidenceTransferGate`, shared by auto-import, the job
  rows, and chain import). Science exports (`POST /api/science/jobs/{id}/export`,
  which tar and hash a job's whole output on the controller) serialize —
  one at a time — and are only ever requested by an explicit fetch: the
  *Fetch and verify evidence* button or `remote science-fetch`. Auto-import
  has no path to an export; it handles study evidence bundles only.
- **Launch check.** Under `STEERLAB_LAUNCH_CHECK=1` (the build script's
  post-assembly launch) the service neither polls nor transfers and records
  that decision; see the build notes in `docs/ONBOARDING.md`.

The controller side is bounded too: bundle downloads stream on a dedicated
executor (`STEERLAB_DOWNLOAD_CONCURRENCY`, default 8, refusing with `503` and
`Retry-After` when saturated rather than queueing), stop within one chunk of a
client disconnect, and science exports run one at a time on their own worker,
so `/api/capabilities`, `/api/jobs`, and the science plan/submit routes keep
answering while transfers are in flight.

## Which of a run's archives is its evidence

A run directory on the engine can hold more than one evidence archive:

- `<run>.evidence-bundle.tar.gz` is the archive the packager writes.
- `<run>.repaired-<n>.evidence-bundle.tar.gz` is a corrected archive. A split
  run that was interrupted mid-merge is finished from its parts, and the
  archive its record names is then compared with the finished run, file by
  file. An archive that was made while files were missing is never replaced.
  It stays on disk as it is, and a corrected one is published beside it.
- `<run>.partial.evidence-bundle.tar.gz` is what a failed stage leaves.

One rule decides among them, and the engine and the app both follow it
(`experiment/evidence_archives.py`, `EvidenceArchiveName.swift`): a run's
evidence is its complete archive of the highest generation, where the
packager's own archive is generation 0 and `repaired-<n>` is generation n. A
complete archive of the same run and a lower generation is superseded, and is
offered as the run's evidence nowhere. A partial archive is the run's evidence
only where there is no complete one. Whatever its name, an archive is an
archive of `<run>`: a run's id never carries `.repaired-<n>`.

Where each reader gets its answer:

- **A job's record** names the archive and its digest in
  `result.evidenceBundle`, so a reader that has the record needs no rule.
  After a correction the record names the corrected archive, lists what it
  replaced under `result.supersededEvidenceBundles` (path, digest, when, and
  the reasons), and notes the comparison under
  `result.mergeRepaired.evidenceChecked`, whose `outcome` is `kept`,
  `corrected`, `packaged`, `incomplete`, `notConfirmed`, `noArchive`,
  `notRequested`, or `packagedAfterRepair`. A corrected archive that could not
  be made, or a run that could not be confirmed against its parts, is said in
  `result.evidenceIncomplete` with the reasons and the repair.
- **A run's listing** names the archive in `evidenceBundle`, and lists it
  before the ones it supersedes in `files`. An app released before corrected
  archives existed takes the first archive in that list, so it also gets the
  right one from a current engine.
- **The housekeeping status** lists only a run's evidence under
  `evidence.bundles`, with `runId` the run's own id. Superseded archives are
  under `evidence.superseded`, each with `supersededBy`. The app does not show
  that second list yet.

## Remaining adapters and lifecycle work

Chain import summaries still report run outcomes rather than receipt digests;
`data custody` discovers their receipts afterward. Some older panel paths cannot
yet supply complete remote origins. Python receipt parity, managed cleanup
plan/apply, dependency checks, interactive UI qualification and the complete
remote acceptance journey remain implementation work. No cleanup
operation is enabled by this change. Never improvise deletion inside immutable
`runs/` directories.
