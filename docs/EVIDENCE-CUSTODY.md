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
  `corrected`, `packaged`, `reconciled`, `keptAgainstTheRun`, `accepted`,
  `incomplete`, `unconfirmed`, `notConfirmed`, `noArchive`, `notRequested`,
  or `packagedAfterRepair`.
- **A run's listing** names the archive in `evidenceBundle`, and lists it
  before the ones it supersedes in `files`. An app released before corrected
  archives existed takes the first archive in that list, so it also gets the
  right one from a current engine.
- **The housekeeping status** lists only a run's evidence under
  `evidence.bundles`, with `runId` the run's own id. Superseded archives are
  under `evidence.superseded`, each with `supersededBy` (the later archive of
  the same run, never another run's that happens to share the folder). The
  app does not show that second list yet. Archives that are still being
  written sit in a scratch folder under `runs/.merge-staging/`, which the
  status neither lists nor counts.

An archive is a run's evidence only once it is whole. Whoever creates an
archive's name in a run first writes a marker beside it
(`<archive>.publishing`) and removes the marker once the archive is complete
and synced. This matters in two cases, where a file has the name before all
its bytes are there: when a job packages its own run for the first time, and
when a corrected archive is published on a filesystem that makes no hard
links, where the name is created and the bytes are copied into it. An archive
with its marker beside it is nobody's evidence: the rule above passes over
it, it supersedes nothing, neither it nor its marker appears in a run's
listing or in the housekeeping status, and the earlier verified archive stays
the run's evidence. Its name is still taken, so nothing else is published
under it.

If the process that was writing is stopped, the next decision about that run
settles what it left, by what the marker records and nothing else:

- An archive that has the digest its marker records was whole. It is kept,
  and the marker is removed.
- A file the marker says the publisher itself created is part-written. It is
  removed, and a whole archive is published under the next name. The marker
  stays, so the interrupted name is never used again.
- A marker whose publisher had created nothing under the name is removed,
  and no file is touched. Whatever is under the name is another writer's and
  is read as it would be without the marker. The one exception is an empty
  file, which is what a publisher stopped at the very start leaves: it stays
  marked and is never evidence.

A publisher that is still running on the same machine is left alone, and one
on another machine is given six hours. No archive is ever replaced, and no
file is removed that its publisher did not record as its own.

## When a run's evidence is not ready

How a run ended and whether a verified archive of it is ready are two facts,
and a job's record keeps them apart. The run's `status` is the first. The
second is `evidenceReadiness`, beside `evidenceBundle`, and one rule ties the
two together: **`evidenceBundle` is on a record if, and only if, a verified
archive of the run is ready.** A reader that knows nothing about readiness
therefore finds either the right archive or none, and never an old one.

`evidenceReadiness.state` is one of four words:

- `ready`: the record names the archive, and `bundlePath` and `bundleSha256`
  repeat it.
- `retrying`: an archive is owed and could not be written for a reason that
  can pass, such as a full disk. The engine tries again on its own, after one
  minute, five minutes, fifteen minutes, and then every hour, and `retry`
  says when. Nothing is noted as checked for good until an attempt succeeds.
- `incomplete`: the run's files do not make a complete archive. Either a
  pipeline's ledger is missing, cut short, or empty, or names no run directory
  (or an empty one) for a stage it records as completed; or the run no longer
  holds a file that was verified as its evidence, and no archive on the server
  holds it. A person puts the files back, then packages the run.
- `unconfirmed`: the run holds a file with other bytes than its retained
  parts rebuild, or than were verified as its evidence, and no archive on the
  server holds the verified ones; or the archive the record names cannot be
  read and nothing else on record says what the run held. A person compares
  them before anything is packaged.

Every state but `ready` also carries `reason`, `reasons`, `affectedFiles`
(relative to the run directory), `repair` (an `action` of `wait`,
`packageOnServer`, or `inspectFiles`, a `message`, and the `command` to run
where there is one), and `withheld`. The repair never asks for the study to
be submitted again: the run finished, and it is the archive that is owed.

`withheld` lists the archive the record named before, with its digest. That
archive is kept on the server exactly as it was, and its path and digest stay
valid, so it can still be downloaded by path for a deliberate look. It is
offered as the run's evidence nowhere: not on the job, not in the run's
listing (`evidenceBundle` is null there, and the file is named under
`withheldFiles`), and not in the housekeeping status (it is under
`evidence.withheld`, with the state and the reason). The app's automatic
import, a job's Import button, and Results all decline it and say why.

A record with no `evidenceReadiness` has not been examined, and reads as it
always did.

### What a run's evidence is held to

A run directory can change after its archive was made: a table is deleted, a
value is edited, a stage's folder is lost. Comparing an archive with the
directory as it is now cannot tell that from an archive that was made too
early, so the engine keeps its own account of what was verified. For each
run, the job store keeps the member names and hashes last established as the
run's evidence, every stage and the pipeline's ledger included. The account
is in the store, outside the run, and nothing is written into `runs/` for it.
It comes from four places only:

- an archive that was verified as the run's evidence (`archive`);
- a merged run that was held to its retained parts (`parts`);
- the archive a record written by an earlier release names (`recorded`),
  read as it is on disk, even where the file at that path has another digest
  than the record gives (an archive that was compressed again in place still
  says what the run held); and
- an archive a person accepted as it stands (`accepted`), which is the only
  way a member is ever dropped or changed.

The archive a record named last keeps speaking for the run while a decision
is being retried. A `retrying` state means that a decision could not be made
or an archive could not be written, not that anything was found against the
archive, so a file the directory loses in the meantime is still in the run's
evidence when the retry succeeds. If the job store cannot take the account
(a locked database, for example), nothing fails over it: the run stays
succeeded, the archive is named, and the account is read from the archive
again the next time the evidence is decided.

Every path that decides a run's evidence goes by that account
(`experiment/evidence_decision.py`): a run that has just finished, the
repair of an interrupted merge, a retry, a check another process asked for,
and packaging on demand over HTTP and by the command.

- **The directory still holds everything that was verified.** It may have
  gained files. The run's archive is kept where it holds the directory, and
  otherwise a new one is validated and published beside it. This is how a
  table that was written late reaches the evidence.
- **The directory lost a verified file, or holds one with other bytes.**
  Nothing is published from it. Where an archive on the server still holds
  everything that was verified, that archive stays the run's evidence: the
  state is `ready`, the path and the digest are unchanged, and
  `evidenceReadiness.discrepancy` says what the directory no longer holds
  (`since`, `reason`, `reasons`, `affectedFiles`, and `repair`). The archive
  imports as it was verified. Where no archive holds it, the state is
  `incomplete` (files are only missing) or `unconfirmed` (a file has other
  bytes), with the files named, and no archive is offered. The repair names
  `--as-it-stands` only where that command would be accepted: a directory
  whose ledger makes no archive at all cannot be packaged on anyone's word,
  and the advice is then to put the files back.

A split run whose parts are still on the server is held to them first when
its evidence is decided again: a file the parts prove is added back, by the
repair that only adds, and a file the parts contradict is left as it is.

`evidenceReadiness.verified` summarizes the account on the record: `at`,
`basis` (one of the four words above), `members` (how many), and
`manifestSha256` (one digest over the sorted names and hashes).

An archive is its path and its digest together. Where the file at the path a
record names has another digest than the record gives, the file is read as
what it is. If it holds the verified evidence, the record is brought to the
digest that is on disk, and the pair it named before is listed under
`result.unavailableEvidenceBundles` (`bundlePath`, `bundleSha256`, `since`,
and `why`). That list is history: the bytes it names are not on the server
and cannot be downloaded, and it is never mixed with
`supersededEvidenceBundles`, whose files are all still there and are listed
under the digest each has on disk. The list is kept when a record is read
again from the file its job wrote, and a record never names as its archive a
pair it lists there.

A record can name its archive in three places (`result.evidenceBundle`,
`result.runResult.evidenceBundle`, and `result.result.evidenceBundle`), and
its readiness repeats the pair. A record is in line with an archive only when
every one of them gives the same path and the same digest. A record that
names one path under two digests says nothing about which bytes are meant,
and both clients decline to import from it. `steerlab-server bundle evidence
<run-dir>` repairs it: the engine decides the run's evidence again and writes
one pair in every place. An engine that starts also looks for such records by
itself, at the end of its first pass, so the command is rarely needed. The
one record it leaves is a succeeded job's that names an archive kept outside
the run it is of, which the engine has no run to decide for.

A job that did not succeed has no verified evidence to decide. Its partial
archive is a failure's record, and it is the one archive that is written
again under the same path when the run fails again. Where such a job's record
names an archive under a digest the file does not have, or under two, the
engine brings the record to the bytes that are on disk, in every place, lists
the pair that is gone under `result.unavailableEvidenceBundles`, and states
no readiness. Where no file is at the path and the record gave two digests,
the record names no archive, and both pairs are listed as gone. The command
says which job's record this is, and that the archive it prints is made from
the run's files and is not that job's. A job that is still running is left
alone, because it writes its own record when it ends.

What the engine decided about a run's evidence stays on the record when the
record is read again from the file the job itself wrote, which happens after
a restart and whenever an operator runs `steerlab-server jobs reconcile`.
That file names the archive the job first made. The readiness, the archive
the record names (or that it names none), and the list of superseded archives
are carried over, in every place the record keeps them. The one exception is
a file that names an archive the engine has not seen, because the job ran on
and packaged itself again: the record then names that archive, as not yet
examined, and lists the earlier ones as superseded. Where the file and the
decision name one path with different digests, the one that matches the bytes
on disk stands.

### One rule for publishing an archive

Automatic packaging after a merge, a corrected archive after a repair, and
packaging on demand (`POST /api/bundles/evidence`, `steerlab-server bundle
evidence <run>`, and the app's import of a pipeline that was left unfinished)
follow one rule (`experiment/evidence_publication.py`):

1. If the run's current archive already holds the run as it is now, that
   archive is the answer, and nothing is written. Asking twice gives the same
   path and the same digest.
2. Otherwise, and only where the directory still holds everything that was
   verified as the run's evidence (see "What a run's evidence is held to"), a
   candidate is built in scratch and checked there before it has a name
   anyone can find: a usable ledger for a pipeline, every stage the ledger
   declares, a run directory that holds something for every completed stage
   that writes one (promotion writes none), a complete disposition, every
   member against the files on disk, every member that was verified before,
   and no disagreement with the merged run it has to hold.
3. A candidate that passes is published under a name of its own
   (`<run>.repaired-<n>.evidence-bundle.tar.gz`). No archive is ever written
   over, so every path and digest a record or a receipt already holds stays
   valid, the superseded ones included.
4. A candidate that fails is discarded. The archive that was there stays, and
   the record says why under `evidenceReadiness`.

The archive a pipeline's last job makes of itself is held to the same checks
before the run's record names it. One that holds the pipeline is named as it
is; one that does not is left where it is, and the record names a verified
archive made beside it, or says why there is none. A job that packages its own
run takes the run's first archive name only where the run has no complete
archive yet, and the next name otherwise, so it never writes over one either.
An archive of a run that failed (`<run>.partial.evidence-bundle.tar.gz`) is
outside this rule: it is a failure's record, it is never offered as the run's
evidence, and a later failure of the same run writes over it.

`steerlab-server bundle evidence <run> --out <file>` writes to a file you
name and refuses to write over one that exists. Everything under the
server's `runs` directory is read as a run or as evidence: a folder there is
listed as a run, and a file with the ending `.evidence-bundle.tar.gz` is
offered as evidence. So `--out` (and `outputPath` over HTTP) refuses every
path under `runs`, however the directory is spelled or linked, and every
path inside a directory the run's archive holds, because a file added to a
run changes the run. Name a path outside `runs`. Over HTTP a relative
`outputPath` is resolved under `runs` and is therefore always refused; on
the server, use `--out` with a path elsewhere. A named file is nobody's
evidence, no record is changed for it, and the answer's `bundlePath` is the
path that was written. Run the command under the server's own environment, so that
it reads the server's job records; it says so when the job store it finds is
empty.

A directory that no longer holds what was verified is packaged only on a
person's word, given as `--as-it-stands`. SteerLab does not decide which
version is right. Without the flag, nothing is published from the directory:
where the verified archive is still on the server it is the answer, with
`discrepancy` naming the files that differ, and where it is not, the request
is refused (HTTP 409, exit code 65) with the state and the files. Naming an
output file does not stand in for the flag: `--out` without `--as-it-stands`
is refused for a directory that lost or changed verified files.

With the flag, the run is packaged as it stands, and the command prints the
archive's receipt. The word is for that archive and for no other. The
command leaves a request for the engine that names the archive's path, its
digest, its run, and the time of the decision, and the engine, which is the
one writer of a job's record, adopts exactly that archive or none: the record
then names it, and `evidenceReadiness.acceptedAsItStands` carries `at`,
`bundlePath`, and `bundleSha256`. If the directory changes again before the
engine reads the request, the accepted archive is still the one adopted, and
`discrepancy` says what differs now; a newer version is a new decision. If
the accepted archive has been deleted or altered by then, nothing is adopted,
the record stays as it was, and the job's log says so. Each request is kept
on its own, so a later request without the flag never inherits the word, and
a request that an earlier release left with the flag and no archive is
answered as a plain check. The decision is kept in the job store and on the
record, never in the run's files.

### Verifying a corrected archive beside an earlier import

A workspace that imported a run's first archive keeps that import. The
importer does not replace a run that is already in `runs/`, and a receipt is
never rewritten, so the corrected archive cannot be imported over it. Both
protections stay. To check a corrected archive, bring it into a workspace of
its own and compare the two receipts:

```sh
steerlab-cli workspace init <a-new-directory>
steerlab-cli --workspace <a-new-directory> remote import \
    <corrected-archive-path-on-the-server> \
    --sha256 <bundleSha256-from-the-job-record> --site <id> --json
steerlab-cli --workspace <a-new-directory> data custody <run-id> --json
steerlab-cli --workspace <the-first-workspace> data custody <run-id> --json
```

The corrected archive's path and digest are `result.evidenceBundle` on the
job's record, and the archive it replaced is under
`result.supersededEvidenceBundles` with the reasons. Each receipt lists the
expanded files with their hashes. A file named in the reasons should be
present in the new receipt and missing or different in the old one, and every
other file should carry the same hash in both. `steerlab-cli data
verify-custody <receipt-sha256>` in each workspace then confirms that the
bytes on disk are still the ones each receipt records. Cite the run from the
workspace that holds the corrected archive, and keep the first workspace as
the record of what was imported before the correction.

### Judge workers

A pipeline that stops at its judging step runs one worker job per judge
model. Each worker is on the run's record (`judgeFanout.workers`) before the
scheduler is asked for it, with the id its job will have and the name it is
submitted under, so a controller that stops and starts again finds the same
worker and never submits a second one. Before the judgments are merged, each
worker's output is checked as that worker's: the model and the judges it was
written for, the run and the packets it judged, and the digest the worker
recorded for the bytes it wrote. An output that fails the check is not
merged, and the run says which worker and why.

That digest is in the worker's own record, which the worker writes when it
ends. The scheduler can say a job completed before that record can be read,
so the merge waits for the record of every worker and does not go by the
scheduler's word alone. While it waits, the run stays running, nothing is
submitted again, and each waiting worker's entry in `judgeFanout.workers`
carries `awaitingRecord`, with the time the wait began and the path where the
record should be. After an hour the entry reads `overdue` and the run's log
says so, with the two ways on: put the record back at that path, and the run
continues on its own, or cancel the run. The run is not failed for a late
record, because the judgments are written and a record that arrives merges
them. A record that arrives and does not match the output refuses the merge,
as above.

A worker that release 0.9.26 or earlier submitted recorded no digest. Its
output is checked for the model, the judges, the run, and the packets, and
merged without a digest. The run's record lists those workers under
`judgeFanout.mergedWithoutWorkerDigest`, and its log says so.

A worker the scheduler will not take because the cluster's job limit is
reached, or because its walltime crosses a maintenance window, is held and
handed over again after a pause, as a part of a split run is. The general
accounting refusal that names no limit holds a worker for up to a day. A
scheduler that could not be reached has said nothing about the job: the
worker is looked for by name before it is handed over again. The same holds
for the job that runs the pipeline's remaining stages once the judgments are
merged: an unreachable scheduler does not fail the run. A worker whose
submission cannot be prepared because of the filesystem, for example a full
disk, is held and tried again after a pause, and is refused when a day of
that has passed. Each kind of wait counts its own day, from the first time
that kind was seen while the worker waited. Any other refusal fails the run
with the scheduler's words.

Once one judge has failed, been refused, or lost its record, the judging step
cannot complete, and no further worker is handed over for it. A worker that
was still waiting is withdrawn, and the run's error says so.

A cancel that arrives while a worker is still to be handed over, or is on
its way to the scheduler, is recorded and answered as pending. The run reads
cancelled, or failed, only once every worker that was handed to the scheduler
is known by name: one that was taken is stopped first, and no other is
submitted.

## Remaining adapters and lifecycle work

Chain import summaries still report run outcomes rather than receipt digests;
`data custody` discovers their receipts afterward. Some older panel paths cannot
yet supply complete remote origins. Python receipt parity, managed cleanup
plan/apply, dependency checks, interactive UI qualification and the complete
remote acceptance journey remain implementation work. No cleanup
operation is enabled by this change. Never improvise deletion inside immutable
`runs/` directories.
