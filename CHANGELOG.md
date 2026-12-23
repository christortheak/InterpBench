# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Schema compatibility is a promise, not a convention: workspaces and frozen
manifests created by one release keep loading and keep verifying in the next.
A breaking change to a run, manifest, or JSON-envelope schema gets a new
schema number, a reader for the old form, and an entry in this file — never a
migration that rewrites frozen bytes.

## [Unreleased]

- **A sweep can score a long decision item** (Python engine; reported from a
  sweep on a 100,000-token case packet). A sweep whose objective is
  `logprobShift` read each choice prompt in a single pass, so it ran out of
  GPU memory at its first step on a prompt that a study run reads in chunks
  on the same card.
  - **The sweep's readouts follow its prompt reading.** The choice rows (for
    the baseline, every cell, and every matched control) and the battery's
    choice items are read by the rule the sweep's generation uses. Steering
    lands where it did: at the end of the prompt and at each option token. A
    prompt under the rule's threshold is read exactly as before. The sweep
    records `answerTokenReadoutsFollowRule: true`. A resumed sweep keeps
    the reading its record states, and one started before this keeps its
    single pass, so every cell of one sweep is scored the same way; its log
    says so.
  - **The memory check measures the choice prompts.** For a sweep,
    `submit` and `submit-bundle` count the declared choice files, where
    they used a 2,048-token allowance and answered that the job fits. The
    card is sized by the larger of two passes: a choice readout (the
    longest choice prompt and its longest option) and a generation (priced
    as before). When the choice readout is the larger, the reading sent to
    the job is planned from it, and weights and cache that cannot fit the
    card refuse before the queue. A sweep with a short choice prompt, or
    another objective, is sized as before. A pipeline is still sized by
    its task prompts alone.

## [0.9.28] — 2026-12-22

- **A study that pins a vector can be packaged** (both clients; reported on
  the first use of a lens-direction sweep). `remote package` asked a pinned
  lens direction for a `stories.jsonl` it cannot have, and the Mac's bundle
  never carried the vector itself. The Python client asked a lens direction
  and a reader direction for a stimulus directory in the same way.
  - **What a bundle carries.** Both clients now pack the vector's two files.
    They pack the source concept's stimuli and validation set only where the
    vector was derived from a concept that has them. A lens direction, an
    OptVec vector, an imported SAE feature, and a reader direction need no
    stories, validation set, or placeholder files. A study with ordinary
    concepts packs what it packed before.
  - **`data check` agrees with `verify`** (Mac). A pinned vector has one row
    for its two files, checked against the pinned digests. A study whose
    concepts are all pinned vectors is no longer told that it lacks a neutral
    corpus.
  - **A packaging stop is a typed refusal with a repair** (Mac). With
    `--json` it exits `65`. A missing pinned vector answers `artifactPin`,
    and the repair depends on where the file lives: a frozen study's own copy
    when it has one, a cluster import for a run folder, and otherwise putting
    the file back.
  - **Freeze keeps a copy of the vector** (Mac) at
    `experiments/<study>/pinned/vector-<concept>.*`. The manifest keeps naming
    the file it pinned, and freeze does not ask git about a file under
    `runs/`.
  - **The engine checks a pinned vector before it replaces one.** A bundle
    whose files under `runs/` match what the engine holds leaves them alone
    and lists them as `alreadyPresent`. A pinned vector that differs from the
    engine's copy at the same path is refused at submission, before anything
    is queued, with a repair. Before, the engine's copy was replaced without
    a word.
  - **Known limits of that check, held for a later release.** It follows the
    path as the study spells it, so a vector attached through a symlinked
    folder or a path with `..` is not covered. It is made before the files
    are written, so two imports that overlap on one engine are not covered.
    Other files under `runs/` (an agent's vector, an adapter) are still
    replaced when their bytes differ. A frozen study whose concepts have
    names that differ only in case keeps one copy of a vector for both, so
    run `experiment verify` after restoring from that copy.
  - **Attaching a concept to a study type that will not use it says so.** An
    agent comparison and a multi-agent study record the concept and do not
    extract, sweep, verify, or package it. The attach still succeeds, with
    the advisory `conceptNotUsedByStudyType`. An agent comparison with an arm
    taken from a promotion runs its own sweep, does use the concept, and gets
    no advisory.
  - **The Mac packs a pinned SAE candidate roster.** Its absence from the
    bundle would have been refused on the engine, after the queue.
  - **A typed submission refusal's repair reaches the Mac's reader.** The Mac
    printed the engine's sentence and dropped the repair beside it.
- **A controller reads its job list without a file in the temporary folder**
  (Python engine). An ordered read of a large job list made SQLite open a
  temporary file, and on a node where that file could not be made the
  controller exited at start with `unable to open database file`. The job
  store now keeps that work in memory, and a failed first read names the
  store's file. The cause on the reporting node was likely, not proven: the
  same read fails the same way in a process that cannot open another file.

## [0.9.27] — 2026-12-22

- **Describe a steering direction in words with an imported natural language
  autoencoder** (`nla-describe`, Python engine). An NLA trained elsewhere on
  a base model writes short descriptions of a direction. This is the first
  part of the feature; [docs/NLA-INSTRUMENTS.md](docs/NLA-INSTRUMENTS.md) is
  the guide and says what is not built yet.
  - **Import a description** with the verbs that import a lens:
    `science artifact-plan` and `science artifact-import` accept
    `kind: "nla"` on both command lines and on the workbench's import routes.
    The import reads the description and any adapter configuration files it
    names, reads no tensor file, and publishes
    `runs/nla-instruments/<name>/instrument.json`. The name follows the
    description, so the same description is the same instrument on any
    machine, and importing it again finds it. An adapter can name the
    adapter library's own `adapter_config.json` in place of hand-copied
    numbers. An adapter whose configuration names an initialization that
    rewrites the base weights (PiSSA, OLoRA, and the like) is refused. In
    the app, the method's page in Research methods and guides has
    "Import an instrument's description…", which reviews and imports in the
    workspace on the Mac without an upload.
  - The workbench's import plan route now answers a refused description with
    that refusal's own repair, for every kind, as both command lines already
    did. It had answered with one general repair.
  - A new managed method, authored with `science interview`, `draft`, and
    `publish` like the others. Each direction gets one greedy description
    and four sampled ones by default, and so do its negation and three
    random directions, so a theme can be compared across them before it is
    read as specific to the direction. The report's guidance is written for
    the controls a run actually has, and a run with none says it offers no
    comparison.
    A description may run to 384 tokens by default.
  - The instrument is a JSON description in the workspace with closed key
    sets. Its tensor files stay on the engine that runs the job, under their
    SHA-256 in a subfolder of the lens library, and are placed by hand in
    this version. An engine refuses a plan whose files it does not hold, and
    a job reads each file once, hashes those bytes, and builds its tensors
    from the same bytes.
  - Nothing from a checkpoint is run. Adapters are built from whitelisted
    numbers and safetensors files and applied by the engine's own
    arithmetic; a checkpoint's loader code, tokenizer, and chat template are
    never read. The base model's own generation settings are set aside while
    a description is written.
  - Direct mode only: a vector is read at the layer the instrument was
    trained to read, and only its direction enters. The output is
    exploratory evidence and enters no frozen manifest.
  - The automated tests use a tiny random model. One live run on a public
    checkpoint for a 27B model is recorded in `docs/NLA-IMPORT-PLAN.md`
    ("Landing 1 as built"): for one direction on its own, the greedy
    description matched that checkpoint's own code character for character.
    That is one direction on one instrument, and it qualifies nothing.
  - After an independent review, before any release (findings NLA-1 to
    NLA-6):
    - A report names the inputs the job used. An adapter file is read once
      into host memory, hashed, and its tensors are built from those bytes,
      so nothing done to the file or to a folder above it can come between
      the hash and the read. Each vector and its sidecar are read once,
      hashed, and
      loaded from those bytes, and a queued job compares them, and the
      instrument's description, with the plan that was reviewed. A job whose
      inputs changed after the queue checked them publishes nothing.
    - One model revision is held across the request, the instrument, each
      adapter, and each vector. An import compares the revision an adapter's
      configuration file names with the description's, refuses two that
      differ, and takes the adapters' when the description is silent. A
      request refuses a vector extracted at another commit, as a study run
      does, and a vector that names no model. An absent revision or a branch
      name is reported and recorded, never read as a match. The row at the
      read layer must be one row of the model's width, checked where the
      plan is made.
    - The memory estimate counts an adapter's tensors at the run precision,
      where the engine has read the file's header, and reports the files'
      length on disk under its own name. What is not known is never part of
      the sum that can refuse a GPU type. The shared reader of a model's
      cached geometry now reads a checkpoint size written as a whole decimal
      and a precision kept with the language model.
    - The Mac shows the engine's review of a describe request: the counts,
      the read layer, the model checks, which machine has which files, and
      the next step. An operation the Mac has no words of its own for shows
      its owner's review instead of nothing.
    - Importing an instrument the workspace already holds still finds it,
      and now says when the record of its import (the receipt, or a kept
      source file) is missing or changed. Nothing is rewritten.
  - After a second review (findings R5 and R8):
    - **Automatic precision is counted as the device loads it.** A request
      with `dtype: "auto"` was sized at the precision its checkpoint is
      stored in, so a float32 checkpoint was refused a GPU that holds it at
      bfloat16, which is what the loader picks on CUDA. The plan now reads
      the loader's own rule: bfloat16 on CUDA, float32 on a CPU, and float16
      on an Apple GPU (Gemma 3 takes bfloat16 there). A request that names no device has no
      certain figure of its own; a job placed on one of a site's GPU types
      is compared at the CUDA precision, and the plan says so. The lens
      readout's estimate (`jlens-probe-batch`) follows the same rule. A
      named precision is counted as before.
    - **The adapter files a job holds on the host are compared with the
      job's memory request.** The plan's `memoryReview.host` says whether
      they fit, may not, or exceed the request, and the advice is to raise
      the request. It is an advisory and refuses nothing.
    - **An import record is `verified` only when the receipt is the plan it
      records.** The check compared the kept source files with the receipt
      and nothing else, so a receipt with its model revision edited still
      read as verified. The plan's hash is now computed again from the
      receipt, and the receipt's model and revision are held to the
      instrument's. `importHistory.covers` lists what was checked. It is a
      check of a record against itself, not a seal.
  - After a third review (finding C6):
    - **A checkpoint's size in memory is never guessed from a missing
      stored precision.** The lens readout's estimate (`jlens-probe-batch`)
      counted a checkpoint whose configuration names no stored precision,
      or names it `torch.float32`, at two bytes a parameter. A 40 GiB
      float32 checkpoint was then counted at twice its size in memory and
      refused a GPU that holds it. The name is now read one way by this
      estimate and the natural language autoencoder's, with or without the
      `torch.` prefix. Where the stored precision is not known, only the
      armed Jacobians are compared with the GPU, which can still refuse a
      plan on their own, and the plan's summary, its advisory, and that
      refusal say that the weights are not counted. The host-memory
      advisory for the capture is kept. The walltime allowance is still
      given and errs long.
    - **The fine-tune memory check reads a stored precision under either
      key.** `loraMemoryFit` read `torch_dtype` only, so a float32
      checkpoint whose configuration says `dtype` was counted at twice its
      size and failed a GPU that holds it. It now reads both keys. With no
      stored precision, or one it does not know, `loraMemoryFit` and
      `loraWalltime` are warnings that say so, where they were a guess.
  - After a fourth review (finding D7):
    - **The fine-tune checks read each part of a model for its own stored
      precision.** A model with a language model inside it can name one
      stored precision for the whole model and another for the language
      model, each as `dtype` or as the older `torch_dtype`. The checks
      flattened the two parts and then preferred one spelling, so the whole
      model's `torch_dtype` beat the language model's `dtype`: exchanging
      the two spellings on one checkpoint doubled the estimate and turned a
      pass into a refusal. Each part is now read under either spelling.
      Where the parts name two precisions, the configuration does not say
      how much of the checkpoint is in each, so `loraMemoryFit` and
      `loraWalltime` give the size as a range (`baseParametersRange`,
      `estimateBytesRange`, `estimatedHoursRange`, with the smaller reading
      in the fields that were there before). They pass where both readings
      fit, refuse where neither does, and otherwise warn and show both.
    - **The lens readout's and the natural language autoencoder's estimates
      count such a checkpoint at the least its weights can be.** They went
      by the language model's precision, so where that was the narrower one
      the weights were counted at their largest, in the part of the
      estimate that can refuse a plan. The weights are now counted as if
      all of the checkpoint were stored at the wider precision, the
      estimate says so (`weightBytesAre: "lowerBound"`, `storedDtypes`),
      and the walltime allowance goes by the narrower, so it still errs
      long.

- **Split runs on a cluster hold together when the controller stops or an
  acceptance arrives late** (Python engine; three defects from an external
  review on 2026-12-18, and four more from a second review of the repairs).
  - **A split pipeline's continuation is submitted once.** After the parts
    of a split run are merged, one job carries out the pipeline's remaining
    stages. A controller that stopped around that submission came back,
    made a second pipeline directory, and submitted a second job over the
    same evidence. The controller now records the pipeline directory before
    it fills it, and the job's id and name before it asks the scheduler. A
    controller that comes back finishes that attempt: it links a stored
    record, adopts a job the scheduler knows by that name, and submits again
    only when the scheduler says it has no such job, and believes that
    answer only ten minutes after the job was handed over, since a job the
    scheduler takes late appears late. A submission the scheduler never
    answered no longer fails the run. A cancel asked for while it is not
    known whether the job was taken is carried out once that is settled: a
    job that is found is stopped, and none is submitted. The continuation
    that follows a judging step goes the same way.
  - **A late acceptance does not move a finished job back.** Two
    acceptances of one held merge could both read the waiting job. The
    first went through and the run was merged; the second then wrote back
    what it had read, so a succeeded run returned to merging, and a
    pipeline lost the link to its continuation and submitted another. An
    acceptance now changes the stored job only while it still waits on the
    review that was shown, and a late one is refused with the words a late
    one always got. An acceptance that carries an old review is refused as
    before.
  - **A repaired merge holds everything a merge writes.** A merged run that
    lost its report is finished from its parts. The repair rebuilt only the
    tables and the report, so a run that had also lost its vector weights,
    its record of the hardware the parts ran on, its memory figures, or a
    panel transcript was marked succeeded and packaged without them, and
    altered weights were left under a new report. A merge and a repair now
    write from one list. The repair holds every file the run already has to
    what the parts rebuild, refuses before adding anything when one
    differs, never replaces a file, adds what is missing with the report
    last, and leaves the parts as they are. A merged directory made by an
    earlier release that differs from what this release rebuilds is refused
    in the same way, and merging the parts afresh is the repair.
  - **A cancel given while a continuation is being submitted is carried
    out.** While a split pipeline's remaining stages are on their way to the
    scheduler there is no scheduler job to stop, so a cancel given then is
    put on the run's record. It was then forgotten: the pass that was
    submitting linked the job and went on, the run stayed running, and
    nobody stopped the job; and a pass that was asking the scheduler about
    an earlier submission submitted again after the cancel. The cancel on
    record is now read after every answer from the scheduler: nothing is
    submitted once it is there, and a job that is linked is stopped, by a
    controller that starts later if the first one stopped. A stop the
    scheduler does not confirm is asked again, and a stop that cannot be
    asked for does not fail the run over a running job. A cancel given once
    every part has finished, when nothing is running, was answered "nothing
    to stop" and was not kept, and the pipeline's remaining stages were
    then submitted; for a pipeline it is now kept, the finished parts are
    still merged, and nothing more is submitted. A continuation that stops
    at a judging step under a cancel gets no judges, and one that reaches
    its time limit under a cancel is not submitted again. The cancel route
    answered `502` and told the researcher to run `scancel None`; while the
    job is on its way it answers `202`, says the cancel is waiting, names
    the run, and says where to look, and a split run whose part did not
    stop names that part's scheduler job.
  - **A continuation an older controller submitted is adopted.** See
    "Before upgrading a cluster's engine" below. Before anything is
    submitted for a split run that has neither an attempt nor a link, the
    job store is searched for a continuation that names the run and belongs
    to the step being taken. One is linked, and nothing is submitted.
    Several stop the run for a person, with the jobs named, the scheduler
    command that shows them, and what to do; none is linked, submitted, or
    stopped. A run with a judging step has two generations of continuation,
    and the earlier one is never taken for the later.
  - **A repaired run's archive is the repaired run.** A repair that put
    files back into a run left the record naming the archive made while
    they were missing, so the import of that archive, with the digest the
    record gave, had no weights. A repair now compares the archive the
    record names with the finished run, member by member and hash by hash.
    One that holds the run is kept. One that does not is never replaced: it
    stays where it is, a corrected archive is published beside it as
    `<run>.repaired-<n>.evidence-bundle.tar.gz`, and the record names the
    corrected one and lists the one it supersedes
    (`supersededEvidenceBundles`). If a corrected archive cannot be made,
    the record names no archive and says why (`evidenceReadiness`, below),
    with the repair. A run
    that an earlier release repaired is checked once, whether or not it has
    its report, and the check is noted on its record
    (`mergeRepaired.evidenceChecked`); a run that has been recorded
    succeeded since then is not failed by that check. Where the parts are
    no longer on the server the run cannot be rebuilt, the note says so
    (`runNotRebuilt`), and the archive is still compared with the run as it
    stands. A run with its report
    and no repair on record is not opened, as before. A pipeline's archive
    is compared for the merged run's members only, and a corrected one is
    the whole pipeline's. The superseded archive is offered nowhere: which
    of a run's archives is its evidence is one rule (the complete archive
    of the highest generation), and everything that picks an archive by
    its name follows it. The engine's housekeeping list offers only that
    archive, under the run's own id, and lists what it supersedes apart
    (`evidence.superseded`); a server run's file listing names it
    (`evidenceBundle`) and lists it before what it supersedes, so the app
    of release 0.9.26, which takes the first archive listed, imports the
    corrected one too. The app's Results import and its housekeeping
    reader follow the same rule against an engine that does not say.
  - **A repair has its own scratch folder, and takes no late file on
    trust.** A repair that was killed left its scratch folder under the
    run's own name, and every repair after it failed on that folder: a run
    still merging was marked failed and stayed failed, and a run recorded
    succeeded stayed unfinished for an hour. Each repair now makes a folder
    of its own. A file that another writer puts in the run while the repair
    is adding its own is still never replaced, and is now compared with the
    rebuilt bytes, whenever it arrives; one that differs ends the repair
    before the report is added. On a filesystem without hard links a file
    is created with
    `O_EXCL` and copied, where a rename could replace one that arrived in
    between.
  - After a third review (findings C1 to C4 and C7):
    - **Each judge worker is on the run's record before the scheduler is
      asked for it.** A pipeline that stops at its judging step runs one
      worker job per judge model. The workers were named on the run's
      record once, after the last was submitted, so a controller that
      stopped in between submitted them all again, and a cancel that
      arrived in between left the submitted ones running. Each worker now
      has a slot on the record first (`judgeFanout.workers`), with the id
      its job will have and the name it is submitted under. After a stop
      the controller asks the scheduler for that name before it submits
      anything, and a cancel is read before each hand-over. A run is not
      ended while a worker handed to the scheduler is still unknown by
      name. No worker is submitted once the judging step can no longer
      complete, for example after another judge has failed; the run says
      which was not submitted. A worker the cluster's job limit or a
      maintenance window turns away is held and handed over again, and the
      run says so. A worker whose submission cannot be prepared for a
      reason that can pass is held the same way and refused after a day;
      one whose settings are at fault is refused at once. A scheduler that
      cannot be reached is not a refusal, for a judge or for the step after
      judging: a run whose judges had merged used to be failed on it. Before the
      judgments are merged, each worker's output is checked as that
      worker's. Workers that release 0.9.26 submitted and never named are
      adopted; where two exist for one judge the run stops with
      `judge_review` and names both.
    - **A job's record says whether its evidence is ready
      (`evidenceReadiness`).** How a run ended and whether a verified
      archive of it is ready are two facts. The record names an archive
      (`evidenceBundle`) only when a verified one is ready. Otherwise it
      says `retrying`, `incomplete`, or `unconfirmed`, with the reason, the
      files, and the repair, and lists the archive it named before under
      `withheld`. An archive that could not be written for a reason that
      can pass is tried again on its own, where one failed attempt used to
      be noted as checked for good. The run listing, the housekeeping
      status (`evidence.withheld`), the app's automatic import, a job's
      Import button, and Results all decline a run that is not ready and
      say why. The decision stays on the record when the job's own record
      file is read again, after a restart or by `steerlab-server jobs
      reconcile`, including for an archive that release 0.9.26 wrote over
      in place: the record keeps the digest of the bytes that are there.
      `result.evidenceIncomplete` is gone.
    - **One rule publishes an archive, and nothing is written over.**
      Packaging after a merge, a corrected archive after a repair, and
      packaging on demand (`POST /api/bundles/evidence`, `steerlab-server
      bundle evidence <run>`, and the app's import of an unfinished
      pipeline) follow one rule. An archive that already holds the run is
      the answer, with the same path and digest. Otherwise a candidate is
      built in scratch and checked there, for a pipeline against its
      ledger, every declared stage, and the merged run, and published under
      a name of its own only if it passes. Packaging on demand used to
      write over the archive a record named with a digest, and a
      replacement for a pipeline was recorded as corrected without being
      compared with the run. `--out` (`outputPath` over HTTP) refuses a
      file that exists, and any path under the server's runs directory or
      inside a run the archive holds, however the path is spelled or
      linked: everything there is read as a run or as evidence. Over HTTP a
      relative `outputPath` is resolved under the runs directory, so it is
      always refused; no SteerLab client sends one. A run merged from parts that no longer is what its archive
      holds, or whose evidence is `unconfirmed`, is packaged only on a
      person's word (`--as-it-stands`), with or without `--out`. An
      archive that says its own evidence is incomplete is never kept as
      ready.
    - **A partly written report certifies nothing.** On a filesystem
      without hard links a repair copies `report.json` into place, so a
      controller killed mid-copy left a report of a few bytes, and the next
      one took the run for finished. A report is now taken for a run's only
      where it was verified against the shards.
    - **Scratch archives are not listed**, and a superseded archive names
      the later archive of its own run. A workspace that imported a
      superseded archive keeps that import; `docs/EVIDENCE-CUSTODY.md` says
      how to verify the corrected one beside it.
    - Left as they are: an archive of a failed run
      (`<run>.partial.evidence-bundle.tar.gz`) is still written over by a
      later failure of the same run, and the `merge_incomplete` failure
      text still advises submitting again.
  - After a fourth review (findings D1 to D6):
    - **A run's evidence is held to what was last verified, not to the
      run directory as it is today.** Every path that decided which
      archive is a run's evidence compared an archive with the directory
      as it was at that moment. A directory that had lost a table, or held
      an edited one, therefore made the earlier and better archive look
      wrong: a new archive of the damaged directory was published, called
      complete, and named on the record. Both archives verify when
      imported, because an import checks every file an archive lists and
      cannot know that one is missing from the list. The engine now keeps
      its own account of what was verified: for each run, the member names
      and hashes last established as its evidence, every stage and the
      pipeline's ledger included. The account is in the job store, outside
      the run. One decision (`experiment/evidence_decision.py`) is taken by
      a run that has just finished, the repair of an interrupted merge, a
      retry, a check another process asked for, and packaging on demand.
      Where the directory still holds everything that was verified, a file
      written late is added and a new archive is published beside the old
      one, as before. Where it lost a verified file or holds one with
      other bytes, nothing is published from it. An archive on the server
      that still holds what was verified stays the run's evidence, with
      the same path and digest, and the record says what the directory no
      longer holds (`evidenceReadiness.discrepancy`). Where no archive
      holds it, the state is `incomplete` or `unconfirmed`, with the files
      named. A retry goes by the same account, so a file that is lost
      while an archive is waiting to be written is not dropped from it. A
      pipeline stage the ledger records as completed must name a run
      directory that holds something (promotion writes none). Nothing asks
      you to run a study again. The account is held to the archive the
      record names: one that is of an earlier archive than the record's is
      not the last word, and the record's archive is read in its place.
      Where that later archive lacks a file the earlier one held, or holds
      it with other bytes, the record says so
      (`evidenceReadiness.departsFromVerified`: the earlier archive's path
      and digest under `earlier`, and the files under `missing` and
      `changed`, each list capped at 200 with the full count beside it).
      The engine cannot tell a job that wrote a file again from a file that
      was damaged, so the state stays `ready`, nothing is refused, the job's
      log says it once, and the earlier archive stays on disk, listed as
      superseded. An answer to packaging on demand carries the same key.
      The note follows the run's evidence: where a later archive is
      published in that one's place, the note goes with it, less any file
      that is back as it was verified, and it ends when nothing is left or
      when you accept the archive with `--as-it-stands`.
      For a run merged from parts, the parts speak only for the files they
      prove byte for byte, and the record's archive speaks for the rest. A
      file a person accepted with `--as-it-stands`, in place of the parts'
      or as absent, is never put back from the parts.
    - **The run listing and the housekeeping status offer the archive the
      record names.** Both chose the highest-numbered archive in a run,
      and a record does not always end on it. Where a succeeded job's
      record names an archive of a run, that is the one offered, and every
      other archive of the run is set apart. Where the record's archive is
      not on disk, nothing of that run is offered: the run listing carries
      `evidenceBundleNotThere` with the name the record has, and the
      housekeeping entries carry `recordNames`. A run no job's record
      names is listed by the name rule, as before. The archive offered
      stands first among the run's archives in `files`, before a failed
      attempt's partial archive too, and housekeeping lists a partial
      archive under `evidence.bundles` whether or not a record names the
      run. Of two records for one run, the later archive that is on disk
      is followed. A record that is malformed is passed over, where it could
      stop the whole listing. Two processes that
      publish for one run at the same time now end with one archive where
      they can: the second waits for the first and answers its archive.
    - **`--as-it-stands` is a word for one archive.** The command left a
      request that named the run directory and a flag, requests for one
      directory were combined, and the controller packaged whatever the
      directory held when it came to it, so a person's word could pass to
      bytes nobody had seen. The request now names the archive's path, its
      digest, and its run, each request is kept on its own, and the
      controller adopts exactly that archive or none. The record carries
      `evidenceReadiness.acceptedAsItStands` with `at`, `bundlePath`, and
      `bundleSha256`. If the accepted archive was deleted or altered in
      the meantime, nothing is adopted and the job's log says so. A
      request an earlier release left with the flag and no archive is
      answered as a plain check.
    - **The engine treats an archive as its path and its digest
      together.** Packaging on demand compared a record with an archive
      by path alone, and in the first place a record names one, so a
      record that named the path under another digest anywhere was never
      brought into line. A record is now in line only when every place
      that names an archive, and its readiness, give the same path and the
      same digest. Where the file at a recorded path has another digest
      and still holds the verified evidence, the record is brought to the
      digest on disk, and the pair it named is listed under
      `result.unavailableEvidenceBundles`, apart from
      `supersededEvidenceBundles`, whose files are all still there. A
      controller that starts looks for records that name one path under
      two digests and decides them without being asked, and
      `steerlab-server bundle evidence <run-dir>` does the same on
      request. A job that did not succeed is never given an archive made
      from the run's files: its record is brought to the bytes its own
      partial archive has on disk.
    - **A judge's judgments are merged on the worker's own record, not on
      the scheduler's word.** The digest a judge worker's output is held
      to is in the record the worker writes when it ends. The scheduler
      can report a job completed before that record can be read, and the
      merge then went ahead with no digest to compare, so judgments that
      had been changed on disk were merged. The merge now waits for every
      worker's record. While it waits the run stays running, nothing is
      submitted again, and the worker's entry in `judgeFanout.workers`
      carries `awaitingRecord` with the time and the path where the record
      should be. After an hour the entry reads `overdue` and the run's log
      gives the two ways on: put the record back, or cancel the run. The
      run is not failed for a late record. A record that arrives and does
      not match the output refuses the merge and says which worker. A
      worker of this release whose record names no digest is refused.
      Workers that release 0.9.26 or earlier submitted are held the same
      way, since they recorded the digest too: each one's record is waited
      for and read. Judgments are merged without a digest only where a
      worker's record has arrived and names none, or its job names no
      records directory; the run lists those workers under
      `judgeFanout.mergedWithoutWorkerDigest`, and its log says which.
    - **An archive that is still being written is nobody's evidence.** On
      a filesystem that makes no hard links, a corrected archive is
      created under its final name and its bytes are copied in. For as
      long as the copy took, and for good after a controller was stopped
      in the middle of one, the part-written file was the run's newest
      archive in the run listing and the housekeeping status. Whoever
      creates an archive's name now writes a marker beside it first
      (`<archive>.publishing`) and removes it once the archive is whole
      and synced. A marked archive is passed over everywhere, supersedes
      nothing, and appears in no listing, and the earlier verified archive
      stays the run's evidence. What a stopped writer left is settled by
      the next decision about that run, by one rule. An archive with the
      digest its marker records, or one that reads whole from start to end,
      is kept, and its marker goes. Whole means that every member reads
      and the compressed stream reads to its end with its own check
      passing: a file whose last bytes are damaged is neither whole nor
      cut short, and stays marked. A file is taken from under an archive's
      name only where it was just read as cut short (it is empty, or its
      compressed stream ends before its end) and the marker says the writer
      itself created it. It is moved to a scratch name beside it
      (`<archive>.<random>.writing`), not deleted, and never moved back;
      its name is then given up (`<archive>.withdrawn`) and the next
      archive takes the next number. A given-up name hides whatever is
      under it, as a marker does: a writer that was wrongly taken for
      stopped, and was then killed, can leave a file there that can be
      neither kept nor moved, and by its name that file would be the
      run's newest archive. A whole archive that comes under such a name
      is kept, and is offered once a settlement has read it as whole.
      Everything else stays as it is,
      marked and offered nowhere, and is tried again at the next decision:
      a file that could not be read, one that is neither whole nor cut
      short, and a cut-short one the marker does not say its writer
      created. The earlier archive stays the evidence meanwhile, and the
      log says which case it is. A scratch file is deleted only once nobody
      has written to it for six hours and it still reads as cut short; one
      that reads any other way is left for a person, and the log names it.
      A marker nobody can read is settled by the same rule after five
      minutes. No archive is replaced. One removal does not go by a
      reading: a writer that fails while it still holds its own marker
      removes the file it created. A job's first archive of its own run is
      written the same way; where its marker was settled while it was
      still writing, the job ends with an error that says the archive is
      not under its name, and names none. A failed
      run's partial archive is written under a scratch name
      (`<archive>.<random>.writing`) and renamed into place, so its name
      holds a whole archive or none; a later failure of the same run still
      replaces it.
  - **Before upgrading a cluster's engine, look at the scheduler for split
    pipelines in flight.** A controller of release 0.9.26 or earlier that
    stopped after the scheduler took a continuation and before it stored
    that job's record left nothing in the job store to find. The upgraded
    controller cannot know of that job, and submits the continuation as a
    first one. Before you replace the controller while a split pipeline is
    between its merge and its remaining stages (or between its judging step
    and the stages after it), compare the scheduler's jobs for that
    submission (`squeue -u <account>`, or `sacct` from the submission's
    start) with the run's record, and cancel a continuation the record does
    not name, or wait for the pipeline to finish.
  - **Upgrade the engine and everything that reads its run directories
    together.** A run directory can now hold `<archive>.publishing`,
    `<archive>.withdrawn`, and `<archive>.<random>.writing` beside its
    archives. None is a file of the run, a member of an archive, or
    listed. A `.writing` file that is more than six hours old was set aside
    and did not read as cut short: look at it before you delete it, since it
    can be a whole archive. An engine of release 0.9.26 or earlier that reads the same
    directory does not know them: it takes an archive that is still being
    written for the run's evidence, and packs these files into its next
    archive.

- **A held merge no longer reads as a failed run** (Python client).
  `steerlab run … --parallel` answered `remoteJobFailed` (exit `70`) when
  every part of a split run had finished and the merge was held for an
  acceptance. It now answers `mergeNeedsAcceptance` (`needsApproval`, exit
  `11`) with what differs, the job, the review, and the runner. The accept
  command is the repair, and the read-only preview is the next action. It
  submits nothing again and accepts nothing itself.
- **A finished job whose evidence is not ready is said to be that** (Python
  client; third review, finding C2). A runner's record can now say whether
  a verified archive of the run is ready (`result.evidenceReadiness`).
  `steerlab run` and `steerlab runner evidence` read it: when the evidence
  is not ready they fetch nothing, whatever archive the record names, and
  answer `evidenceNotReady` with the record's own reason and repair. For
  the state `retrying` the answer is `pending` (12): the runner's last
  attempt to write the archive did not finish and it tries again on its
  own. Otherwise it is a refusal (65) to repair on the runner's machine.
  The command printed to fetch the archive later carries the token file,
  the CA bundle, and the request timeout the command was given. The client
  used to fetch the archive the record still named and report a verified,
  succeeded run. A failed job whose evidence is not ready is still
  `remoteJobFailed`, and says so in place of "it packaged no evidence". A
  record that says its evidence is ready is read for the archive its
  account names.
- **An archive is its path and its digest together** (Python client and
  app; fourth review, finding D5). A record can name its archive in three
  places. The Python client took the first reference at the path a ready
  record names, whatever digest that reference carried. The app read the
  path and then the digest on their own, preferred the run's own result to
  the outer level, and did not look in a bundle job's nested result. Either
  could fetch an archive under a digest that was never its own, or an older
  archive than the one the record says is ready. Both now read one rule,
  held to the same shared cases: a ready record names the archive, and its
  own digest is the one the download is held to; with no such account the
  outermost reference is the archive, as the engine reads a record. A
  record that names one path under two digests, with nothing to say which,
  offers nothing. `steerlab run` and `steerlab runner evidence` answer
  `evidenceReferenceConflict` (65) with the path and the digests, the app's
  Import buttons say the same (the one in Compute › Server Jobs now also
  says why a run's evidence is not ready, where it said the job had no
  packaged evidence), the automatic import leaves the record alone, and
  the repair is `steerlab-server bundle evidence <run-dir>` on the server. For a record written before readiness that names two
  different archives, the app now takes the outer one, where it took the
  run's own.
- **Every answer `steerlab run` gives says what became of the job** (Python
  client). A refusal answered `changed: false` whatever the command had
  already done, so a held merge, met after the study was uploaded and its
  job created, read as a command that did nothing. `changed` is now true
  once any stage that writes has finished, in the workspace or on the
  runner, and when a submission's answer was lost. `result.wrote` names
  those stages. `result.submission.state` is `submitted`,
  `alreadySubmitted`, `notSubmitted`, `refused`, or `unknown`, with the
  job's id when there is one. Only `notSubmitted` says a repeat creates the
  first job. Decide whether a repeat is safe from `result.submission`, never
  from `changed` alone. An interrupt while the submission is unanswered now
  answers `submitOutcomeUnknown` (`pending`) where it left no document.
  A success answer that names no job (no id, an empty, blank, or null one,
  or a number) is `unknown` too, and answers
  `submitOutcomeUnknown` with `result.answeredWithoutJob`: the command used
  to go on "as job None" and call the submission `notSubmitted` (third
  review, finding C5). `steerlab runner submit` answers the same code,
  state, and exit; `result.submission` is `run`'s alone.
- **The commands a held merge prints can be run as printed** (Python client).
  The preview, the acceptance, and the watch that `runner status`,
  `runner merge`, and `run` print now carry the `--token-file`, the
  `--ca-bundle`, and the request timeout their own command was given, quoted
  for a shell. They name where the token is and never what it is.
- **`steerlab-server jobs merge` reads its whole command before it writes.**
  Given two job ids it recorded an acceptance for the first; more than one is
  now a usage error (`64`) and nothing is recorded. On every engine verb, a
  value flag with `--json` or `--out` where its value belongs is a usage error
  (`64`) with an envelope. Before, `--review --json` switched the envelope
  off.
- **`steerlab-server jobs recover` reads its whole command before it
  writes.** With a valid review token, a second job id was dropped and the
  first job recovered, and `--reason --confirm-owner-exited` recorded the
  flag's name as the reason. More than one job id, a flag where a value
  belongs, `--review-token` or `--reason` given twice, and a blank reason
  are now usage errors (`64`), said in the envelope and on stderr, and
  nothing is recorded.
  `jobs recovery` (the review) takes one job id too.
- **A reply that reasons is scored on its answer** (both engines; fifth
  review, findings E1, E3, and E7). A sampled generation that reasoned was
  parsed, graded, and judged from its whole text, so a reasoning block that
  tried out "NO" before the model answered "YES" was scored as NO. This held
  for every model that reasons, in every release that has had a reasoning
  setting. The answer is now told apart from the reasoning once, where the
  generation is, and every reader that scores a reply reads the answer.
  - A generation that reasoned keeps its whole text in `output` and gains two
    keys: `answer` and `answerStatus` (`answered`, `noAnswer`,
    `cutOffInReasoning`, or `unclear`). A study whose reasoning is off gains
    neither key and is read exactly as before.
  - The sampled tokens decide where the answer starts. A `</think>` written
    as ordinary text inside the reasoning does not move it.
  - These read the answer: the categorical choice, the numeric parsers,
    generated-text battery grading, the failed-attention-check exclusion, the
    paired judge on both sides, deferred judging packets, the per-response
    coder, and the choice re-read. A reply with no answer is no choice, is
    graded incorrect, and reaches a judge or the coder as an empty response.
  - **A paired judge of a reasoning study now sees the answers only.** It saw
    the reasoning as well before. A judged evaluation records which reading
    its sides were (`sideReading`). One begun before this change and resumed
    after it finishes on whole outputs, logs a warning, and says so in its
    report. Nothing is refused or discarded.
  - These keep reading the whole output, as in every completed study:
    `wordCount`, `distinct2`, `markerDensity`, the reader scores, the
    reasoning-style scores, the quote check of an adjudicated endpoint, and
    the results export.
  - **Completed runs are not changed.** `analyze --reread-choices` reads a
    stored reasoning run's choices again from the answer, in memory, and its
    stamp gains an `answerReading` block that counts the choices read from an
    answer, the replies with no answer, and the choices that differ from the
    stored ones. Without the flag, `analyze` on such a run reads the stored
    choices and adds one advisory line to `advisories.txt`. Two kinds of older
    record cannot be settled from their text and are counted apart: a reply
    with no tag when no probed capability record says whether the template
    opens the reasoning block (`promptFormUnknown`; probe the model first),
    and an agent arm's record from before agents recorded the level they ran
    at (`agentReasoningUnknown`).
  - A model that writes its reasoning as a separate message (Muse Glimmer
    1.5): the capability memo is now kept per tokenizer, so one model's
    message markers are never applied to another's tokens; a panel turn whose
    markers cannot be resolved is withheld from the next seat, and its text is
    kept for diagnosis; and a raw completion whose prompt quotes a marker is
    decoded as the raw completion it is.
  - The two engines are held to one reading by a shared fixture
    (`Tests/Fixtures/cross-engine/answer-reading.json`). One difference
    remains: the Python engine's capability battery generates at the study's
    level and reasoning budget and is read from the sampled tokens, and the
    Mac's generates under the thinking switch alone and is read from its
    text. Run the battery of a study that declares a level or a reasoning
    budget on the Python engine.
- **A sweep generates as its study runs** (Python engine; fifth review,
  finding E2). A sweep passed only the on-or-off thinking switch, so a study
  at any declared reasoning level was swept at the highest level under one
  budget shared by reasoning and answer. The sweep's development prompts,
  controls, and battery now use the study's declared level and reasoning
  budget, by the resolver the run uses, and `config.json` records them
  (`notes.sweepGeneration`).
  - A cell that wrote no answer in any development generation cannot win. A
    partly answered cell stays eligible and carries its counts. A baseline
    that never answered selects nothing, and the reason names the repair.
  - The judge is never sent an empty side. Where only the steered text has no
    answer, the pair is scored as the baseline preferred. Where the baseline
    has none, the pair is left out for every cell. A cell judged on no pairs
    has no value (an empty `objective` in `sweep.csv`) and cannot win.
  - A reasoning sweep writes `sweep-answers.json` beside `sweep.csv`: each
    cell's and the baseline's answered counts, and the cells left out. The
    columns of `sweep.csv` and the shape of `recommendations.json` are
    unchanged.
  - **A checkpointed sweep is never refused for this.** One parked before
    this change continues under the settings its finished cells ran with, so
    every cell is generated one way. Its earlier rows were still scored on
    whole replies, and the entry on grids scored before the answer rules,
    below, says what that means for promotion. It logs one warning and is
    stamped
    (`generationDriftAtContinuation`), every recommendation carries a sentence
    saying what the cells ran under, and an agent promoted from it is recorded
    at the level its cells' prompts actually carried. Where those prompts
    carried no thinking, the certificate says the agent does not think. A
    settings record that
    is damaged or cannot be reproduced does not stop the sweep either: it
    continues under the current settings, and the stamp says the grid is
    mixed and keeps the record it could not read.
  - The Mac's own sweep does not follow this rule yet. Sweep a study that
    reasons on the Python engine.
- **A replaced archive is compared with the record's own list of its files**
  (Python engine; fifth review, finding E4). When the archive at the path a
  record names was no longer the one recorded, and the engine had no account
  of its own for the run, the replacement set the baseline unexamined. The
  record's receipt has listed every file and its digest since 0.9.26, and the
  replacement is now held to that list on every path that can decide: a
  request for the evidence, the server command, the engine's own pass, and
  the reconcile of a split run, in any order and after a restart.
  - The same files with the same bytes, packed again: ready, with no note.
  - A changed or missing file: withheld, with the files named and the repair.
    Nothing is deleted or rewritten, and a successful study is never asked to
    run again.
  - More files than the list named: ready, with a note that names them
    (`gainedSinceRecorded`).
  - No list on the record, or a list that cannot be used: ready, with a note
    that says the replacement was not compared and why
    (`replacementNotCompared`, with `listUnusable` when a list is there).
  - A damaged list never stops the engine, and no name from one reaches a
    message unless it is a plain path inside the run.
  - An archive that cannot be read, for any reason, is no readable archive:
    the run is `unconfirmed` and its reference is kept. A corrupt compressed
    body used to end the request with an error and leave the engine retrying
    for good.
  - The notes are the run's history. Each names the archive it is about, both
    can stand on one record, and neither is lost when an archive is packed
    again or when a person accepts the run as it stands.
- **An import says what the record says about its evidence** (both clients;
  fifth review, finding E5). A record could say that the server's copy of a
  run no longer matched the imported archive, that the archive differs from
  an earlier verified one, that a person accepted the run as it stands, or
  that an archive it named before is gone. Neither client showed any of it.
  `steerlab run` and `steerlab runner evidence` now answer with
  `result.evidenceAdvisory`, print each sentence on stderr, and save it in
  the run's `remote-execution.json`. The app shows the same sentences with an
  import and keeps them in its import ledger. The note never stops or fails
  an import, lists are capped at 200 with the true count beside them, and
  text taken from a record is made safe to print. A job record that holds a
  name with half of a surrogate pair no longer fails the app's whole job
  list: the app reads the record and shows that character as `?`, as the
  Python client does.
- **Muse Glimmer 1.5: a readout's scores are not the model's logits**
  (recorded limit; fifth review, finding E6). This family applies a final
  transform to its output scores that the residual readout and the J-lens
  readout do not apply. The order of tokens is the same, and the scores and
  any probabilities computed from them are not. Read ranks on this family,
  not scores or probabilities. LoRA training and the lens norm path are not
  qualified on it.
- **A judge never compares an answer with a whole reply** (both engines;
  sixth review, finding F3). An older record of a study that reasons cannot
  always say where its answer is: a reply with no reasoning tag when no
  capability record says how the template opens the block, or an agent arm
  written before agents recorded their level. Such a record keeps its whole
  reply, and a paired judge could be shown that beside the other side's
  answer alone while the log said both were answers.
  - When either side of a pair is not settled, both sides are shown whole, as
    every release before this reading judged them. The pair's row says so
    (`sideReading: wholeOutput`, `unsettled`), and a warning with the counts,
    the reasons, and the repair is logged before any judge or coder is called.
  - The judging context and the report count what was read (`sideReadings`:
    pairs or records by reading, and the unresolved records by kind).
    `sideReading` is `answer`, `wholeOutput`, or the new value `mixed` when an
    evaluation's pairs were read both ways.
  - An evaluation saves the facts it read under at its first attempt
    (`readingFacts`), and a resume reads with them, so a capability record
    added between attempts cannot change what the remaining judges see
    (Python engine; the Mac has no evaluation resume). A partial evaluation
    from before this record is finished as before, with a warning.
- **A missing answer cannot pass an attention check** (both engines; sixth
  review, finding N2). A reply known to have no answer fails the check before
  the declared pattern runs. A pattern that matches empty text used to pass
  it. Records that did not reason are graded as before.
- **A sweep row from before the answer rules is held to them** (sixth review,
  findings F4, F5, and N1). A checkpoint or a finished sweep written by an
  engine that did not count answers carried none, and a cell that never
  answered could be selected and promoted.
  - A continued sweep reads those rows' answers from the development texts
    the sweep kept (`answersReadFromRetainedText`), and applies the rules a
    fresh sweep applies. A concept selected before the checkpoint is selected
    again from its rows, and no cell is generated again.
  - Where the kept texts cannot say (missing, capped, or not settled), the
    grid and the recommendation stay readable and are marked
    (`answersUnknown`, `answersUnknownNote`). The columns of `sweep.csv` and
    the existing keys of `recommendations.json` are unchanged.
  - Promotion from such a sweep is by hand on both clients; the next entry
    says how.
  - An agent promoted from a sweep the earlier engine finished is recorded
    at the level its cells' input carried, worked out from the run's own
    capability stamp, as a continued sweep records it. Where that cannot be
    worked out, the certificate says so and the agent takes the declared
    level.
  - A deferred sweep in which no pair needs a judge finishes with no
    selection and says why. It used to report that packets were waiting when
    none had been written.
  - A drift entry or a cell record of an unexpected shape never stops a
    continuation.
- **A grid scored before the answer rules is promoted only by hand** (both
  clients; seventh review, findings R1 and R4). Knowing that an earlier row
  answered does not say what earned its score: the earlier engine showed the
  judge whole replies and graded the battery on whole replies, so a cell
  could win on its reasoning alone, and a continued sweep compared such rows
  with rows scored on answers.
  - A sweep of a study that reasons, with any row or the baseline scored by
    an engine that did not read answers, is never promoted by the criterion.
    This covers a continued sweep and a sweep the earlier engine finished.
    Nothing is rescored, judged again, or generated again, and the grid and
    the recommendation stay readable.
  - A continued sweep marks every recommendation (`scoredBeforeAnswerRules`
    with the number of rows, and `scoredBeforeAnswerRulesNote`). Marker
    density, distinct-2, and word count read the whole output either way and
    keep their meaning.
  - The repair is the existing override, `--cell <layer>:<alpha> --reason
    "…"`, or sweeping again. The certificate of a promotion by hand says a
    person accepted a cell from such a grid. A promote that only returns an
    agent already minted is never refused.
  - The Mac now makes the same decision as the Python engine, from the sweep
    run's own files, and reads no text to make it. A sweep the Mac's own
    engine ran, a study that does not reason, and a sweep written wholly by
    this engine are promoted as before.
  - Where the level of a sweep the earlier engine finished was worked out
    from the model's name, with no capability stamp in the run, the
    certificate says it is an inference (`renderingReadFrom`).
- **A resumed evaluation keeps the pairs its first attempt admitted** (Python
  engine; seventh review, finding R2). The attention checks ran before a
  resume restored the facts its first attempt read under, so a capability
  record added between attempts, or an upgrade between attempts, could change
  which pairs were judged with nothing said.
  - A resume settles how it reads replies before any check runs. An
    evaluation that continues judging whole replies checks attention on whole
    replies, as the session that began it did. A fresh evaluation and an
    analysis keep the rule above: a missing answer fails the check.
  - An evaluation that declares exclusion rules saves the pairs it found
    eligible (`eligiblePairs`). Where a resume finds a different set, it says
    so with the counts before any judge is called, and the context and the
    report record it (`eligibleSampleChange`). Verdicts on pairs still
    eligible are reused, and no verdict is deleted. A partial evaluation from
    before this record continues with a line saying the samples cannot be
    compared.
- **A panel reads a turn as a study reads it** (seventh review, finding R3,
  which carries F1 and F2 of the sixth). A panel found the end of a seat's
  reasoning in the reply's text, and a study finds it in the sampled tokens.
  A reply that spelled `</think>` inside its reasoning had the rest of that
  reasoning passed to the next seat as its answer, and a real answer after
  such a reply was withheld. This reading has been in every release with
  reasoning panels.
  - A thinking seat's turn is now read from its sampled tokens by the
    study's own reader (Python engine, every thinking seat; the Mac, a seat
    with a reasoning budget). A Mac seat that thinks with no budget is still
    read from its text.
  - On a model that writes separate messages to itself and to the reader,
    the answer is the visible messages alone, for a study, a battery, a
    judge, a coder, an attention check, and a panel. A message the model
    wrote to itself after its answer is kept as reasoning and is never
    scored or passed on. The stored reply is unchanged.
  - A stored panel run is not read again. A panel in which a seat received
    another seat's reasoning needs a replay from that turn.

- **A derived direction gets its residual norms from the command line**
  (feature request of 20 December). A lens direction derived on a cluster
  could not be used until its record carried residual norms, and measuring
  them there needed the app, an interactive GPU session, or a site token
  handled by hand. Each direction also loaded the model to measure a table
  that does not depend on the direction.
  - **One table per measurement.** The measurement reads the model, the
    neutral corpus, the reading position, and the rendering, and nothing else
    about the vector. The Python engine now keeps the table once for each
    model, revision, corpus hash, convention, reading position, rendering, and
    engine, and stamps later records from it with no model load. A table is
    kept only for a full commit revision, and it is never rewritten.
  - **Norms at derive time.** `jlens derive --corpus <path>`
    (`neutralCorpusPath` on the route) stamps the new record from the stored
    table. Where no table exists the direction is derived as before, and the
    answer names the command that measures one. Derive never loads a model.
  - **A record says where its norms came from** (`normTable`: the table's
    file name and hashes, the run that measured it, and the dtype and device
    it was measured on). A record with no such block was measured for itself.
    Where two stored tables for one identity disagree, nothing is stamped and
    both are named.
  - **A scheduler job for the measurement** (managed operation
    `vector-norms`, both clients). It runs through the site's scheduler with
    no interactive session, pins the model revision to the vector record's
    own, and returns a bundle that is verified on import. When the job
    finishes, it keeps its table in the engine's store, after checking that
    the table describes the measurement the job made. A job that measured
    always publishes its vector: where the table could not be kept, the
    report says so and gives the repair.
  - **The existing route is catalogued** (`remote science-call vector-norms
    --action post-vectors-backfill-norms` on the Mac, `runner science-call`
    on the Python client). With a stored table it stamps as a quick
    controller job. Without one, on a controller with no GPU session, it
    names the scheduler job as the repair, and both clients show that
    refusal as a sentence.
  - **The revision is pinned.** A request that names no revision measures on
    the vector record's own, and the job's `config.json` records it. A
    request that contradicts the record is refused.
  - **Refusals name the commands.** Where `agent create`, attach, or the
    playground refuses a record without norms, the repair names derive with
    a corpus, the scheduler job, and the on-machine command, in the same
    words on both engines.
  - Nothing here has run on a GPU or a cluster yet.
- **A lens direction can be attached, swept, and promoted** (both engines).
  `experiment attach-artifact` refused a lens direction as an unknown method,
  so one could enter a study only as an agent made by hand.
  - A lens direction that carries residual norms now attaches as a pinned
    artifact, beside OptVec vectors and imported SAE features. The study pins
    both files by hash and records the lens, the token, the model revision,
    and the conventions (`jlensSource`), and the stored table its norms came
    from.
  - A record whose lens provenance is missing, or does not match its own
    identity, is refused, and the repair is to derive it again.
  - `validate` skips a lens concept and says why: it has no stimuli and no
    held-out set. Freeze adds an advisory naming the lens and token and
    saying whether a passing qualification of that lens on the model is
    recorded. Qualification is not a gate.
  - A study whose only steering inputs are lens directions freezes without
    `--force`, runs, and analyzes on the Python engine.
  - An agent promoted from a sweep and an agent made by hand from the same
    direction, layer, and strength inject the same vector.
  - The Mac opens, verifies, and lists a study that pins a lens direction.
    Running one on the Mac's own engine is refused, because directions do not
    transfer between engines.
- **The Mac keeps the generation length on an agent the Python engine
  promoted.** The Mac dropped `devMaxTokens` when it read such an agent, so
  it reported a study frozen by the Python engine with that agent as changed
  after freeze.

- **A sweep winner that is held back is not written as a condition**
  (pre-push review of 21 December, B1). The hold on a grid scored before the
  answer rules stopped promotion to an agent, but the sweep still wrote the
  winner into the draft as a runnable `<concept>-recommended` condition, so a
  study that used the condition directly froze and ran the held cell.
  - A sweep no longer writes a held winner into the draft. The
    recommendation, its scores, and its marks stay in the run for inspection,
    and the log names the ways forward. A promotion by hand that it prints
    names the held run, so the agent's record cites that sweep and carries its
    mark, and it is printed only where it would be accepted.
  - A held sweep removes nothing. Where an earlier sweep had written that
    condition, it stays, and the log, the sweep's result, and the freeze
    review name it and its run, so it is plain that the earlier choice is
    still the one a freeze would use.
  - Freeze refuses a draft that runs a held recommendation (gate
    `selectionEvidence`, both clients). The repair names three choices:
    declare the cell as your own condition, promote it by hand with a reason,
    or sweep again on this engine. `--force` skips the gate and records it.
    `verify` reports the same fact as an advisory.
  - Where the sweep's run is not in the workspace and its recommendation
    carries no mark, freeze proceeds with an advisory that the grid's scoring
    could not be checked.
  - The Mac app does not adopt a held winner from a server sweep into the
    local draft, and its panel says how many were held back, why, and which
    earlier condition stays.
  - A study already frozen is not changed, and a run is never refused. A
    draft that does not reason is never asked about its sweep's scoring.
  - Not covered: a sweep finished on an unreleased build between 19 and 21
    December.
- **The norms job and the norm tables are stricter** (same review, B2, H1,
  H3).
  - An output name that would collide with one of the run's own files
    (`config`, `norms-report`, or `residual-norm-table`, in any letter case)
    is refused before any model load or submission, with a safe name
    suggested. Before a job reports success, it reopens the new vector and
    reads back each run document.
  - One strict reader decides whether a stored table is usable. A table with
    the wrong depth, a norm that is zero or negative, or malformed fields is
    never used. A table written by a newer engine is left alone. A file
    another job is still writing is reported as in progress, with no advice to
    remove it.
  - A plan that will reuse a table names it, with its hash, depth, precision,
    and device. Where the request names another precision or device, the plan
    says so and names `remeasure`. A table shorter than the vector plans a
    measurement.
  - A queued job always completes. Its report records what the plan
    expected, what happened, and whether they differ.
  - A table hit on the backfill route needs no loaded model. After a forced
    remeasure, the result names a disagreeing stored table apart from the
    source of the published norms (`retainedTable`).
  - Full commits compare without regard to letter case. A record measured for
    itself names the commit it was measured on
    (`normBackfill.measurementRevision`). The Mac's own backfill does not
    record one.
- **Advisories say only what is known** (same review, H2, H4).
  - The lens advisory at freeze says a qualification can be cited only where
    a passing one is tied to the pinned lens file for the study's model and
    revision. A passing one that is not tied to the file is reported as such.
    The advisory reads the workspace it was asked about, and it adds that a
    lens qualification does not validate reading a token direction as a
    behavior.
  - Lens provenance is read alike on both engines. A token id that is not a
    whole number, and a record that states one fact twice with different
    values, are refused.
  - Where a vector's residual norms were measured on a different commit than
    the study or agent pins, attach, freeze, and the agent preview say so and
    name the way to measure on the study's own. Nothing is refused. The Mac
    says it at freeze and at the agent preview.

- **Promoting from a second sweep of a concept is no longer refused**
  (present since 0.9.0). A sweep writes its winner into the draft as
  `<concept>-recommended`. A second sweep of the same concept replaced the
  first sweep's condition, and promotion that named the second run (as the
  app's Create Agent does) was then refused as "changed since the source
  run", because the run's starting snapshot still held the first sweep's
  condition. A sweep now records the earlier condition it replaced
  (`replaced-conditions.json` in its run, with a hash of that condition), and
  the check sets aside exactly that condition, on both engines. The exception
  applies to sweep runs only. For a sweep judged afterwards, the record is in
  the judgment run, counts only when that judgment verifies, and is sealed by
  its completion marker. A malformed record is ignored. A person's edit after
  the sweep is still refused. A second sweep finished on an earlier engine
  has no such record and is still refused when promoted by name.
- **The Mac keeps the whole record of a sweep's choice** (pre-push review of
  `82b4b14d`, B1). The Python engine writes more into a recommended
  condition's `selection` than the Mac modelled: the answer counts, the judge,
  the judgment run, and the mark for a grid scored before the answer rules.
  The Mac dropped those keys whenever it read the draft.
  - A reasoning study frozen by the Python engine no longer reads as drifted
    on the Mac.
  - An unrelated Mac edit, such as `set-sampling`, no longer erases the mark
    that holds a recommendation back, or the judgment run that makes a judged
    winner valid. Before, a held cell could then freeze and run.
  - The keys are carried through reading, saving, adoption, and comparison
    with the engine's own number spelling, and a run's snapshot is written the
    same way. A selection the Mac replaces inherits none of them.
  - The hash that ties a Mac run to its study is unchanged. A Mac freeze also
    covers the carried keys, so a changed count or judgment run fails
    verification. A study with none of these keys hashes as before.
  - Limits: a study this build freezes on the Mac with these keys reads as
    changed on the 0.9.26 app. A draft an earlier Mac save already stripped is
    not repaired. The Mac still does not adopt a winner from a server sweep
    that was judged afterwards. The Python engine still refuses a Mac run
    made from a draft that the Python engine wrote and the Mac has never
    saved, as before.
- **A sweep changes only what it wrote** (same review, B2, H1).
  - Completing a judgment a second time changes nothing. It writes to the
    draft only where the draft still holds exactly what the judgment found the
    first time, which finishes an interrupted completion. A newer or edited
    condition is left alone, with a line in the log. A completed judgment
    folder is never written to.
  - Completing a judged sweep over an earlier sweep's condition no longer
    fails after the judgment is sealed. What it may replace is settled first.
  - A condition a person declared under the sweep's name is never
    overwritten, by the Python engine or by the Mac's own sweep. The sweep
    reports its winner and how to take it: declare the cell, or promote it.
    Promotion is offered only where it would be accepted.
  - The Mac's sweep writes its winners to the draft as it stands when the
    sweep ends, so an edit saved during the sweep is kept.
  - Limits: a repeated completion writes back a recommended condition that a
    person removed by hand. Where two sweeps are emitted for judging before
    either is judged, completing one makes the other's completion refuse.
- **A sweep judged afterwards can be promoted** (review of 20 December, R5).
  Promotion found only the sweep run's own entry, which says the concept is
  awaiting judgment. With no run named, and with `--sweep-run`, promotion now
  finds the judgment run that completed the sweep, verifies it as the draft's
  projection does, and promotes from its recommendation, on both engines. The
  agent's record names both runs.
  - A sweep not yet judged is refused before anything is written, with the
    command that completes it. A completion that does not verify is refused
    and never passed over.
  - A cell promoted by hand is still accepted, and its record says the
    judgment was unfinished or could not be used.
  - The freeze check and the check that a study is unchanged since its sweep
    read only a verified completion. A promotion by hand with no verified
    completion still reads the judgment run unverified when it decides whether
    to mark the record, on both engines.
- **Notes about what a study will run** (same review, N2, N3).
  - Where a sweep ends with no winner, or with a held one, and an earlier
    sweep's condition stays in the draft, the sweep and the freeze review say
    so and name the earlier run.
  - Promotion with no run named says when the run it used is not the
    concept's newest sweep, and why the newer one was not used. It prints the
    command for the newer one only where that would be accepted. Where the
    draft holds a recommended condition, a damaged newer run folder is passed
    over and does not stop the promotion. The app does not show this note.
  - The freeze review says when a draft has nothing to run, so a condition
    can be added first. The draft still freezes.
- **A norms job uses one copy of a stored table** (same review, N1). The
  vector's norms, the table exported into the run, and every reported hash
  come from the bytes that were inspected. Where the stored file changes
  while a job is using it, the job completes and its report says so. A number
  too large to be a norm is read as damage and no longer stops the plan.
- **An agent carries the vector its study pinned** (review of `5210357e`, P1).
  For a concept pinned to a vector artifact, promotion took the newest copy
  with the same recipe, and the recipe of a pinned concept does not say which
  vector it is. Two studies in one workspace that pinned one concept name to
  different vectors could each get the other's copy: the agent then named the
  first study's sweep and score and loaded the second study's direction. This
  was so in 0.9.26 as well.
  - A copy now counts only where it records the study's own pin, on both the
    tensor hash and the sidecar hash, on both engines. This is asked before
    the newest is taken and before a copy named with `--expect-artifact`.
    Naming another study's copy is refused, and the refusal gives both
    sources.
  - Among the copies that count, the one inside the sweep run the promotion
    rests on is used, then the newest. A pinned study that was extracted again
    after its sweep therefore gets the sweep's own copy, where it used to get
    the later one. Promoting such a study again can save a second agent, once;
    both inject the same direction.
  - A copy that records no source is used only where it is the only such
    copy, or is named, and its tensors and norms equal the pinned source's on
    disk. Otherwise promotion is refused, and extracting the study again
    writes a copy that records its source.
  - A concept that builds its own direction is promoted as before.
- **A recommendation does not outlive the recipe that earned it** (same
  review, P2). After a concept was attached again with another method, the
  sweep's recommended condition stayed in the draft. Promotion with no run
  named then saved an agent marked as chosen by the criterion, with the old
  score and the new vector, and the draft froze and ran.
  - One comparison, on both engines, asks whether the concept's recipe, and
    for a pinned concept its pinned source, is the one the sweep run recorded.
    Sampling, prompts, and other fields outside the recipe do not count.
  - A model revision is a name for the weights. A study swept on `main`, or
    on a shortened commit, and then pinned to the commit the sweep ran on has
    not changed: the vector the sweep kept records that commit and decides.
    Where no vector in the run can say, the answer is that it is not known.
    Two equal names no longer settle it on their own; see the entry on the
    commit a vector records, below.
  - Promotion by the criterion is refused where the recipe changed, by every
    route. The repair offers both choices: sweep again, or promote the cell by
    hand with a reason. Where the new vector has not been extracted yet, the
    repair says to extract first.
  - An agent promoted by hand after such a change carries none of the old
    sweep's scores. Its record still names the sweep and says the recipe
    changed since (`recipeChangedSinceSweep`).
  - Freeze refuses a recommended condition whose recipe changed, under the
    existing `selectionEvidence` gate, with the same two choices. `verify`
    says that freeze will, once for a condition that is also held. A forced
    freeze records the skipped gate.
  - Where the sweep's own record is not in the workspace, nothing is refused:
    promotion, `verify`, and the freeze review each say once that the check
    could not be made. A draft whose sweep folder was never brought into the
    workspace now gets that note where it got none.
  - Limits: a judgment completed, or an inline sweep finished, after the
    concept was attached again still writes its recommendation into the
    draft. Promotion and freeze then refuse it.
- **An awaiting sweep has one accepted judgment** (same review, P3). Two
  completions of one sweep running at the same moment with different answers
  could both succeed, and the draft and the readers then disagreed about the
  winner.
  - A completion now holds a claim on the sweep from its check for an earlier
    judgment until the draft is written. The command line and the HTTP route
    share it. The claim is a small file under the workspace's `.steerlab`
    folder, never in a run folder, and it rests on exclusive file creation,
    not on an advisory lock.
  - A second completion waits up to 60 seconds. The same answers converge on
    the accepted judgment. Different answers are refused, naming the judgment
    that stands and when it was made. The route answers 409, with the
    accepted run in the body.
  - **Changed:** repeating a completion with different answers is refused
    even when the first finished long before. The second set of answers was
    ignored without a word until now.
  - A writer that stopped holds nobody up: on the same machine its claim ends
    with its process, and otherwise after 15 minutes.
  - A judgments file that holds a single row is read as that row. It was
    refused as an empty wrapper, so the command the refusal prints failed for
    a sweep with one packet and one judge.
  - On the Mac, an error while judging or completing reloads the list of
    sweeps awaiting judgment, so a sweep the server did complete no longer
    offers Judge and the judge is not paid twice. A refusal for an accepted
    judgment names it. The completion request waits five minutes, where the
    default gave up just before the server answered.
  - Limits: an engine from before this change takes no claim. A wait that
    ends exits 65, not 13. A workspace that already holds two completed
    judgments of one sweep is read by the rule for disagreeing judgments,
    below.
    On the Mac, a completion whose answer was lost still reads as a failure,
    though the sweep is no longer offered.
- **A resumed judged sweep keeps one baseline** (seventh review, R6). A sweep
  scored by a judge compares every cell with the baseline's replies. After a
  pause, the baseline was generated again for the cells that remained, so one
  ranking could mix scores made against two baselines.
  - The resumed sweep now scores the remaining cells against the baseline
    replies, answers, and capability result recorded before the pause, and
    generates no second baseline. A checkpoint written by 0.9.26 is recovered
    from its generation log and its baseline row.
  - Where the recorded baseline cannot be recovered, the sweep still finishes
    and selects. Each affected recommendation and the run's notes say that the
    cells before and after the resume were scored against separately
    generated baselines, with the count on each side
    (`baselineRegeneratedAtResume`).
  - A sweep that an earlier build already resumed once has cells scored
    against a baseline that build did not record. Where the run folder shows
    it, the recommendation carries the same mark with the number of such
    cells that is known, and says when that number is a lower bound.
  - An agent promoted from a marked recommendation carries the mark on its
    record, on both engines, and the promotion says so.
  - A sweep that never pauses writes what it wrote before. The Mac's sweep
    cannot resume and is unchanged.
  - Limits: the freeze review does not show the mark. An earlier build's
    resume whose two baselines gave the same row statistics leaves no sign;
    the resume log then says only that such cells may have used another
    baseline.
- **`steerlab experiment pin-revision` sets the revision it is given.** The
  Python client's verb did nothing when the draft already named a revision,
  and exited 0. Freeze prints that verb as the repair for a study on `main`,
  and the J-lens readout prints it for a lens fitted on another commit, so
  neither repair worked. This was so in 0.9.26 as well.
  - The verb now replaces the revision a draft names, `""` clears the pin,
    and the answer says what the revision was (`previousModelRevision`). A
    branch or tag is still accepted, and the answer says freeze refuses it.
  - **Changed:** a frozen study is refused (`statusImmutable`). The verb
    exited 0 and changed nothing.
  - For a study that names a branch, freeze's repair no longer offers
    validating on a runner. A runner pins the commit it resolved only into a
    study that names none, and never replaces one the researcher chose.
  - The engine's own pin at a model load is unchanged: it fills an empty pin
    and replaces none.
- **`steerlab-cli experiment pin-revision` is new.** The Mac command line had
  no verb that changed the model revision of a draft; only `create
  --revision` and the app's Model Revision row set one. Two of its printed
  repairs therefore could not be run. The J-lens readout's refusal for a lens
  fitted on another commit printed `steerlab-cli experiment pin-revision`,
  which answered `unknownVerb`. Freeze's `revision` gate printed `create with
  --revision`, and `create` refuses a study that already exists. Both were so
  in 0.9.26.
  - `steerlab-cli experiment pin-revision <name> <revision>` replaces the
    revision a draft names, and `""` clears the pin. It prints the same
    sentence and the same result keys as the Python client's verb
    (`modelRevision`, `previousModelRevision`). A branch or tag is accepted,
    and the answer says freeze refuses it. A frozen study is refused
    (`statusImmutable`).
  - **Changed wording:** the Mac's freeze refusal for an unpinned study now
    ends `steerlab-cli experiment pin-revision <name> <commit>, load the
    model once, or freeze --force`. For a study that names a branch or tag it
    names the same verb with the full commit id "in place of" the name.
  - The engine prints `pin-revision` as the Mac's spelling of that repair as
    well, in place of `experiment create … --revision`. A Mac command line
    from before this change answers `unknownVerb` to it.
  - On every command line, the repair for a study that names a branch no
    longer offers loading the model or validating, neither of which replaces
    a revision the study names.
  - A study that pins a commit, with a local judge that pins a branch, fails
    the same gate. Its repair told the researcher to pin the study's revision
    (Python) or named no command (Mac). It now names the judge's own pin,
    `experiment pin-rubric <name> <rubric-file> --judge-pin <judge>=<commit>`,
    and a study with both on a branch gets one step for each.
  - `steerlab-server experiment pin-revision` answered the verb roster. It
    now answers `macAuthorityVerb` with both clients' spellings, like the
    other authoring verbs. The engine executes and does not author.
  - Limit: evidence made at the earlier revision does not carry over, so
    validate and extract again after changing it.
- **A vector records the commit its model was read from** (review of
  `e69ed1e2`, B1). A draft may name a branch, a tag, or a shortened commit.
  The vector a sweep kept then recorded that name, and the comparison between
  a sweep and a later extraction treated equal names as one model. After the
  branch moved, promotion saved an agent with the old sweep's scores and a
  direction extracted from the new weights, marked as chosen by the criterion,
  and the study froze and ran. This was so in 0.9.26 as well.
  - A vector's sidecar now carries `resolvedRevision`, the commit the load
    actually read, beside the `revision` the study named, on both engines.
    `resolvedTokenizerRevision` is written only where the tokenizer came from
    another commit. Neither enters any identity or hash, and `revision` keeps
    its meaning. A vector written before this change records neither and
    reads as not recorded.
  - A branch, a tag, or a shortened commit is now settled only by the commits
    the two vectors record. Both recorded and equal is the same model. Both
    recorded and different is a changed recipe: promotion by the criterion and
    freeze refuse, and the refusal names both commits, as in
    `revision (now: main at b2b2…, in the sweep: main at a1a1…)`. Either one
    not recorded is not known, and says so. A study that pins a full commit
    throughout is compared as before, with no file read.
  - The refusal for a moved branch offers, first, the repair that keeps the
    finished sweep: `experiment pin-revision <name> <commit>` with the whole
    commit the sweep ran on, then promoting without naming the sweep run. It
    is offered on a draft where the revision is the only difference and the
    pin would settle it. Sweeping again and promoting a cell by hand remain.
    Freeze's refusal for such a condition offers the same pin.
  - **Changed:** a promoted agent carries the vector its sweep scored, for
    every extraction method. It used to take the newest extraction of the same
    recipe. A copy named with `--expect-artifact` is accepted where its
    tensors and residual norms equal the sweep's own, whatever its labels.
    Promoting again after a later extraction can therefore save a second
    agent, once.
  - Where the sweep run holds no readable vector, promotion takes the newest
    copy as before and says that the scored vector could not be checked.
  - **Changed:** where promotion takes a copy that is not the sweep's own (the
    sweep's vector came from the other engine, or cannot prove its recipe),
    the two are compared by their tensors and residual norms. Equal says
    nothing. Different is a changed recipe, so a sweep made on the Mac is no
    longer promoted by the criterion onto a vector the Python engine extracted
    later, or the reverse. Where they cannot be compared, promotion says so
    and names the copy.
  - Where `verify` and the freeze review cannot tell whether a recipe changed,
    they say what would settle it: bringing the sweep's results into `runs/`
    only where the run or its vector is missing, and sweeping again where the
    vector was written before commits were recorded.
  - An empty revision pin is filled with the commit the load read, where the
    load can say, in place of whatever the branch names a moment later. A
    revision the study names is never replaced. The app's Concept Builder
    still fills an empty pin from the cache's current head.
  - Shards of one run that read two snapshots and built the same tensors still
    merge. The merged vector then records no commit.
  - Limits: a sweep made before this change on a named revision gets the
    "not known" note at promotion, and `verify` and the freeze review say that
    its vector was written before commits were recorded. A move is seen only
    once a later vector exists, or at a resume (below); nothing compares a
    vector's commit with the model at injection. Shards of a draft run that
    read two snapshots leave no mark when their tensors agree. OptVec, J-lens,
    Gemma Scope, and imported artifacts do not record the commit.
- **A resumed sweep checks what its earlier rows were scored on** (same
  review, B2). A draft's development prompts and capability battery are not
  pinned until freeze. A sweep paused, had its battery edited, and resumed
  compared the earlier cells and the reused baseline, scored on one battery,
  with later cells scored on another, and picked a winner with no mark. Part
  of this came with the baseline reuse added on 21 December.
  - Every sweep now records the path and SHA-256 of both files when it starts,
    and the commit its model was loaded from, where the load can say
    (`sweepInputs` in the run's notes, and `batteryHash` on the baseline's
    journal line).
  - A resume compares them with its own before it reuses any score. Where
    they match, nothing changes.
  - Where one differs, the job still completes and keeps every row. The run
    is marked `inputsChangedAtResume` with what changed, the value before and
    after, and the cells scored on each side. No concept gets a winner,
    nothing is written into the draft, and no judging packets are issued.
    Promotion by the criterion is refused on both engines. The repair offers
    restoring the original and sweeping again, or promoting a cell by hand
    with a reason; an agent promoted by hand carries the mark.
  - The same route covers a model whose branch, tag, or shortened commit came
    to name another commit during the pause. The repair then names
    `experiment pin-revision` with the commit the sweep began on.
  - A hash the study itself pins still refuses a mismatch before anything
    runs (`sweepInputDrift`), as before.
  - A checkpoint from an earlier build records none of this. Its resume
    proceeds and selects, and each recommendation says that the inputs behind
    its earlier rows were not recorded (`inputsNotRecordedBeforeResume`). A
    study that pins a full commit gets no such note for its model.
  - Limits: choice-prompt files and marker rubrics edited during a pause are
    not checked. A battery edited after a sweep finishes and before freeze is
    not covered here. The mark covers the whole run, so a concept selected
    before the pause loses its winner as well.
- **A judged sweep resumed without its judge credential can be completed**
  (same review, B3). A sweep that scored some cells with an inline judge and
  then resumed with no credential switched to judging afterwards. It issued
  packets only for the cells not yet scored, and completion then refused for
  want of judgments for the cells scored before the pause, which no packet
  covered. This was so in 0.9.26 as well.
  - A sweep that parks now records which judges and rubric scored its rows.
    On a resume without a credential, a cell scored before the pause keeps its
    score where that record matches the pinned panel; otherwise its packets
    are built again from its saved replies; and where neither is possible the
    concept gets no packets and says which cells and why, before anyone is
    asked to judge.
  - Completing such a sweep gives the winner a sweep that never paused gives.
    A missing score is never counted as a tie, and completion still writes
    nothing until every concept has an answer.
  - A concept selected before the pause is written into the draft when the
    judging completes, with the rest. Writing it earlier changed the draft the
    packets were issued for, and completion refused them. The Mac follows the
    same rule: opening such a run in Optimizations changes nothing in the
    draft until a judgment is accepted, and says so.
  - Where nothing is left to judge after the resume, the winner is chosen at
    once.
  - Limits: a resume without a credential still stops at its start for a
    study whose control is applied to the top cells (`applyTo: topK`); the
    checkpoint is kept. `sweep.csv` keeps the inline score of a cell that was
    judged again. A checkpoint from an earlier build recorded no panel, so its
    inline cells are judged a second time.
- **Two accepted judgments that disagree are used by nothing automatically**
  (same review, B4). The claim that serializes completions lapses after 15
  minutes, so a writer stalled for longer can still publish beside the one
  that took over. Readers then took the first judgment in name order while
  the draft could name the other.
  - Every reader of what a sweep's judgments decided now uses one rule, on
    both engines.
    One judgment reads as before. Several that agree on every concept count as
    the earliest, and promotion and completion say so. Several that disagree
    are used by nothing: promotion by the criterion and freeze refuse, name
    each judgment run and what it found, and list the choices, which are
    promoting a cell by hand with a reason, declaring the cell as your own
    condition, or sweeping again. Every judgment folder is kept as it is.
  - An agent promoted by hand from such a sweep records the conflict and cites
    no score. A draft run of a study with such a condition goes ahead and says
    so. A second completion that finds a disagreement leaves the draft alone
    and says so, and a retry adds no third judgment.
  - The route the app promotes through now sends a refusal's choices with its
    reason. It sent the reason alone.
  - Limits: how a judgment is published is unchanged, so the narrow window
    remains and is now detected, not closed. An agent promoted by the
    criterion before the second judgment appeared keeps its scores. A frozen
    study is never decided again. A disagreement on one concept holds back
    every concept those judgments decided, the ones they agree on included.
    A concept the sweep decided itself before a pause, in a sweep later handed
    over to judging, does not rest on the judgments: it stays usable, and
    promotion says that the sweep has a conflict.
- **`experiment promote` checks or refuses every expectation** (same review,
  N1). On the engine's command line, `--expect-artifact`,
  `--expect-artifact-hash`, and `--expect-epoch` without `--sweep-run` were
  ignored and the agent was made. Each is now a usage refusal (exit 64) that
  prints the command with `--sweep-run`, as `--expect-cell` already was. A
  flag typed last with no value after it is refused as well.

- **A resumed sweep steers with the vectors its run kept** (review of
  `4ea86c11`, R1). A sweep on the Python engine extracted its vectors again on
  every attempt and kept only the first, so a cell scored after a pause could
  be steered by a direction the run folder did not hold: another one wherever a
  concept's examples had been edited during the pause, or the precision had
  been left open and resolved differently. Promotion then credited that cell's
  score to the vector the run kept.
  - A resume now loads the kept vector and the residual norms stored with it,
    which are all a cell's injection is built from, and extracts nothing. An
    ordinary resume is faster by the extraction.
  - Where a kept vector cannot be used (it is damaged, or the model now loaded
    has another shape), the concept is extracted again and compared with the
    kept one. A difference above 2% in what any layer injects, or a kept
    vector that nothing can be compared with once cells are scored, marks that
    concept `inputsChangedAtResume`: the job finishes, every row is kept, and
    the concept has no winner.
  - A sweep also records the precision it ran in and its tokenizer's commit,
    and a resume compares both. A study that pins its precision cannot differ.
  - Limit: a sweep that an earlier build already resumed once may have used a
    direction that was not recorded; a later resume cannot tell.
- **A sweep is held to the files its cells are scored by** (R2). The record of
  what a sweep was scored on now holds, for each concept, the marker file and,
  for a `logprobShift` sweep, the choice prompts.
  - At a resume, a file that decides the selection and changed during the
    pause marks its own concept where that concept has cells on both sides of
    the change: no winner for that concept, and the others keep theirs. A
    concept first scored after the resume is held to the file that scored it.
    A concept whose winner was chosen before the pause keeps it, and the edit
    is found at promotion and freeze, as it is after the sweep's end. A
    changed development file, battery, model, tokenizer, or precision still
    marks the whole sweep.
  - After the sweep, if the development prompts, the capability battery, or a
    file that decides the objective changes, promotion by the criterion and
    freeze refuse, and `verify` says so first. Before this, freeze pinned the
    edited file beside the winner of the earlier one. Each refusal names the
    file and its hash then and now, and offers three ways on: restore the
    original, sweep again, or make the choice your own. An agent promoted by
    hand carries none of the old scores and records why
    (`inputsChangedSinceSweep`).
  - A marker file is held only for a sweep that selects by marker density. An
    edit to it cannot change the winner of a judged sweep.
  - A sweep of an earlier build records its development prompts and not its
    battery. Its development prompts are checked; nothing is refused for the
    battery, and no note is added for it.
  - The Mac's sweep now records these files too, from the bytes it scores
    with, read once before the grid.
  - Where putting the original bytes back is not enough (the study names
    other choice prompts than its sweep did, or pins a hash), the printed
    repair also names the original file in the study again.
  - Limits: where another sweep finds no winner, the earlier condition stays
    and freeze still refuses it until the file is restored or the strength is
    declared. On a judged or `logprobShift` sweep, a marker file edited during
    a pause leaves mixed marker densities in `sweep.csv`; the journal records
    both hashes. A draft whose objective was changed after its sweep is held
    by the objective it has now. The call that writes the Mac sweep's record
    needs a model and is not exercised by a test.
- **A difference between two vectors outranks an unknown commit** (R3). Where
  a promotion cannot use the sweep's own vector and takes another copy, the
  copy's numbers are now compared with the scored ones even when the model
  commit is not recorded. A copy with other numbers is refused by the
  criterion, and by hand carries none of the old scores. Equal numbers keep
  the existing note that the commit is not known.
- **A sweep that read its model and tokenizer at two commits is not taken for
  the study's** (R4). A branch that moves during one load leaves the model at
  one commit and the tokenizer at another, and the sweep's vector records
  both. That record is now read whatever the study pins: promotion by the
  criterion and freeze refuse, name both commits, and offer another sweep at
  one commit. Limit: the load itself can still be split; it is caught
  afterwards.
- **`experiment promote` refuses a flag given two different values**, on both
  engines, in place of using the first. The same value twice is one value.

## [0.9.26] — 2026-12-10

- **`optvec-interpret` can sample several generations per prompt**
  (public issue #24). The
  generations stage decoded greedily and nothing else: one generation per
  prompt and dose, and a config that refused a temperature. One greedy
  decode cannot tell an answer that moved from a near-tie that tipped.
  - Two optional config fields, also asked by `science interview
    optvec-interpret`: `temperature` (default 0, greedy, as before) and
    `samplesPerPrompt` (default 1). With a temperature above 0, each prompt
    gets that many generations at every dose, the unsteered one included.
  - Each sampled record carries `sampleIndex`, `seed`, and
    `seedPolicy: "derivedSHA256"`. A seed is derived as a measured study
    derives one, from the interpretation's identity, the dose, the prompt
    ID, and the sample index, so the same request gives the same records
    again on the same build. The stage summary in `interpret.json` records
    the identity and what it was computed from: the model and its revision,
    the vector's bytes, its layer and strength, the prompt rendering, the
    temperature, and the config's `seed`. The sample count, the doses, and
    the token cap are not in it. Asking for more samples or another dose
    leaves the records already drawn as they were, and under another token
    cap each record keeps its seed. Change `seed` to draw another set.
  - The doses draw separate streams, as a study's conditions do. Compare
    doses as rates over a prompt's samples, not sample against sample.
  - Sampling uses the checkpoint's own top-p and top-k, as a measured study
    does, and each record states them. There is no `topP` or `topK`
    setting: measured studies have none either.
  - `samplesPerPrompt` above 1 at temperature 0 is refused when the request
    is validated, before anything is queued: every sample would be the same
    response. So are two `alphaMultiples` that name one condition when
    sampling (`1` twice, or two values that print alike), which would draw
    the same samples twice. A temperature set with no probe prompts samples
    nothing, and the run says so.
  - A config without the two fields writes the generation records it always
    wrote, key for key, and a request drafted with the fields left blank is
    the request it was before. `interpret.json` now states `temperature`
    and `samplesPerPrompt` in its `config` block for every run, and so does
    a plan's `effectiveConfig`. When
    sampling, the summary's count of prompts whose transcript changed is
    null, with a note: two draws differ whether or not the vector did
    anything. The self-explanation stage is read greedily either way.
  - An engine from before this change refuses a config that names either
    field, as an unknown key.

- **Shards that ran under different environments are merged only when you
  accept the difference.** A run split into shards gives each shard a
  consecutive slice of the run's records, and the records are in condition
  order. So when two shards ran under different software or hardware, the
  difference falls on whatever is compared across them: two conditions
  where the boundary lies between conditions, two parts of one condition
  where it lies inside one. Until now a study's shards that differed in Python, torch,
  transformers, the platform, or the card were refused outright, with a
  message about nondeterminism and no way forward, while shards that differed
  in the engine build or another library were merged with a line in the
  methods, and a panel's shards were merged whatever they differed in.
  - One rule now, for study runs and panels alike. When the shards did not
    all run under one environment, the merge waits. The split run's job
    stops and says what differs, which shards ran under what, and which
    conditions each shard ran. Every shard is kept. Nothing is merged
    until you accept the difference.
  - What is compared is everything a shard records about where it ran: the
    engine build, the platform, Python, every library version, CUDA, the
    card the model ran on, and the cards the shard could see. A shard that
    does not record what another does counts as a difference. One
    difference is recorded without asking: the operating system's build
    string, which two nodes of one cluster can differ in.
  - `substrate.json` now names the card the model ran on. Its `gpu` field
    was the name of CUDA device 0 whenever the process could see a card, so
    a model placed on device 1 was stamped with another card's name, and a
    model on the CPU of a machine with a card was stamped as having run on
    the card. `gpu` is now the name of each card the model's weights are on
    (several names, separated by commas, for a model spread over cards), and
    `null` when they are on none. A new field, `visibleGPUs`, lists every
    card the process could see. This holds for every run the Python engine
    makes, split or not; a model on device 0 of a one-card job is stamped as
    it always was.
  - A panel run now writes `substrate.json`, as a study run does, so a
    panel's shards are held to one CUDA, one set of loaded libraries, and
    one set of visible cards too. A panel's file says where the run was
    made and nothing about a model: its seats may name different models and
    sample by their own settings, which every turn's record carries. So its
    `gpu` is `null`, and `visibleGPUs` is all it states about cards.
  - What the merge can refuse over the shards' own files, it refuses before
    it asks. Shards whose shared files differ (their vectors, for one) are
    refused outright, as they were, and so is a study whose pinned taxonomy
    changed, and a panel transcript that two shards wrote differently: you
    are not asked to accept a difference and then refused over one of
    those.
  - A shared file that one shard lacks is refused whichever shard lacks it.
    The check read the first shard's files, so a file only a later shard
    held was never looked for: a run whose first shard had lost a vector's
    weights was merged and marked complete with the vector's description
    and no weights. What a file system or a stopped rewrite leaves behind (a
    dotfile, a `.tmp`) is not a shared file, and is neither compared nor
    copied.
  - `advisories.txt` is merged line by line, whatever the environment. An
    advisory is a note to the reader, and shards write different ones for
    sound reasons (a shard's advisory that its libraries are not the lock's
    names the installed versions; one shard alone may find something to
    note). The merged file keeps each distinct line any shard wrote, and
    marks a line that not every shard wrote with whose it is
    (`[shard 1 only]`). Shards under one environment whose advisories
    differed were refused before, and an advisory only a later shard wrote
    was dropped.
  - A split run made with the memory diagnostic on
    (`STEERLAB_MEMORY_DIAGNOSTIC`) can be merged. Each shard writes its own
    `memory-diagnostic.jsonl`, and the merge took it for a shared file and
    refused every such run. The file is a shard's own: it stays in the
    shard's partial, and the merged run carries none.
  - **A split run keeps its J-lens trace.** Each shard of a study with a
    J-lens readout writes its observations to `jlens-readout.jsonl`, and
    every traced response's record points at that file. The merge copied
    the records and left the observations in the shard partials, so a
    merged run was marked complete without them. The merged run now holds
    every shard's rows, byte for byte, in shard order, and its evidence
    bundle carries them. Before it merges, each shard's trace is held to
    that shard's traced responses: one row for each, and no other. A merge
    that was interrupted is given its trace when it is finished. A run that
    an earlier release merged and marked complete is not changed: its
    observations are in its shard partials, where those were kept.
  - One limit. A shard records where it ran when it starts. A shard that
    stopped at its time limit and continued in another job, under another
    card or library, still records only the first, and the merge cannot see
    that difference. And a panel shard started by an earlier release wrote
    no `substrate.json`: a panel whose shards all began before this release
    is merged as it was, whatever cards they ran on.
  - Accepting is a request on the split run's job, and each client has it:
    the job's action in the app's Server Jobs list,
    `steerlab-cli remote merge <job-id> --accept-mixed-environment`,
    `steerlab runner merge <job-id> --accept-mixed-environment --runner <url>`,
    and `steerlab-server jobs merge <job-id> --accept-mixed-environment` on
    the engine itself. Each command without the flag shows what would be
    accepted and changes nothing (state `needsApproval`, exit code `11`).
    The engine then merges the kept shards. Nothing is run again.
  - An acceptance is for the values you were shown. The held record names
    what it shows (which shards state what, and which conditions each shard
    ran) in `mergeHeld.review`, and the acceptance records that name. If the
    shards show something else when the merge runs (a shard ran again on
    another card, or two shards' cards changed places), the merge is held
    again, even though the same kind of thing differs. The app sends the
    `review` its sheet showed, so the engine refuses an acceptance of
    something the merge no longer waits on.
  - On the command lines, showing and accepting are two commands, and the
    accept command each one prints names the review it showed
    (`--accept-mixed-environment --review <review>`). Run later, it accepts
    that and nothing else: when the merge has come to wait on something
    else, nothing is accepted (`mergeReviewChanged`, state `needsApproval`,
    exit code `11`), and the answer says what it waits on now and prints
    the command for that. The sentence a held job stops with names its
    review in each command too. `--accept-mixed-environment` with no
    `--review` still accepts what the job's record holds when the command
    runs. `--review` without that flag, given twice, or with something that
    is not a review's name is a usage error (exit code `64`), answered
    before anything is asked of the engine.
  - An accepted merge is recorded for good. The merged run's `config.json`
    carries `notes.shardEnvironment`: what differed, which conditions each
    shard ran, and when the difference was accepted. The exported methods
    and the results page carry a "Mixed environment" line that says the
    same, and that a comparison setting one shard's records against
    another's carries the difference. The merged
    run's `substrate.json` no longer copies one shard's: each field the
    shards differ in is `null`, and `mixed` lists which shards ran under
    what.
  - Not changed: shards that ran different things are refused, and no
    acceptance merges them. That is a shard whose `substrate.json` names
    another model, revision, precision, device kind, engine, or sampling
    setting, and every difference the merge already refused in the shards'
    stamps.
  - A merge this release holds is one an earlier release would have refused
    or merged without asking. Runs already merged are not changed and read
    as they did.
  - The engine's job record carries what a held merge waits on, in
    `result.mergeHeld`, and the job's status read carries it as `mergeHeld`.
    The request is `POST /api/jobs/{id}/merge` with
    `{"acceptMixedEnvironment": true}`; a request without that is refused.
    It may carry `"review"`, the held record's own, and is then refused
    (409, `mergeAcceptRefused`) when the merge waits on something else.

- **The Python engine on this Mac is updated with the app.** After an update,
  the app's own engine stayed on the earlier version until you opened its
  setup and chose Refresh Engine, and then Reinstall Packages when the new
  version pinned different packages. Now the first launch of the new version
  copies its engine out of the app and keeps the installed packages. Nothing
  is downloaded for that, and the update notice says what was done.
  - **One approval covers the packages.** When the new version pins different
    packages, the ones that changed are a download of up to about 2 GB. The
    Install Update sheet says so before anything is fetched, and so does
    `install update-plan`, as one of the steps the plan's digest binds
    (`steerlab-cli-update-plan/2`). Installing the update records that
    approval for the new version, and its first launch reinstalls the
    packages without asking again. The approval is used at that launch or
    not at all: no later launch downloads anything unasked. With no approval
    to use (the app was replaced by hand, the update was installed by 0.9.25
    or earlier, the engine was running, or the download failed), nothing
    more is downloaded: the notice offers the engine setup, where Reinstall
    Packages states its download and waits for you to confirm, as before.
  - **A running engine is left running.** Its files cannot be replaced under
    it, so the notice says it still runs the earlier version. It is brought
    to the new version when it next starts: Restart Engine… in its setup
    stops it, copies the new version's engine, and starts it. Its packages
    are kept, and a reinstall is then offered if the new version pins
    different ones. An engine counts as running when it answers, or when a
    process started from its own Python by that Python's full path is alive
    (which is how the setup starts it), so one that is still loading is not
    replaced either. A process started another way, such as `python` typed
    in a shell with the environment activated, is not seen. Refresh Engine
    and Reinstall Packages refuse on the same test; before, they asked only
    whether it answered. When nothing answers and such a process is still
    alive (a model download the engine started can outlive it), there is
    nothing for Restart Engine to stop: the setup and the notice after the
    update say a process is still running, and that the engine is brought
    to the new version once that process has ended. The setup adds that an
    engine started before then runs the earlier version.
  - **Only an engine SteerLab copied is replaced on its own.** A release
    stamps every engine it copies. An engine folder with no stamp keeps its
    advisory and the Refresh Engine button, as before; the Install Update
    sheet does not promise to update it, no package download is approved
    for it, and the notice after the update says it was left as it is. An
    engine folder whose `Server` is a link to another folder is never
    replaced, stamped or not, and Refresh Engine is not offered for it: it
    starts as it did before, running the code the link points to, and the
    setup and the notice say so.
  - **The same refresh is a step of Set Up.** An engine that another build
    copied, and that is not running, is refreshed as the first step of the
    setup's plan. It was an advisory and a button. Refresh Engine is still
    there.
  - **The first update to do this is the one after 0.9.26.** Moving from
    0.9.25 to 0.9.26, the new version's first launch refreshes the engine;
    if 0.9.26 pinned different packages, their reinstall would be offered,
    since the 0.9.25 sheet could not record an approval.
- **A code checkout is looked at before the update notice mentions it.** With
  a SteerLab code checkout beside the app, the engine runs from the checkout,
  and the first launch after an update said the checkout "still holds the
  earlier version" without reading it. A checkout already at the release was
  told to move. SteerLab now reads the commit the checkout is at, from its
  `.git` files and without running `git`, and compares it with the commit the
  app was built from. A checkout at that commit is not mentioned. One that
  differs gets one line saying both commits, and the two commands stand on
  their own lines with a Copy button; they were inside a sentence of small
  text. A checkout whose commit cannot be read is said to be unreadable, not
  called a match or a difference. SteerLab still never changes a checkout.
- **A steering layer the vector does not have is refused.** Validating
  and freezing a study already refused an agent whose steering injection
  names a layer its vector does not have. The run itself did not: both
  engines moved the layer to the vector's last one (or its first, for a
  negative layer) and ran, and the results read as steered at a layer nobody
  declared. That could be reached where nothing checks the agent against
  the vector first, for example a saved agent used in a Playground turn on
  the Python engine, or a capability battery read for an agent. Both
  engines now refuse there with one sentence,
  which names the agent, the layer, and the layers the vector has, and says
  how to repair it. A run of an agent whose layers are in range is
  unchanged, and the band around a layer is still cut at the vector's ends.
  - **The same for a condition that steers without an agent.** A study
    condition can set a direction and layer on a slot of its own. Neither
    validating nor freezing checked that layer against the vector, and the
    two engines did different things with one the vector does not have. The
    Python engine moved it to the nearest end and ran. The Mac engine left
    it where it was declared: a band that still overlapped the vector
    steered only the overlap, and one that did not ended the app or the
    command with a crash. On a 12-layer vector, layer 12 with a band of 3
    steered layers 10 and 11 on the Python engine and layer 11 alone on the
    Mac. Both now refuse with one sentence, which names the condition, the
    concept, the layer, and the layers the vector has. An ablating slot
    covers every layer and is not affected.
  - **When the refusal comes, and what it stops.** A study's agents are
    checked against their vectors when a run is submitted and again when it
    starts, on both engines, and were before this change. So a study with
    such an agent is ordinarily refused before anything is measured. The
    refusal inside the run stands behind that check, and a study's run
    stops at it on both engines. The Python engine used to treat it as it
    treats an agent it cannot load: an error recorded for that agent's
    condition, the conditions after it measured, and the run finished.
  - **A condition's slot is checked before the run, in three places.** With
    the run's own refusal alone, such a slot would be met when the run
    reached its condition, after the conditions before it had been
    measured.
    - *When the run starts.* Once the run has its vectors, and before it
      measures anything, every condition's slot is compared with the vector
      it will steer with, on both engines. This check is exact and always
      runs. A run that was started before this change with such a slot, and
      is continued after it, is refused when it is continued, whether or
      not the condition had been finished at the moved layer.
    - *When a study is validated, frozen, submitted, or started.* Where the
      vector's layers are known before the run, validating a draft names
      the slot, so freezing refuses it. A study frozen before this change
      still validates, with a `refusedWhenRun` advisory, and is refused
      when its run is submitted and when it starts, before the queue and
      before the model loads. The layers are known in two cases. A concept
      pinned to a vector file has that file's layers. A concept the run
      derives again has the model's depth, when the vectors the workspace
      already holds for that model and revision agree on one. With no such
      vectors, with vectors that disagree, or for a reader-derived concept
      (whose vector stops at its reader's layer), nothing is said here and
      the check at run start decides. A study with agent arms runs its
      baseline and its agents only, so the conditions it carries are not
      checked. The refusal says where the layers were read from: the pinned
      vector file, or the workspace's vectors for the model. On an engine
      that keeps its runs in a folder of its own, those are the vectors in
      that folder.
    - *When the condition is written.* `experiment declare-condition` on
      both clients refuses such a slot on the same terms and writes
      nothing, and so does the Mac app's condition editor. Capturing a
      Playground row as a study condition is refused when the row's layer
      is outside its own vector. The Python client's `declare-condition`
      also refuses a negative layer as malformed, as the Mac command line
      already did. A condition a sweep writes for its winning cell is not
      checked here: that cell comes from the vectors the sweep ran on.
  - Not covered, and still moved to the nearest layer: steering in the Mac
    app's Playground, which copies a saved agent's layer into its own slot.
- **An agent's vectors are read from the workspace the run names.** A run
  submitted with a target root (`steerlab run … --target-root`,
  `steerlab runner submit --target-root`, or the engine's
  `bundle execute --target`) works in that folder, while the engine process
  keeps a root of its own. On the Python engine, five places built an
  agent's steering from the engine's root instead of the run's: the measured
  generations of an agent arm, the capability battery inside a run, the
  validation battery, its reading of a policy agent without its policy, and
  a panel seat cast with an agent. With no file at the same path under the
  engine's root, a study's agent arm was recorded as an error and the run
  finished without it. With a file there, the agent was steered by that
  file, and nothing on the record said so. A panel study also read the
  seat's agent file under the engine's root, in the check before the model
  loads, in the check that the file does not say two things, in the check
  made before a run is continued, and when the seat spoke, which is also
  when it looked for the seat's adapter there. With no agent file there,
  the study was refused before it ran. All of these now read
  the run's own workspace. A run submitted without a target root is
  unchanged, and the Mac app never names one. Playground chat with a saved
  agent and a panel played outside a study have no run root and still use
  the engine's.
  - **Two more reads of a panel run, for the same reason.** The seed policy
    a panel run stamps in `config.json` when it starts asks the panel file
    whether any speaking seat runs above temperature 0. Read under the engine's root, the panel was not found,
    or another one was: a study at temperature 0 with one seat at 0.7 was
    stamped `manifestSeeds` while that seat's turns drew derived seeds and
    recorded them. Only the stamp was wrong. And when a turn's model cannot
    be probed for it (its tokenizer carries no chat template, or the probe
    fails), whether a seat that asks to think is taken to think comes from
    the workspace's probed record for the model. That record was read under
    the engine's root when the seat spoke, and under the run's root in the
    check made before a run is continued, so the two could disagree. Both
    now read the run's workspace.
- **A merged run's stamp says what its shards ran under.** When a run is
  split into shards, the merge writes the merged run's `config.json`. It
  asked the workspace, at the time of the merge, for a panel's seed policy
  (from the panel file) and for the model's chat-template capabilities (from
  the workspace's record), and it stamped no model precision. A panel file
  or a capability record changed after the shards finished, with the study
  unchanged, gave the merged run a stamp that none of its shards ran under,
  beside records that said otherwise, and could add an advisory no shard had
  raised. The merge now takes `seedPolicy`, `dtype`, and
  `notes.modelCapabilities` from the shards' own `config.json` files and
  does not ask the workspace.
  - Shards that state two different values are not merged. The refusal
    names the field and the shards on each side. What is compared is what
    the shards stamped, so two cases are refused although the shards
    rendered and sampled alike: a capability override set in the workspace
    between two shards' starts, and a panel fan-out that began on 0.9.25 or
    earlier and finished on this release, whose shards can stamp two seed
    policies (above).
  - A capability record's hash covers the time it was probed, so two shards
    started together can each write a record for the same template. Those
    shards are compared on what the records say, and merge; the merged note
    then names no single record.
  - A value the shards do not all state is left unstated: the merged run
    has no capability note (or its note lacks the one fact), or a null
    `dtype`. A seed policy that some shard does not state is taken from the
    study's manifest or, for a panel, from its turn records, whatever the
    other shards state.
  - The stamps are carried as the shards wrote them. Shards written by
    0.9.25 or earlier could stamp a panel's seed policy from the wrong
    folder (above), and a merge of them repeats that stamp.
  - The merged run's `report.json` names the answer parser its shards
    parsed with. A study that declares a `numericParser` has each answer
    parsed while it is generated, and the merge parses nothing; it read the
    parser registry again, as the workspace held it when the merge ran, only
    to stamp `numericParser` (name, kind, registry file, registry hash). A
    registry edited after the shards finished put the hash of a file no
    answer was parsed with on the merged run, and a registry removed by then
    stopped the merge. The merge now carries the stamp from the shards' own
    `report.json` files and reads no registry. Shards that state two
    different stamps are not merged, and a stamp the shards do not all state
    is left out. No record, parse, or number in a merged run changes. Two
    consequences: the whole stamp is compared, so on a study whose registry
    is not yet pinned, an edit to any entry of the registry between two
    shards' starts refuses the merge although the answers were parsed alike;
    and a merged panel run no longer carries the stamp at all, as a panel
    run in one job never did, because a panel's shards do not state one.
  - The exported methods name the software the shards ran under. A merged
    run's `appVersion`, `platform`, and `pythonEnvironment` describe the
    process that merged it, which generates nothing, and `methods.md` and
    the results page printed them as "Software that made the run", the back
    end's platform, and "Libraries the run used". An engine or library
    upgrade between a fan-out's jobs and its merge was enough to make that
    wrong. The observations were not affected. The merge now also records
    what each shard's own stamp names, in `notes.shardSoftware` of the
    merged `config.json`, and both renderings read it: the shards' software
    is given as the software that made the run, and the merging process's
    in a line of its own, "Software that merged the shards". The three
    top-level fields keep their meaning.
  - Where shards' stamps name different software, the mix is recorded.
    `notes.shardSoftware.mixed` lists which shards stated what, a shard
    that stated nothing included, and the methods say "mixed across shards"
    with each value and its shards and name any library the shards differ
    on. Whether such shards are merged at all is the next entry's rule.
  - A run merged by an earlier release has no such record: its stamp holds
    only the merger's software. It stays readable. Its methods take the
    platform, Python, torch, and transformers from the run's
    `substrate.json`, which is its shards' own, and say that the engine
    build and the other libraries' versions are not available. The platform
    is given as that file spells it, which is the operating system's full
    description and not the short form a stamp uses. Without that file, as
    for a panel, all three lines say not available. Exporting such a run again
    changes those lines, adds the line for the software that merged the
    shards, and lists `substrate.json` among the files read; a run made in
    one job reads as it did.
  - The time in a merged run's stamp is the time of the merge, after every
    shard had finished, and the methods and the results page printed it as
    "Run started". For a merged run they now label it "Shards merged".
  - Finishing a half-written merge checks its stamp against its shards. The
    in-place completion of an interrupted merge proved the shard set and
    the record bytes and compared the files it rebuilds, and the
    `config.json` already in the directory was not one of them. A directory
    written by an earlier release's merge, which asked the workspace for
    the seed policy, was marked complete while stating a seed policy both
    of its shards contradict. The completion now refuses when the stamp
    states a seed policy, a precision, a chat-template fact, or a record of
    the shards' software that the shards contradict; it names the field and
    both values, changes nothing, and says to merge the shards afresh. A
    field the stamp does not state, because it was written before a merge
    carried it, is not a contradiction: the directory is finished, its
    stamp is left as it was written, and the log names what it does not
    state. An empty value states nothing. A directory with no readable
    `config.json` is finished as before, and the log now says that its
    stamp was not compared. What happens next is what already happens for a torn record
    stream: a controller that finds such a directory while it is merging a
    fan-out leaves it and assembles a fresh merge, and a job that was marked
    succeeded over one fails with `merge_incomplete`.
- **A steering layer that is not a whole number is refused.** The Python
  engine read a layer with `int()`, so `-0.5` was layer 0, and `1.75` and
  JSON `true` were layer 1. Its authoring route answered 200 and stored the
  layer with its fraction dropped, and a saved agent with such a layer
  steered there. A whole number in any spelling read before (`7`, `7.0`,
  `"7"`) is unchanged. Refused now, in these places:
  - Declaring a condition with such a slot is refused and writes nothing.
  - A saved agent's injection is refused when it is run. It is also named
    when a draft study that attaches the agent is verified, and when any
    study that attaches it is submitted or started.
  - A study file written by hand with such a slot, in a condition the
    study runs, fails `verify` as a draft, so it cannot be frozen. A frozen
    one still loads and verifies, so its runs stay readable; `verify` says
    it will be refused, and submission and run start refuse it before the
    model loads, with the repair to duplicate the study and correct the
    condition. Not judged there: an ablating slot, whose layer is not where
    it acts (declaring one is still refused), and a condition the study does
    not run (one carried beside agent arms, or kept inert by the study's
    declared type).
  - A cell given by hand to `promote` over HTTP is refused (400) and mints
    no agent; `{"layer": 1.75}` used to mint one at layer 1. A pinned
    winning cell is held to the same rule: a pin of layer 3.75 used to be
    read as 3 and agree with a sweep that selected layer 3. The command
    line's `--cell` already refused both.
  - `experiment confirm` refuses an agent whose injection is at such a
    layer, or names no layer, and writes nothing. It used to write every
    generated condition at the layer with its fraction dropped.
  - A sweep grid's absolute layers sent to the authoring route are refused
    and nothing is written; `[13, 18.5]` used to store the depths of layers
    13 and 18. The command line's `--layers` already refused such a value.
  - `validate` refuses, at submission and before the model loads or
    anything is written, a layer it would read at that is not a whole
    number: a declared `validationLayer`, an entry of `validationLayers`,
    or, when no validation layer or fraction is declared, the first slot
    that names the concept. On a draft, a declared layer of that kind drew
    a `verify` warning and the read went ahead at the layer with its
    fraction dropped; so did the read of an inherited slot, in a draft or a
    frozen study. (A frozen study that declares such a layer fails its own
    verification, so `validate` already refused it, with a repair about
    restoring pinned files; it is now told the layer and to correct a
    duplicate.) `validate` reads that first slot whatever its kind, so this
    refusal also covers the slots the run's check above does not judge: an
    ablating slot and a slot in a condition the study does not run. A
    frozen study with such a slot and no declared validation layer can
    therefore still be run, with no advisory from `verify`, while its
    `validate` is refused. The repair for an ablating slot is to correct
    its layer in the study's file, since `declare-condition --slots` writes
    a steering slot. A slot `validate` does not read (because a validation
    layer or fraction is declared) is not its refusal. The logit-lens
    report `extract` writes asks the same reader, and records that it
    skipped instead of reporting such a layer.
  - `validate` also refuses, at the same two points, a declared
    `validationLayer` or entry of `validationLayers` written in quotes
    (`"3"`). These two fields never took text: a draft drew a `verify`
    warning, the submission was accepted, and the job loaded the model,
    extracted, and ended in a `TypeError`. The refusal names the field and
    the number to write. A slot's layer written in quotes is still read as
    that layer, as it always was. The same refusal covers the other forms
    of the four depth fields that the depth rule cannot read, each named
    with what to write: a quoted `validationLayer` beside a declared list,
    a `validationLayers` or `validationLayerFractions` that is not a list, a
    fraction that is not a number, and a fraction too large to scale by a
    depth. All but one ended the same way. The exception is a fraction list
    holding digits in quotes (`["1"]`): the text was repeated and read as
    the last layer, and it is now refused.
  - `promote` refuses sweep evidence whose layer is not a whole number. A
    sweep writes whole layers, but a recommendation that was imported,
    recovered, or edited by hand could hold `3.75` or JSON `true`, and
    `promote` read them as layers 3 and 1 and made an agent there stamped
    `promotedBy: criterion`, whose certificate credited the criterion with
    a cell it had not selected. A pinned cell at layer 3 agreed with a
    recorded 3.75, and so did a `<concept>-recommended` condition at layer
    3. Now the layer in the sweep run's `recommendations.json` and the
    layer of the recommended condition's slot are each held to a whole
    number, on the newest-run, named-run, and pinned paths. The refusal
    names the run or the condition and the value, makes no agent, and
    leaves the evidence as it is. A cell given by hand is still the way to
    promote from such a sweep, and is stamped `manualOverride`. A pipeline
    recovering an interrupted promote stage read the same layer with
    `int()` to find the agent the criterion's cell would have made; it now
    finds no selection in such evidence, so an agent at the rounded layer
    is not adopted as the criterion's. A run with an arm that takes its
    agent from a promotion (`fromPromotion`) reads the same evidence, and
    now refuses as it does when there is no selection.
  - A Playground steering cell whose layer is JSON `true` or `false` is
    refused (422). It used to steer layer 1 or 0. A fraction there was
    already refused.
  - An agent's steering injection that names no layer at all is named where
    the agent's file is checked (verify, submission, run start), and is
    refused when it is run on the Python engine. A Playground turn with
    such an agent used to end in a server error, and now answers 400 with
    the sentence. A study's run that reached such an agent, where the
    run-start check had not seen its file, used to record an error for that
    agent's condition, measure the conditions after it, and finish; it now
    stops there, as it does at a layer the vector does not have. The
    Python engine does not ask an ablating injection for a layer (0.9.25
    did, and ended on a missing one in the same error); the Mac does not
    read an agent file whose injection has no layer, of either kind.
  - A custom SAE condition's layer needed no change: its declaration
    already refused anything but a whole number.
  - Not changed: a layer the engine reads back from a promotion record it
    wrote, the check that a condition's slot is the sweep cell recorded in
    its `selection`, a J-lens readout's layer lists, the layer sent to the vector
    geometry route (`POST /api/geometry`), and other whole-number settings
    such as a condition's or a recommendation's `bandWidth` are still read
    with `int()`. A
    whole-number `validationLayer` or `validationLayers` entry below 0 is
    still read as layer 0 on a draft, with a `verify` warning. The Mac cannot decode a file with such
    a layer and is unchanged.
- **A condition is checked against the draft that is saved.** On the Python
  engine, declaring a condition checked its slot's layer against one reading
  of the draft and wrote into a second. Another writer changing the draft in
  between (dropping its agent arms, so its conditions run) had the slot
  written into a draft it was never checked against, and the request
  answered that it was declared. The checked draft is now the one saved, so
  that request is refused as a write over a draft that changed
  (`staleManifest`).
- **A capability battery finds an agent named by another machine's path.**
  A draft study that pins an agent by path, with no copy of the agent in
  the study file (the Mac app always stores a copy), can carry a path
  recorded on another machine. On the Python engine, which runs a draft
  with a warning, the measured generations and the check before the model
  loads look for that file in this workspace when the path names nothing
  here. The capability battery inside a run and the validation battery did
  not: the agent was measured, the run's battery skipped it, and the
  validation battery recorded an error for it. Both batteries now look in
  the workspace the same way. A path that names a file is still read where
  it is. A frozen study with such a path is refused when it is verified, as
  before. For a draft, the file found in the workspace is not compared
  with the pinned hash, on the measured path or the batteries'.
- **The Mac's "declare an arm" repairs name the α unit.**
  `steerlab-cli experiment declare-condition … --slots` requires
  `--alpha-units norm|raw`, and the commands SteerLab printed for it left
  that out, so a command typed as printed was refused as malformed. The
  run's refusal of a study with no measured arm (its sentence and its
  repair), the next step after `pin-prompts`, and the Python engine's
  pointer to the Mac verb now include it, and so do the examples
  in the study guide and the onboarding guide. The study guide called
  `norm` the default, and so did the answer to a malformed strength. There
  is no default for an arm that steers. The command reference said a
  baseline arm requires the flag; it does not.

## [0.9.25] — 2026-12-07

- **The playground from the command line (`steerlab-cli playground`).** The
  app's playground can now be driven from a terminal or by an agent: start a
  GPU session, load a model, steer it, and converse. The verbs are `start`,
  `status`, `stop`, `load`, `unload`, `say`, `seed`, `edit`, `branch`, and
  `show`, and they work the same on a cluster site (`--site <id>`), on the
  Python engine the app runs on this Mac (`--local`), and on any other
  workbench engine by address (`--url <server>`). A cluster needs a GPU
  session before a model can load. A workstation's engine loads a model
  directly, so `playground start` there reports that there is nothing to
  start.
  - **It is exploratory, and says so.** A transcript is kept in the
    workspace's `playground/` folder and nowhere else. It is not a study's
    evidence, no analysis command reads one, and every answer the family
    gives carries `exploratory: true`: a refusal, a help page, and a command
    that could not be read included. A name is judged by where it leads once
    links are followed, and where `playground` itself is a link that leads
    elsewhere nothing is kept through it. To carry a setting into a study,
    use a sweep and `promote`, or `agent create`.
  - **Steering.** `playground say` steers with a stored agent (`--agent`), or
    with cells given by hand: `--vector <artifact> --layer <n> --strength <s>`,
    repeated for more cells. A strength is in residual-norm units. There is no
    cap, and nothing has to be swept or validated first. `--mode ablate`
    removes a direction at one layer or, with `--layer all`, at every layer.
    A vector steers only the model it was extracted from, and `--band-width`
    takes an odd number of layers.
  - **What needs approval.** A GPU session spends allocation, so `playground
    start` starts one only with `--allow-gpu-session`. A model that is not in
    the engine's cache is downloaded only with `--allow-download`. Without
    the flag the engine is told to load from its cache alone, so a model that
    is not whole there is refused with nothing fetched, whatever the engine
    said of its cache beforehand. An engine that cannot say what is in its
    cache, or that cannot be told to load without downloading (an engine of
    an earlier release, or a GPU session whose worker is one), needs the flag
    for every load. Without the flag the command exits `11` and names it.
    The repair is the command that was refused with the flag added: it
    repeats the GPU, partition, time, memory, processors, and idle time of a
    `playground start`, and the revision and precision of a `playground
    load`. For `--local` it also names the workspace, so the repair reaches
    the same engine from any folder. `--local` never starts an engine, and
    uses one only after it has said that it serves this workspace.
  - **A turn needs a loaded model, and an engine of this release.**
    `playground say` never loads a model. It sends every turn marked "a
    loaded model only", and the engine refuses a turn whose model is not
    loaded (`modelNotLoaded`, exit `65`). An engine that cannot be told so
    would load, and download, inside the request, so `playground say`
    refuses it before anything is sent (`engineLacksRequireLoaded`). The
    engine has to be updated to this release first. The other playground
    verbs work with an older engine. On a cluster the GPU session's worker
    keeps the rule, so a session that started before the site's engine was
    updated is refused too (`sessionLacksRequireLoaded`). A new session runs
    the engine the site has now. Ending the old one ends it for everything
    that uses it, the Mac app included, and a new one spends allocation, so
    the repair is the researcher's to approve. An engine that announces the
    rule and does not name the loaded copy that wrote a turn did not keep to
    it, and the turn is not recorded (`engineDidNotNameTheModel`, exit `70`).
    What a turn's command and its transcript decide on their own is checked
    before `say` looks for an engine.
  - **Waiting and failure are states.** A session that is queued or starting
    answers `pending` (exit `12`), and so does `playground start` while the
    last session is still ending (`sessionEnding`). A session whose state
    cannot be read
    answers `degraded` (exit `13`), and `playground stop` does not end it. A
    request the engine turns down is `refused` (exit `65`) with the engine's
    sentence, and an engine that breaks is `failed` (exit `70`). A
    conversation that no longer fits the context window, and a strength high
    enough to break the model's output, are refusals. An answer that is cut
    short leaves the transcript as it was and reports the text that arrived
    as `partialText`. A transcript that cannot be written is `failed`
    (`transcriptNotSaved`) on every verb that writes one.
  - **What a transcript records.** Each generated turn records the model
    (the revision, precision, and device of the copy the engine says
    answered), the engine, the steering (each vector with its file digests,
    layer, and strength), the sampling settings, and a digest of the turns
    the model saw. The engine recorded is the one that answered at the
    address when the turn was asked for. The process that wrote the turn
    names itself when the turn is done, with the build it started from, and
    is recorded as `engine.generatedBy` (on a cluster, the GPU session's
    worker, which a deploy does not change while it runs).
    `sampling.reasoningEffort` is the reasoning effort the engine says the
    turn was rendered at: an agent's own level, as the model's template reads
    it. A transcript holds what the model saw: a turn a person
    writes is stored without the whitespace at its two ends, and a model that
    writes nothing writes no turn (the answer says so and exits `0`). A turn
    sampled above temperature 0 says that it cannot be generated again
    exactly, because the engine's route takes no seed.
  - **Who wrote a turn.** `playground seed` adds a turn without generating,
    and marks an assistant turn `seeded`. `playground say --continue`
    continues the last assistant turn and marks it `continued`, and records
    where the continuation begins in Unicode code points. `playground edit`
    marks a turn `edited` and keeps a generated turn's first version.
    `playground branch` copies a transcript up to a turn and never overwrites
    a file. A turn changed in the file by hand no longer matches its digest,
    and every verb then refuses the transcript and names `playground edit`.
  - **Two commands on one transcript.** Each verb reads the whole
    transcript, changes its copy, and writes the whole copy back, and `say`
    waits on the model between the two. A verb writes only over the file it
    read. Where another command has written the transcript since (an edit
    made while the model answers, for one), nothing is written over that
    command's work and the answer is `refused` (exit `65`,
    `transcriptChangedMeanwhile`). From `say` it carries what the model wrote
    in `result.text`, so the answer is not lost. Two commands that each found
    no transcript do not replace one another's file, and of two branches to
    one name the second answers `transcriptExists`.
  - **Not included.** A side-by-side comparison of two settings, a seed for
    sampled turns, and a thinking level other than on or off need changes to
    the engine's route. The `steerlab` Python client has no `playground`
    family. A workstation's memory is not checked before a load (a cluster
    session's GPU is).
- **The repair for a refused download names the workspace for `--local`.**
  `steerlab-cli playground load --local` without `--allow-download` exits
  `11` and gives the command to run with the flag added. That command kept
  `--local` and dropped the workspace, so run from another folder, or with
  `STEERLAB_WORKSPACE` naming another study, it asked a different engine, or
  none. The repair command now carries `--workspace <folder>`, quoted for the
  shell. A site or a URL names its own engine, and those commands are
  unchanged.
- **The engine can be told to generate only with a model that is already
  loaded.** `POST /api/variant/generate/stream` takes `requireLoaded: true`.
  With it the engine uses a copy of the model that is loaded (at the revision
  the request pins, where it pins one) and never loads or downloads one: a
  model that is not loaded is refused with HTTP `409` and the code
  `modelNotLoaded`. The stream's last event names the copy that answered
  (`loadedModel`: its revision, precision, and device). The engine announces
  the ability as `chat.requireLoaded`. Requests without the flag behave as
  before. A controller asks its GPU session's worker whether it has the
  ability before it forwards such a request, and refuses with HTTP `409` and
  the code `sessionLacksRequireLoaded` where the worker does not announce
  it (one that started before the engine was updated does not, and would
  load inside the request). A worker that does not answer the question is
  the controller's usual `502`, and is not sent the request either.
- **The engine can be told to load a model from its cache alone.**
  `POST /api/load` and `POST /api/load/stream` take `allowDownload: false`.
  With it the engine loads only what its cache holds whole and fetches
  nothing: a model that is not there is refused with HTTP `409` and the code
  `modelNotCached` (in the stream, an error event with `errorStatus` `409`
  and that code). The engine announces the ability as
  `chat.loadWithoutDownload`. Requests without the field behave as before. A
  controller asks its GPU session's worker whether it has the ability before
  it forwards such a load, and refuses with HTTP `409` and the code
  `sessionLacksLoadWithoutDownload` where the worker does not announce it.
  An engine that is pinned offline (`HF_HUB_OFFLINE=1`) downloads nothing
  with the field or without it, so a load its cache cannot serve fails there
  as it did, and is not answered as a download to approve.
  - **What "in the cache" means is stricter.** A cached copy that holds a
    model's configuration or tokenizer and none of its weights, or that is
    short one of the weight files its own index names, is now reported as a
    download. Before, a copy without an install record was reported as
    cached whenever its folder existed, so a load of it was said to need no
    approval and then fetched the weights. A copy with an install record is
    believed as before.
- **The chat route's last event names the process that generated and the
  reasoning effort it rendered.** The final event of
  `POST /api/variant/generate/stream` carries `generatedBy` (the engine, its
  version, and its role) and `reasoningEffort`. The body of
  `POST /api/variant/generate` carries `reasoningEffort`. Both are
  additions.
- **An error inside an engine's event stream says whether the engine turned
  the request down.** The error event of the generate, variant-generate, and
  load streams carries `errorStatus` (`400`, or `409` for a model that is not
  loaded) where the engine refused the request. A prompt that does not fit
  the context window, and output that is no longer numbers (most often a
  steering strength that is too high), are among the refusals. An error
  without the field is a failure of the engine, as before.

- **A results export with no run named reads the run an analysis reads.**
  `results export`, `results report`, and `results check-choices` called a
  run completed when its records and its report both existed. A run can
  write both and record a failure, so with no `--run` an export could take a
  newer failed run as "the newest completed run" and describe it as
  completed in `methods.md`, while `experiment analyze` with no source named
  read the older completed run. Whether a run completed is now one rule,
  which the export and an analysis both ask. A run that records a failure
  beside its report, or whose status file cannot be read, is not completed.
  A run that was paused, continued, and wrote its report is.
  - On the Mac, `experiment analyze`, `experiment evaluate`, and
    `experiment rescore-style` with no `--run` ask the same rule, so they
    read the run an export reads. Where no run of the study is completed,
    they read the newest run that holds its records and its report, as
    before, and the analysis records the run's status.
  - Which folders count as a study's runs, and which is newest, is one rule
    too (the entry on two runs made in one millisecond). One
    difference is kept and declared: with no run named, an export reads a
    panel run made by the Mac engine (`-multi-agent-run`), and an analysis
    reads one only when it is named.
  - A run that is named with `--run`, holds its records and its report, and
    is not completed is still exported, and is said to be what it is:
    `methods.md`, the readable page, the manifest (`runStatus`), and the
    answer (`runStatus`, and `runStatusNote` for a run that is not
    completed) state its status, and none of them calls it completed. The
    Mac command line and the app repeat the sentence.
  - With no completed run, the answer is the `noCompletedRun` refusal as
    before. Where a run of the study wrote its report and is not completed,
    the refusal names the newest one and its status, and the repair ends
    with the command that exports it by name. Before, that run was exported
    as the default.
- **An analysis and an export read the same newest run when two runs were
  made in one millisecond.** A run folder is named
  `<stamp>-exp-<study>-run`, and the writer adds `-2`, `-3`, and so on when
  that name is taken in the same millisecond. With no run named, the Python
  engine's `experiment analyze` admitted only the plain name, `results
  export` and the Mac admitted the numbered names too, and every reader
  sorted the names as text, which puts `-run-10` below `-run-2`. So for two
  completed runs of one study made in one millisecond, the analysis read the
  first and the export read the second, and the two gave different results.
  One rule now says which folder names are a study's runs and orders them,
  on both engines: newest by stamp, then by the number as a number, with the
  plain name counting as 1.
  - The rule answers for `experiment analyze`, `experiment evaluate`, and
    `experiment rescore-style` with no `--run`, for `results export`,
    `results report`, and `results check-choices`, for the Mac app's results
    list (whose first run the page selects, exports, and hands to the paired
    judge), and for the folder a Mac task reports after writing one.
  - A folder whose own files name another study is not read for this one.
    The export and the Mac already checked that. The Python engine's
    analysis did not, so a run of a study named `warm-exp-tone` could be
    analyzed as a run of `tone`.
  - As before: with no completed run, an analysis reads the newest run that
    holds records (on the Mac, records and a report) and says so, and an
    export refuses, naming the `--run` command where a run wrote its report
    and is not completed. Also as before, the Mac
    reads a run folder only when its `experiment.json` names the study, and
    the Python engine also reads one whose files name no study.
  - Reading earlier work: an analysis records the run it read as
    `sourceRun`. An analysis made by the Python engine with no source named,
    of a study that has a numbered run folder, read the newest completed
    run with a plain name and never a numbered one. Compare its `sourceRun`
    with the run the export names.
  - A stamp is compared as its time, whichever engine wrote it. The two
    engines spell the stamp differently (`20261004T…` on the Python engine,
    `2026-10-04T…Z` on the Mac), and it was compared as text, so in a
    workspace that holds runs of one study from both engines every
    Python-engine run stood above every Mac run of the same year: a
    Python-engine run from January read as newer than a Mac run from
    December. Both spellings are now read as the UTC time they say. No
    folder is renamed, and a workspace whose runs were all named by one
    engine is ordered as it was. The Mac app's results list orders every stage's
    folders the same way.
  - Reading earlier work in a workspace with runs from both engines: an
    analysis or an export made with no run named may have read a
    Python-engine run where a Mac run was newer. An analysis records the run
    it read as `sourceRun`, and an export names its run.
  - Not changed: other pickers of a newest folder still order the names as
    text, among them the newest analysis, evaluation, validation, or sweep
    of a study, a split job's merged runs, extraction artifacts, promoted
    agents, the Home checklist's newest completed run, and the server's run
    catalog.
- **An agent's reasoning effort is read one way by a study, by chat, and by
  the span check.** An agent may declare a reasoning level (`low`, `medium`,
  `high`) beside its thinking switch. A study rendered the agent at that
  level. Two other readers did not. Chat through the engine (the app's
  playground on a cluster or a workstation engine, and `steerlab-cli
  playground say`) passed only the switch, so an agent that declares `low`
  answered at the model template's own default. The span check of a study
  that steers a part of the prompt passed the level only where the study set
  a reasoning budget, so it looked for the span in a prompt the run did not
  generate from, and the run was refused with `spanRenderMismatch`. One rule
  now answers for every reader. An agent with thinking off, an agent at the
  template's default, and an agent that carries only the switch are rendered
  as before.
  - The Mac app's playground keeps a loaded agent's level too. It copied
    only the switch into its controls, so an agent that declares `low`
    chatted on the Mac's own engine at the template's default, lost its
    level in the settings the app sends to a server, and was saved again
    without it. The thinking switch keeps its meaning: off is off, and on
    means the loaded agent's own level where its file declares one. The
    switch's help text says the level. Loading or clearing an agent resets
    the chat where it changes the level the prompt is rendered at, as the
    switch does.
  - The Mac's robustness check of an agent generates its coherence text at
    the agent's own level.
  - Not changed: a capability battery reads every arm under the battery
    file's own thinking setting, and a battery of the first format (no
    header) reads an agent at its switch and not at its level, on both
    engines.
  - An agent that declares a level the loaded model's chat template is
    recorded as rejecting is refused in chat (HTTP `400`), as a study of it
    is. Before, chat answered it at the switch.
  - A study of the engine's own conditions (no agent) with a level and no
    reasoning budget is now listed, in the run's record of render settings,
    with the setting generation used. Generation did not change.
  - A run that was refused this way wrote its record of the spans from the
    other prompt. Start a new run of the study and do not continue that one:
    a run whose span record differs from what the engine resolves now is
    refused.
- **A record of a raw-completion turn says `on` or `off` for thinking,
  never a level.** An agent may use raw completion, which bypasses the
  model's chat template. All a raw completion can say about thinking is a
  switch appended to the text (` /think` or ` /no_think`), so an agent that
  declares `low` and one that declares `high` send the model the same
  input. Their records still said `low` and `high`: the stamp was read by
  the chat template's rule whatever the mode. The stamp now follows the
  renderer the turn went through. In raw completion it is `on`, or `off`
  for an agent with thinking off and for a model with no thinking switch.
  Through the chat template it is what it was.
  - This is `agentReasoningEffort` on a study record, `reasoningEffort` on a
    panel turn, on the chat route's answer, and on its last stream event,
    and so `sampling.reasoningEffort` in a playground transcript. A chat
    request that names a prompt mode of its own is stamped by the mode the
    request used.
  - `experiment verify` says so before the run, on both command lines
    (advisory `agentLevelRunsAsOn`): "this agent uses raw completion, which
    can only switch thinking on or off, so its level high runs as on, and
    its records say on." It names the arm, or the panel seat. It is an
    advisory, and the study runs.
  - The level the agent declares is not lost. It stays in the agent file,
    which a study record names by path and hash.
  - Reading earlier records: a study record whose `promptMode` is
    `rawCompletion` and whose `agentReasoningEffort` is `low`, `medium`,
    `high`, or `xhigh` ran as `on`. Arms that differ only in that level,
    under raw completion, received the same input, and a difference between
    them is not an effect of the level.
  - Not changed: a panel turn played as thinking never records `off`. Where
    the model has no thinking switch to carry it, the turn records `on`, in
    raw completion as through the chat template.
- **An analysis that could not be compared with its run is not called a
  match.** Each analysis records which of its run's records it read. A
  reader that held that record and could not read the run's records (a page
  of a run kept on a cluster, which holds only the record) answered
  `matches`, for a comparison that was not made. It is now its own state,
  `notCompared`, on the Python engine, the Mac, and the results explorer,
  with one sentence: what the record says, and that the run's records could
  not be read here, so nothing was compared. It is not a warning, and
  nothing that went ahead before is refused. Where an export chooses among
  several analyses of one run, one that was not compared comes after a
  match and before every other kind.
- **A controller job that is ended from outside at startup is not replaced
  on every repeat.** `cluster ensure` and `cluster connect` already submit no
  controller job to replace one that ended on its own before serving. They
  now do the same for a job that something outside it ended (`CANCELLED`,
  `TIMEOUT`, `PREEMPTED`, `NODE_FAIL`, `BOOT_FAIL`, `DEADLINE`), that was
  never seen serving, and that ran for less than five minutes. Before, a
  site that ended every controller job within moments of its start (a site
  rule, an account limit, a node that fails each job) got one more job from
  every `ensure --allow-controller-start`.
  - The run time is read from the site's accounting, for that job alone
    (`sacct -n -X -P -j <job> -o JobID,State,ElapsedRaw`, by the accounting
    command the site profile declares, or `sacct` where it declares none).
    The answer carries it as `controllerRunSeconds`, and the message says
    it: "controller job 5151 ended (CANCELLED) after running for 40 seconds
    without having been seen serving; …". `ensure` and `connect` record the
    run time with how the job ended, so once one of them has read it, it is
    not asked for again.
  - A job that ran for five minutes or more is read as before, and a new job
    may follow it. So is a job whose run time could not be read (the command
    fails, or its answer cannot be read): the answer then carries the
    advisory `controllerRunTimeUnread`, and nothing is held back on an
    answer that was not given.
  - An accounting that is behind the queue is waited for. Where it gives no
    row for the job yet, or a row that does not show the job as ended,
    `ensure` and `connect` submit nothing and do not fail: the answer is
    `degraded`, exit 13, at the step `controllerWait`, with the advisory
    `controllerRunTimeAwaited`, and a repeat asks the accounting again. The
    wait ends once the site's `accountingVisibilityGraceSeconds` (600 where
    the profile does not say) have passed since this Mac first recorded the
    job as ended. From then on the run time is one that could not be read.
  - A job that `cluster controller stop` ended from this Mac is not asked
    about. That includes a job that the queue did not show, or that could
    not be read, before the stop, and that it shows as `CANCELLED` after
    it: the stop is recorded for such a job. `cluster controller start`
    still submits because it was typed,
    and does not ask the accounting.
  - What this holds back that is not at fault: a controller that was
    preempted, lost its node, or was cancelled on the site within five
    minutes of starting, or while it was still queued, for a reason that
    will not recur. An unattended `ensure` stops there until a person
    starts a controller with `cluster controller start`.
- **Controller jobs in a row that were never seen serving are counted.**
  `ensure`, `connect`, `plan`, `status`, `diagnose`, and `controller status`
  carry `controllersNotSeenServingInARow`: how many of the site's controller
  jobs in a row, the newest first, this Mac's records never saw serving. A
  job that was seen serving ends the row, a job stopped from this Mac is
  passed over, and the newest is not counted while it is queued or running.
  At two or more the answer carries the advisory `controllersNotSeenServing`
  (layer `controller`), which says to read `cluster controller logs` before
  a controller is started again and again. The count looks at the last 20
  controller jobs, stops nothing, and changes no exit code. A job is seen
  serving only by `ensure` or `connect` run on this Mac as far as the
  server, or by `controller adopt` of a job that serves.
- **A 403 is not answered as a token problem by the Python client, or on a
  lens-library route by either client.** The engine answers a missing or
  wrong token with a 401 and nothing else. A 403 is what answered declining
  for another reason: a role the runner does not serve, a caller that is not
  on its machine, a cross-origin request, a gateway in front of it.
  - `steerlab` (every `--runner` verb): a 403 was `runnerUnauthorized`
    (`blocked`, exit 64), with a repair about `--token-file` that could not
    help. It is now `runnerRefused` (`refused`, exit 65), with the sentence
    the answer came with, and its repair where it names one. A 401 is
    unchanged. On the science and lens-library routes a 403 that names a
    code was already reported under the engine's own code, and still is.
  - `lens-push` and `lens-status` on both clients: a 403 from a
    lens-library route that names no code is `lensLibraryRefused`
    (`refused`, exit 65) with the answer's own sentence, as every other
    refusal with no code already was there. Before, the Python client called
    it a token problem and the Mac reported a bare failure (`verbFailed`).
    Both verbs ask the engine to describe itself first. A 403 to that
    request is `runnerRefused` on the Python client, and on the Mac it is
    still the bare failure.
- **The Mac app says when its Keychain refuses a server token.** The app
  saved a token with the error dropped. Where the Keychain refused the
  write, the app answered "connected" on the token it held in memory, and
  the token was gone the next time the site was selected or the app was
  opened, with nothing said in between. Now the connection menu carries the
  line "Token not saved to the Keychain", and the site's health card, the
  server popover, and the Connect step of the setup wizard carry the
  sentence, with the Keychain's status number and never the token. The
  connection's own state is unchanged, since the connection did succeed.
  The report ends when a save or a clear of that site's token goes through,
  and each Connect that succeeds tries the save again. The server popover's
  token field starts with the token in use where the Keychain holds none,
  and where a refused save is on record for the server: it was filled from
  the Keychain alone, so after a refused save it was empty, or held an older
  token the Keychain had also refused to remove, and Connect there cleared
  the token in use or put the older one in its place. A saved server's
  refused save is not said while the workspace is the local one. The tests
  hand the app's store a Keychain in memory, so no test reads, writes, or
  deletes an item in the Keychain of the person who runs them; a refusal by
  the real Keychain was not exercised.
- **The Mac app's connection menu says what the engine on this Mac is doing,
  and can stop it.** A researcher started the Python engine on this Mac from
  the app. The toolbar read "Connected", the menu under it still offered
  "Connect", and nothing in the menu stopped the engine.
  - **Stop appears for an engine the setup started.** Choosing This Mac,
    full capabilities starts the engine from its setup sheet, and until now
    the connection menu only knew about an engine started from its own Start
    item or found running when the app opened. It read "not running" beside
    a live engine and offered Start. The menu now picks the engine up as
    soon as its setup settles, by the same identity checks it uses at launch,
    and offers Stop the Engine on This Mac. The setup sheet has a Stop Engine
    button too, beside Restart Engine. A look taken while an engine is still
    starting, before it listens on its port, no longer removes the file that
    lets Stop find it. Where the process that file names is alive and its
    port answers, and it is not this workspace's engine (another program, or
    a SteerLab server of another workspace), the menu says so, where it used
    to read "not running". Otherwise a port held by another program still
    reads "not running" until Start is pressed.
  - **A connected server offers Reconnect.** For a server reached by its
    address, which the engine on this Mac is, the menu's connect item now
    reads Reconnect once the server has answered. It asks the server for its
    capabilities, models, and agents again. An SSH site is unchanged: it
    offers Disconnect while its tunnel is open.
  - **Stopping the engine ends the connection to it.** The toolbar used to go
    on reading "Connected" to an engine that had been stopped, because
    nothing asks a server reached by its address whether it is still there.
    It now reads "Not Connected", the menu says the engine is stopped, and
    the app stays on the engine so that starting it again reconnects. That
    holds for an entry saved as `localhost` as much as one saved as
    `127.0.0.1`. The same happens when an engine this app started or picked
    up ends on its own, a crash or a stop from Terminal: the menu notices
    within a few seconds, where it used to show a running engine and a Stop
    item until the app was reopened. An engine the app never picked up is
    not watched.
  - **Restart Engine reconnects.** After a restart from the setup sheet the
    app connects to the new engine without a second click.
  - **Start looks before it starts.** With the menu reading "not running",
    Start was pressed against the engine that was already up, and the answer
    was a failed start: the port was in use. Start now picks up an engine
    that is already running for the workspace and starts nothing. It then
    connects to it, unless the app is on another site: that site stays the
    active one, and the status says to pick the engine in the Site menu.
  - **A status line is short, and the whole sentence can be read.** A menu
    cuts a wide line in the middle, so a long status showed its first words,
    an ellipsis, and its last, with no way to read the rest. Each status line
    now says what it describes (`Connection:`, `Engine:`, `Setup:`) and
    keeps as many of the sentence's leading clauses as fit, or is cut at a
    word, marked `…` when there is more. The whole sentence is the line's
    hover text, and the engine sheet shows the engine process's sentence in
    full.
  - **The engine's log is one click away.** A status that said "details in
    the Activity pane" did not say that only some sections show that pane.
    The menu has Show the Engine's Log, which opens the Compute section, and
    the sentences that report how the engine ended name that section. The log
    holds what an engine printed since this app started it. An engine that
    was already running when the app opened has printed nothing here.
  - **One section when the engine is the connection.** Connected to the
    engine on this Mac, the menu had a section named for the entry's address
    ("localhost") and another named This Mac, full capabilities, and nothing
    said they were one engine. They are now one section under the second
    name, when the entry is the engine these controls manage, at its port.
    Connected to another machine, or to another server on this Mac, the menu
    keeps the two.
  - The engine's saved entry is named "Python engine on this Mac" whichever
    way it came up. An entry an earlier build saved under another name keeps
    it.
- **A forward that is another site's is not adopted, and nothing is asked
  through it with this site's token.** Two SSH sites that are used in turn
  can come to remember the same local port, because the second opens its
  forward on the port that the first one's closed forward left free. A
  SteerLab server answers through that forward, and it is the other site's.
  `cluster tunnel open`, `ensure`, and `connect` adopted it as this site's
  forward, the next reading asked through it with this site's token, and
  the other site's server was registered as this site's.
  - Before a listening port is read as this site's forward, the forward
    records that name it are read, and where a record that is not this
    site's names it, the process that listens (`lsof`). A forward SteerLab
    opens is held by the SSH session for its host, and `ssh -O check` gives
    that session's process id, so the record whose session listens is the
    record of the forward that is there. That settles it where this site's
    own leftover record and another site's both name the port with both
    sessions alive. A port whose listener is another site's session (not
    leading to this site's server), or the session of a record of the Mac
    app's through another host, is `conflicted`, with whose forward it is.
  - Where the process does not settle it, the records alone are read: a
    port that another site's command-line record names (with its SSH master
    alive, and not leading to this site's server), or that only records of
    the Mac app's through another host name, one with its master alive, is
    `conflicted`. This site's own record with its master alive stands first
    there, and so does a record of the app's that leads to this site's
    server. A site that is used alone runs no added command.
  - No endpoint is taken from such a port: `status` reads the server as
    `unreachable`, `controller adopt` verifies by the queue alone, and a
    `remote` verb given `--site` answers `siteNotConnected` (13).
  - `ensure` and `connect` answer `failed` (70, `tunnelOpenFailed`) and
    `tunnel open` answers `degraded` (13) for such a port, whatever answers
    through it, with where that forward points, what answered, where this
    site's server is, and what frees the port: `cluster disconnect` for the
    site that is not on its own port (each SSH site has one, a hash of its
    host), or Disconnect in the Mac app. The forward is left as it is.
    `tunnel open` and `tunnel status` give no `retryAfterSeconds` for such a
    port, since waiting changes nothing. A record of this site's own that
    names the port is a leftover there: it is not called this site's
    forward, not read as a stale forward of this site's where it names
    another node, and not cancelled.
  - A forward that is installed clears every other site's record of its
    port, since the install proves that the port was free. Two profiles
    through one SSH host share one session, which the process that listens
    cannot tell apart, and a leftover record of the one made it read the
    other's forward as its own.
  - `cluster tunnel close` and `cluster disconnect` for a site whose
    remembered port another site's forward holds answer `ready`: the site
    has no forward of its own there, and the answer says whose forward
    holds the port. `disconnect` clears the registered endpoint as before.
  - Not settled by this: the site's own forward is not opened on another
    port in the same invocation, and two sites whose own ports are the same
    cannot be connected at once. Where the process that listens cannot be
    read, this site's own leftover record with its master alive still stands
    first, and the other site's server can then still be adopted. So it can
    for two profiles through one SSH host whose records both name the port
    because an earlier version installed the later forward. A listener that
    no SteerLab record names is still adopted where a SteerLab server
    answers through it. None of this was run against a real SSH session.
- **`cluster controller adopt` says where to look when the endpoint is what
  refused.** Where a forward is up and what answers through it is not this
  site's server, the adoption is refused. The reason said "the endpoint
  answered with a different identity", also of the engine's own 503 (this
  site's server, saying that a setting is not configured), and the repair
  said to confirm the job id or to start another controller, though the
  queue showed the job running and the site had its host record. The reason
  is now "what answers at the endpoint is not this site's server in working
  order", with what answered, and the repair names `cluster status` for the
  `tunnel` and `serverHTTP` layers first, and the check of the job id after.
  Its command names the site's id, also where the site was named by its
  display name (as does the repair of `environmentFileChanged`). The state,
  the exit code, and the code are unchanged, and so is every other refusal
  of the verb. The reference
  lists the answers that refuse, which now include one that is not HTTP, a
  redirect, and a request to sign in.
- Tests added for behaviour of this release's cluster verbs that no test held:
  the three-second cap on the pause before a site is read a second time, a
  second reading that goes on to the next step, a failure made from the
  second reading and not the first, the words about a queue that may not
  show a job yet (a controller job's, and not said of a bootstrap), the
  choice among several other sites' forward records, and the two spellings
  of a path under `/tmp` and `/etc`. No command's answer changed.

- **An engine's refusal of a managed request reads as the engine wrote it.**
  The engine's science routes (`/api/science/…`) stage, plan, and submit a
  managed request, export its evidence, clean up after it, and coordinate a
  fitting round or a campaign. They refuse with a code, a sentence, and a
  repair. Both clients now report such a refusal as `refused`, with the
  engine's code as `error.code`, the engine's sentence as `error.reason`, and
  the engine's repair as `error.repairAction`. The exit code is 65 on the
  Python client and on the Mac with `--json`; the Mac without `--json` exits
  1, as it did. 0.9.24 did this only for a refusal about a lens. For any
  other code, the Python client reported `runnerRefused` (exit 65) with the
  engine's whole answer quoted as JSON text inside the reason, and the Mac
  reported a failed command (`verbFailed`, exit 70 with `--json`) that quoted
  the raw answer and did not carry the engine's repair. In the Mac app, the
  sheets that make these requests now show the engine's sentence and its
  repair.
  - **A refusal the engine sends as 403.** An engine in the runner role
    answers a workbench-only science action with 403 and a code
    (`workbench_required`). The Python client took every 403 for a token
    problem and reported this one as `runnerUnauthorized` (exit 64) with a
    repair about the token, not as `runnerRefused`. A 403 that names a code
    on these routes is now the engine's refusal, as above: exit 65, with the
    engine's own repair. A 403 that names no code is still about the token.
  - **If a script matches on the code.** This applies to `science-stage`,
    `science-plan`, `science-submit`, `science-export`, `science-fetch`,
    `cleanup-plan`, `cleanup-apply`, and a `science-call` to one of these
    routes. Where a script matched `runnerRefused` on the Python client or
    `verbFailed` on the Mac, match the engine's code as well
    (`diagnosticTransportRefused`, `scientificExecutionRefused`, or the more
    specific code the engine gives). An answer that names no code keeps the
    code it had. On the Python client a coded refusal no longer has
    `result.runnerDetail`: what it held is now `error.code`, `error.reason`,
    and `error.repairAction`, and `result.status` and `result.url` say which
    answer of which engine it was.
  - **What reads as it did.** An answer that names no code, a missing or
    stale token (401), and an engine failure (5xx) are reported as before, on
    both clients. So is every route outside `/api/science/`.

- **A site profile change reaches the site, or is reported as not applied**
  (public issue #18). A site that has been bootstrapped once has an
  environment file (`~/steerlab-cluster.env`), and the bootstrap script keeps
  a file that is already there. `steerlab-cli cluster bootstrap plan` printed
  "install" all the same, `cluster bootstrap apply` reported "bootstrap ok",
  and `cluster bootstrap status` and `cluster plan` called the environment
  valid because the file could be sourced. So a profile change, such as a new
  storage role, never reached the site, and nothing said so.
  - **The plan compares.** `cluster bootstrap plan` reads the installed file
    and compares it with the profile's render. It says that no file is
    installed (the render will be installed), that the file is identical to
    the render, or that the file differs and will be kept. It no longer says
    "install" for a file it will keep.
  - **The difference is shown.** For a file that differs, the plan lists the
    variables only the site sets, the variables only the profile sets, and the
    variables both set to different values, with both values and the profile
    field that declares each. A value is shown as `<masked>` when its
    variable's name contains `TOKEN`, `SECRET`, `PASSWORD`, `PASSWD`,
    `CREDENTIAL` (or `CRED`), `KEY`, `PASS`, `PWD`, or `AUTH`, in any case;
    when the value itself has the shape of a common credential (an API-token
    prefix, a private-key header, a password or a long token inside a URL, a
    `Bearer` or `Basic` header, a flag such as `--token`, `--password`,
    `--secret`, or `--api-key` with its value, or a long
    run of hexadecimal or base64); and when the value holds a secret-like
    `NAME=` of its own. Masking recognizes shapes and is not a detector: a
    credential with none of them, under an ordinary name, is shown to the
    person who asked. Masking is liberal on purpose: a masked value still has its name
    and its field printed. A line is compared only when it is one plain
    `export NAME=value` and nothing follows the value; every other line is
    counted and said to be uncompared, and none of its text is shown. Two
    values are said to agree only when a shell would give the variable the
    same value. The JSON envelope carries the same comparison as
    `environmentFile`.
  - **No value of the installed file is kept on the Mac.** The file is read
    into memory, compared, and dropped. The difference, with its values, is
    shown to the person who asked, in the text and in the `--json` document.
    What is written to disk (the operation record of a plan and of an apply)
    names each variable that differs and its profile field, and holds no
    value from either side.
  - **A reviewed replacement.** `cluster bootstrap plan --replace-env-file`
    plans to replace a file that differs. Applying that plan's hash replaces
    the file and keeps the old one beside it, as `<the file>.previous-<first 8
    hex of its SHA-256>`, with the old file's mode. If the installed file
    changed after the plan, the apply is refused as `environmentFileChanged`,
    the file is left as it was, and the repair is to plan again. Without the
    flag, no apply replaces a file. A symbolic link is never replaced, because
    the file is kept by something else: a replacement of one is refused as
    `environmentFileIsLink`, and a plan that keeps it says that it is a link
    and where it points. A plan is issued only when the bootstrap script's own
    dry run reports the same outcome for the file as the plan states. A
    controller that is already running keeps the environment it started with
    until it next starts.
  - **An apply that says what happened.** A finished apply's message says what
    became of the environment file (installed, unchanged, kept, or replaced),
    and its envelope carries each step's state from the script's own report as
    `bootstrapSteps`. A file that differs and was kept leaves the site `ready`
    with the advisory `environmentFileKept`, which names the variables and
    gives both repairs. An apply that replaced the file and then failed a
    later step says that it replaced the file, and where the old file is kept,
    in its message, in its repair, and in the text output. An apply whose job
    is still pending says nothing about the file yet.
  - **One job, one plan.** On a Slurm site an apply follows a job that is
    already submitted. It now follows only a job submitted for the plan whose
    hash it is given: a job recorded for another plan is refused as
    `bootstrapJobForAnotherPlan`, before anything runs, naming the job and how
    to follow or cancel it. Applying with the pending job's own plan hash
    follows that job to its result and closes the record, even after the
    profile has changed and that plan is no longer the current one. A resume
    submits nothing and pushes nothing, whichever plan the job was submitted
    for. Its message says that the result is that job's, and it does not
    call the file the profile's render unless the job's report names the
    current render. Where the bootstrap is a scheduler job, `cluster ensure`
    follows a pending job in the same way when its bootstrap rung is not yet
    satisfied, and a plan of its own is applied by a later invocation. When
    the job it followed succeeds, its message says that the bootstrap step
    followed a job this invocation did not submit. A job that has finished
    is not pending: the invocation that reads its verdict closes the record.
    A job the site had in flight that this Mac has no record of is followed,
    and the message says that it was adopted and was submitted earlier, so
    what it says about the environment file is that job's run, and what such
    a job installed is `unknown` unless its report names the current render.
    A job that ended without recording its exit, and that the scheduler no
    longer remembers, is read as gone, so its record closes too. Before, the
    job helper on the site read the scheduler's "Invalid job id" as no
    answer, and such a record stayed open for good. The helper reads it so
    only for a job it submitted more than five minutes ago, since a
    scheduler cannot have forgotten a younger one, and only once `cluster
    push` has put this release's helper on the site.
  - **A failed bootstrap under `cluster ensure` is a failure.** When its
    bootstrap step ran and failed, `ensure` answered `planned`, exit 0,
    "apply the reviewed plan", and pointed at a repeat. It now answers
    `failed` (exit 70) with the step's own message and an `error`: the code
    `bootstrapApplyFailed`, or the code of a refusal the run reported, such
    as `environmentFileChanged`, and a repair. For `bootstrapApplyFailed`
    the repair says to find the cause first and where the job's log is; for
    a refusal it is the refusal's own. Both end with the command to repeat
    and what a repeat does. The answer names no next action. A repeated
    `ensure` with the bootstrap permission submits a new bootstrap job after
    a failed one, so a repeat is now a decision made with the failure in
    view. A job that is still pending when the poll ends is a wait, as
    before. Every other step of `ensure` and of `cluster connect` that runs
    and fails is reported the same way: see the entry "`cluster ensure` and
    `cluster connect` report a step that ran and failed as a failure",
    below.
  - **A file that is installed and does not source.** `cluster bootstrap
    status`, `cluster plan`, and `cluster ensure` no longer call such a site
    "absent" or say "apply the reviewed plan", since an apply keeps the file.
    They say that a file is installed and does not source, and that the repair
    is to correct it on the site or to replace it through `cluster bootstrap
    plan --replace-env-file`.
  - **Drift is reported.** `cluster bootstrap status`, `cluster status`,
    `cluster diagnose`, `cluster plan`, and `cluster ensure` compare the
    installed file with the render. A file that differs is a warning on a new
    `environmentFile` layer, with the advisory `environmentFileDrift`. It is
    not a failure, and it blocks nothing.
  - **The profile can declare what a site needs.** `environment.extraExports`
    is an ordered list of name and value for variables no other profile field
    declares, such as `STEERLAB_MAX_LOADED_MODELS`. They are rendered after the
    profile's own variables. A name another field declares is refused, and the
    refusal names the field. A name that is a secret's is refused: one whose
    `_`-separated components include `TOKEN`, `SECRET`, `PASSWORD`, `PASSWD`,
    `CREDENTIAL`, `KEY`, `PASS`, or `PWD`. A name that ends in `_PATH`,
    `_FILE`, or `_DIR` says where a secret is kept and is accepted, so
    `HF_TOKEN_PATH` and `TOKENIZERS_PARALLELISM` can be declared and `HF_TOKEN`
    cannot. The plan never tells a person to declare a name the profile
    refuses: it says that the profile does not carry that variable and that a
    replacement drops it from the file. A leading `~/` in a value is rendered
    as `$HOME/`, unless the entry is `literal`. The render is checked with
    `bash -n` when a plan is made, so a value with an unclosed `$(` or quote
    is refused at the plan (`environmentRenderInvalid`). Both engines decode
    and render the field, and a profile without it renders and hashes as it
    did.
  - **The 0.9.24 lens library on a site that was already bootstrapped.** The
    0.9.24 upgrade note said that a site has a lens library once its profile
    declares a `lensLibrary` folder and its engine is started again. On a site
    that was already bootstrapped that also needed a hand edit of the
    environment file, because the apply kept the old file. `cluster bootstrap
    plan --replace-env-file`, then the apply of that plan, is now the reviewed
    way.
  - **If a script reads the output.** The `message` of `cluster bootstrap
    plan` and of `cluster bootstrap apply` changed for every SSH site, in
    every state: it now ends with a sentence about the environment file
    ("bootstrap plan ready for review — …", "bootstrap ok — env … ; …"). A
    script must not test either message for equality: match on `state`,
    `error.code`, `environmentFile.state`, and `environmentFile.disposition`.
    A plan made with `--env-file <other path>` is now refused
    (`environmentFileChanged`) when that file and the file the bootstrap
    script acts on are not the same file. The new codes, each with its state
    and exit code:
    `environmentFileChanged` (`failed`, 70; a plan or an apply),
    `environmentFileUnreadable` (`failed`, 70),
    `environmentFileUnverifiable` (`failed`, 70; the site has no sha256 tool),
    `environmentFileIsLink` (`blocked`, 64 at a plan; `failed`, 70 at an
    apply), `environmentFileIsDirectory` (the same),
    `environmentFileReplaceNeedsRender` (`blocked`, 64),
    `environmentRenderInvalid` (`blocked`, 64),
    `bootstrapPlanDisagrees` (`blocked`, 64),
    `bootstrapScriptOutdated` (`blocked`, 64),
    `bootstrapJobForAnotherPlan` (`failed`, 70, as `operationInProgress` is),
    `bootstrapApplyFailed` (`failed`, 70; `cluster ensure`, whose bootstrap
    step ran and failed, which used to answer `planned` with exit 0; the
    environment-file codes above reach `ensure` the same way),
    and, from `cluster sites import`, `extraExportNameDeclared`,
    `extraExportNameSecret`, `extraExportNameInvalid`,
    `extraExportNameRepeated`, and `extraExportValueInvalid` (`blocked`, 64).
    `bootstrap.sh --force` no longer replaces a file when it is given
    `--env-file-from`: it is a usage error there (exit 64), and
    `--replace-env-file` with `--env-file-sha256` and
    `--expect-installed-env-sha256` replaces it. On
    the manual path, with no `--env-file-from`, `--force` means what it did.
    The script's report line gains `envFileOutcome` (`installed`, `unchanged`,
    `kept`, `replaced`, and, when the step refused or failed, `changed`,
    `unverifiable`, `unreadable`, `isLink`, `isDirectory`, or `failed`),
    `envFileInstalledSha256`, `envFileRenderSha256`, `envFilePrevious`, and
    `envFileLinkTarget`, and a file that is already
    identical to the render is now reported as `"envFile": "ok"` where it was
    `"skipped"`. Its dry run reports `"envFile": "skipped"` for a file that
    will be kept, where it reported `"planned"`, and exits 1 when it is asked
    to plan a replacement of a file that is not the one named. A directory at
    the environment-file path is a failure of the step, where the render used
    to be moved into it. In the Mac
    app's cluster setup, "Rewrite existing environment
    file" is now "Replace existing environment file": its dry run shows the
    difference, and its real run replaces only the file the dry run compared.
    Deploy the engine to the site (`cluster push`) before planning a
    replacement: an engine from 0.9.24 or earlier does not know the flag, and
    the plan says so.

- **`cluster validate` names its warnings, and `cluster controller logs
  --json` carries the lines** (public issues #19 and #20). Both verbs knew
  more than they said. `cluster validate` answered "profile validate passed
  with 5 warning(s)", with the layer `profileValidation: warn (5)` and an
  empty `advisories`, in text and in JSON. `cluster controller logs` printed
  the log's lines in text and left them out of the JSON envelope.
  - **Every warning and every failure of a validation is named, with its
    repair** (#19). The message lists the checks (`profile validate passed
    with 2 warning(s): transfer, quotaCommand`). `advisoryDetails` is new: one
    object for each finding, with the engine's check name as `code`, a
    `severity` (`warning` or `failure`), what was found as `message`, the
    repair as `repairAction`, the `layer` that reported it, and a `path`
    where the check is about one. `advisories` carries the same findings as
    sentences, and the text output prints each as an `ADVISORY:` line. The
    same holds on every verb that runs the validation and reports the layer:
    `cluster status --refresh`, `cluster diagnose`, `cluster ensure`, and
    `cluster connect`. (`cluster plan` does not run the validation, so from the command line
    its layer is `notRun` and it has no finding to name.) The two
    environment-file advisories of issue #18 are entries of `advisoryDetails`
    too, with the layer `environmentFile` and the codes `environmentFileDrift`
    and `environmentFileKept`.
  - **The repairs are the engine's.** `steerlab-server profile validate` now
    gives a repair with every check that does not pass: `repair` on the check
    in the `--json` form, and a `repair:` line under the check in the text
    form. `GET /api/profile/validate` returns the same report, so it carries
    `repair` too, and `repairRoute` where the repair ends with the route
    below. Where the repair is a change to the site profile, it names the
    field as a profile's JSON spells it (for example
    `scheduler.slurm.requiredHeaders`), the environment variable the field
    is rendered as, and how the change reaches the site: export the profile,
    edit it, import it with `--force`, read the difference `cluster bootstrap
    plan` shows, and, because an environment file already on the site is
    kept, plan again with `--replace-env-file` and apply that plan. A test
    changes each named field in a committed profile and reads the variable
    out of the renderer, so a field name is never a guess. The Mac asks for
    the `--json` form, and fills in the site's id where the engine could
    only write `--site <id>`: in the envelopes, in the setup wizard's list of
    checks, and in the transcript an operation keeps. Against an engine
    older than this release the findings are still named, each without a
    repair; the message says that the engine names none, whether the
    validation passed or failed, and so does a sentence at the end of
    `advisories` on every verb that reports the layer.
  - **A repair can be carried out as it is written.** The repair for a
    missing token gives a command that writes a token only where the token
    file is missing or empty, so it cannot replace a token the Mac already
    holds; it says to run `cluster connect` afterwards, which imports the new
    token, and what to do when the check was run in a shell that had not
    sourced the site's environment file. The controller job's own refusal to
    listen without a token, which is in the job's log, gave a command that
    replaced a token that was there. It now says which it found: a token file
    that the environment file does not export, for which it gives the line to
    add and says to make no new token, or no token file, for which it gives
    the same command as the repair above. The repair for an undeclared GPU
    vocabulary says to delete the older `gpuTypes` and `gpuVRAMGB` keys from
    an exported profile, which are then filled from `gpus`; left in place,
    empty, they stayed empty. That repair and the one for undeclared required
    headers say how the variable is written where the environment file is
    kept by hand. A lens library folder that cannot be written has a repair
    for each way that happens (a file at the path, a file above it, a folder
    that cannot be written, a folder that may not be created) where it had
    `mkdir -p` for all four.
  - **Two warnings said something that was not true, and two asked for
    nothing.** The transfer warning read "set STEERLAB_TRANSFER_METHOD for
    bulk artifact movement". Setting a method other than `http` makes the
    engine and both clients refuse to move bundles, evidence, and lens files
    over HTTP, which is how they move when nothing is declared. The warning
    now says that, and its repair says to leave the method undeclared, or to
    set `policy.transferMethod` to `http` to put that on record. `http` now
    passes the check; before, the check looked for a program named `http`.
    The authentication warning ("cluster profile should use token or
    external auth") was raised on every site, because the site's environment
    file never sets the mode: the controller job always runs in token mode,
    and `serve` chooses it by default. With the mode not set, the `auth`
    check now passes and says so. It still warns for a mode set to `none`,
    for a word that is not a mode, and for `STEERLAB_DEV_OPEN_LOOPBACK`.
    `steerlab-server profile show` prints its auth warning in those cases
    and in no other: the warning and the check are now one finding, where
    `profile show` went on warning on every cluster site. The
    `assetRoot` check warned wherever no asset folder was declared, and the
    engine needs none: it now passes and says so. The site in the issue had
    five warnings; the same site now has three (`slurm:requiredHeaders`,
    `transfer`, and `quotaCommand`), and a site that declares those passes
    with none, which no cluster site could do before.
  - **The service role is checked.** `profile validate` fails, with a
    repair, for a `STEERLAB_SERVICE_ROLE` other than `runner` or `workbench`
    (the new check `serviceRole`). The engine refuses to start with such a
    role, and the validation had stopped saying so. For the same reason the
    command `steerlab-server profile validate` fails, with the check
    `capabilities` and a repair, when the engine cannot build the description
    of itself that every client asks for (an upload limit that is not a
    number, for one). The check is in the report only when it fails.
  - **The four scheduler-command checks have the same names at every site.**
    They were named for the command that was looked for (`slurm:sbatch`, or
    `slurm:<wrapper>` at a site that declares one). They are now
    `slurm:submit`, `slurm:query`, `slurm:accounting`, and `slurm:cancel`,
    and the message names the command.
  - **Output that cannot be read is never reported as a pass.** The report
    is found among the lines a login shell prints. A banner line that is a
    brace, a brace after the report, and a line from another stream landing
    among the report's lines used to hide it, and with exit code 0 the
    answer was `pass` with no warnings. Each of those is now read. Where the
    output truly cannot be read (a report cut short), the answer is the
    client's own finding, with the last lines of the output and a repair:
    `profileValidateUnreadable`, a warning, when the command exited 0 (the
    engine found no failure, and its warnings are not known), and
    `profileValidateDidNotReport`, a failure, when it did not. A report that
    lists a failed check fails the validation whatever the exit code, and an
    error beside a report that lists none is `profileValidateExitedNonzero`.
    Only the engine's own report is taken for the report: an object a banner
    prints is not, and when the output holds more than one, the last is read.
    An older engine's text lines are read as a report only with the engine's
    closing count line, so one `OK` line from a banner is not a pass.
  - **A failed validation under `cluster ensure` is reported as one.** The
    answer said that the profile "has not been validated … yet", beside
    `profileValidation: notRun`, of a validation that had just run and
    failed, and it was `planned` with exit 0. It now answers as `cluster
    validate` does: `failed` (exit 70) with `error.code` `validateFailed`,
    the layer `fail (N)`, the validation's own message, each failure with
    its repair, and an `error.repairAction` that points at those repairs.
    `cluster connect` answers the same way. A validation that passed with
    warnings is not a failure. (See the entry on `ensure` and `connect`,
    below.)
  - **The log's lines are in the envelope** (#20). `cluster controller logs
    --json` carries them as `logLines`, oldest first, with `logLineCount`,
    beside `logPath`. It carries the last 200 lines, and `logTruncated` says
    whether the log holds earlier ones: the verb reads 201 lines to find
    out (`command` shows `tail -n 201`), drops the oldest when all 201 come
    back, and says in `message` that earlier lines are in the file only
    then. The text output prints the same lines the envelope carries. A log
    that cannot be read says in `message` what `tail` said. The log is read
    between two marker lines that the command prints around it, and each of
    its lines carries a prefix that the site adds and this Mac removes
    (`command` shows the whole remote command). A line without the prefix is
    neither carried nor counted: one that `ssh` prints of its own, such as a
    banner or a notice about a host key, and one that a login script prints
    on the other stream, which can arrive between the markers. Such a line
    would otherwise make `logLineCount` one too many, and `logTruncated`
    true for a log of exactly 200 lines. The log's path is written for the
    site's shell as an environment file's is, so a workspace root that
    begins `~/` and holds a space is found. A line ends at its newline, and
    one carriage return before the newline is not part of it. A log whose
    lines end CR LF came back as one line, and a log whose last byte is a
    carriage return, as a progress line with no newline yet leaves it, could
    not be read. The same holds for every command this Mac runs for a
    `cluster` verb, whose output is split into lines the same way.
  - **`--follow --json` is refused.** Following prints lines until it is
    interrupted, so it cannot be one document: the pair held a caller until
    the session ended and then gave it nothing to parse. It is now refused
    at once (`followWithJSON`, exit 64), and the repair is the command to run
    instead: the same verb without `--follow`, repeated to read newer lines.
    `--follow` without `--json` streams as it did.
  - **The same defect in three other places.** `remote logs <job-id>`
    without `--tail` printed the job's log and answered `--json` with the job
    id alone: the envelope now carries `result.lines` (the last lines
    streamed, at most 1000), `result.lineCount`, and `result.truncated`.
    `remote chat` printed the reply and answered `--json` with the variant's
    path alone: the envelope now carries `result.completion`. When either
    stream fails partway, the answer is the error, and it does not carry the
    lines or the text that had already been printed. The first `cluster`
    verb to run on a machine moves the older site stores into the Sites
    registry and says what it moved; with `--json` that sentence went to
    stderr only, and it is now also the first entry of `advisories`.
  - **`cluster diagnose --redact` redacts what a finding quotes.** It did
    not redact `advisories` at all. It now redacts them and
    `advisoryDetails`, and replaces whole, wherever they occur in the
    report, the path each finding is about (`<runRoot path>`) and the
    storage roots the site's profile declares (`<storageRoots.run>`). A
    site's storage is rarely under `/home`, `/Users`, `/scratch`, or `/work`,
    which were the only places an account name was looked for. That rule
    also stops a name at the punctuation after it, where it used to take a
    backtick, a parenthesis, or a full stop with the name, and it leaves a
    component that begins with `$` as written, because that is a variable
    and not a name. In the `environmentFile` block of a redacted report,
    every `value`, `siteValue`, and `profileValue` is the string
    `<redacted>`, whether or not it was masked: a value that differs from
    the profile is not one of the profile's declared paths, so no rule about
    paths can be relied on to find an account name in it. The names, the
    profile fields, the digests, and the counts stay. `linkTarget` and
    `previousFile` are replaced whole (`<environmentFile.linkTarget>`,
    `<environmentFile.previousFile>`), in the block and, where they are
    absolute paths, wherever a sentence quotes them. So are the file's own
    path when it is written out in full (`<environmentFile.path>`, or the
    drift finding's `<environmentFileDrift path>` when the file differs) and
    the bootstrap prefix, the folder whose `bin/steerlab-server` the
    validation runs (`<bootstrap prefix>`). A path that is none of these, is
    not a declared storage root or a finding's path, and is not under one of
    those four roots is not redacted; nor is a command that a finding
    quotes, such as a declared quota command.
  - **An environment file whose path holds a space is found.** `cluster
    validate` and `cluster controller start` did not find an `--env-file`
    path that begins `~/` and holds a space: one wrote the path bare, so the
    shell on the site split it at the space, and the other quoted it whole,
    so the home folder was not expanded. Every command that names the file
    on the site now writes the path the same way: the home folder expands,
    and the rest is quoted.
  - **If a script reads these.** Exit codes and `error.code` values are
    unchanged, except for the new refusal above and for a validation that
    fails under `cluster ensure` or `cluster connect`, which now exits 70
    (see the entry on those two commands, below). `cluster validate`'s
    `message` continues after the count, so match its beginning; on a failure
    its `error.repairAction` now points at the failures' own repairs. When
    the command did not run to a report, its message reads "profile validate
    exited N, and its output could not be read as a report (its output
    ended: …)". Its `changed` is now `false`: a validation reads the site
    and changes nothing, and it reported `true` whenever it passed.
    `advisories` is still an array of strings, and verbs that left it out
    can now carry it. In a plan, the `validate` step's `reason` for a
    validation with warnings lists the checks after the count. `remote
    logs` without `--tail` ends its message with the line count. In the
    engine's text form, a line that begins with `     repair:` follows a
    check that did not pass, and one sentence about changing a profile field
    can come before the two counts, which are still the last line. In the
    engine's report: `auth` and `assetRoot` are `ok` where they were `warn`
    (above); `serviceRole` is a new check; the four scheduler-command checks
    are renamed (above), and their `ok` message is `<command>: <path>` where
    it was the path; the check named `transfer` has a new message; the
    `lensLibraryRoot` message says which way the folder cannot be written
    and no longer ends with an instruction, which is now its repair; and the
    messages of `slurm:gpuTypes`, `slurm:requiredHeaders`, and `quotaCommand`
    name the profile field by its whole path.

- **A `science` command reads a path from the folder it was run in, and a
  refusal's repair is about what went wrong** (public issue #21).
  - **Paths on the Mac.** `steerlab-cli science input-plan
    requests/<name>/request.json`, run from the workspace folder where the
    file was, was refused with "No such file or directory". The Mac command
    line hands this work to its Python helper, which runs in a temporary
    folder, and it handed the path over as typed. A path typed on a `science`
    command line is now read from the folder the command was run in, unless
    it is absolute, as it always was on the Python client. This covers the
    request file of `science input-plan` and `science package`, the archive
    `science import` reads, and the archive `science package --archive`
    writes (a relative one used to be written into that temporary folder and
    lost). The files the Mac reads itself were already read from there: the
    settings file of the policy verbs and of `--settings`, the corpus
    specification of `science corpus-preview`, and `--answers`. The help of
    each of these verbs now says that the path is relative to the current
    directory, or absolute. Every other path a `science` verb takes (a probe,
    a policy, a roster, a report, a `--destination`) is read from the
    workspace folder, as before.
  - **How a path is read.** On both clients a relative path is the current
    directory joined to what was typed. Two dots are left for the system to
    resolve, so a path through a symbolic link (`link/../request.json`)
    names the file `ls` shows, and an archive is written where the system
    resolves its path. `~` is the home folder, and follows `HOME` when that
    is set. The Python client now expands `~` in these paths (it used to
    read a folder named `~`), and reads these files as UTF-8, with or
    without a byte-order mark (it used the locale's encoding).
  - **A file that is not there.** On both clients, a file named on a
    `science` command line that is not there is reported in words, with the
    path as it was typed and the full path that was looked for: "No request
    file was found at requests/pilot/request.json (looked for at …)". It
    answers `notFound` (exit 66), as a missing file does everywhere else on
    the command line, with the code `inputFileNotFound`, or
    `inputFileUnreadable` for a folder, a pipe or a device, a file that may
    not be read, or a settings, corpus specification, or answers file that
    is not text. (A request file is read as JSON, so one that is not text is
    "not valid JSON", `diagnosticTransportRefused`, exit 65.) The repair says
    what to give; for a request file, the path `science publish` printed. A
    pipe or a device is refused without being opened. `runner science-plan`
    and `runner science-submit` on the Python client answer the same for a
    request file that is not there or cannot be read, where they answered
    `usage` (exit 64) with Python's `[Errno 2]` sentence. For a request file
    that is not valid JSON those two keep `usage` (exit 64), with the
    sentence that names the file. Where an engine's own route finds the file missing
    and the client relays its answer (`runner science-call`), the code is
    `inputFileNotFound` and the exit is the relayed refusal's, 65.
  - **Repairs that fit.** Every refusal in this family that named no repair
    of its own carried one sentence, about keeping the originals of a remote
    archive until custody verifies. That sentence now stays on the commands
    it is about: `science import`, `science verify-custody`, `science
    custody`, and the commands that stage, export, fetch, and clean up
    through an engine. Elsewhere the repair is about the command that was
    asked. A command line that lacks something names it ("science package
    needs --archive and --plan-sha256."), and a missing or empty plan hash
    says which review gives it ("Run `science input-plan <request.json>`,
    review what it shows, and pass its planSHA256 as --plan-sha256."). A
    request, settings, corpus specification, or answers file that is not
    valid JSON says which file, and where in it. A reason no longer starts
    with Python's `[Errno 2]`.
  - **If a script matches on the code or the exit.**
    - A file that is not there, or cannot be read. On the Python client it
      was `diagnosticTransportRefused` with exit 65 (exit 64 for the request
      document of `runner science-call --request`), and is now
      `inputFileNotFound` (or `inputFileUnreadable`) with exit 66. On the
      Mac with `--json`, the request file and the import archive were
      `diagnosticTransportRefused` with exit 65, and are now
      `inputFileNotFound` (or `inputFileUnreadable`) with exit 66. The
      settings, corpus specification, and answers files were `notFound` with
      exit 66: the exit is the same, and the code is now `inputFileNotFound`
      (or `inputFileUnreadable`). The Mac without `--json` exits 1, as it
      did.
    - A policy settings file that is not valid JSON (`science policy-review`,
      `policy-publish`, `policy-attach-review`, `policy-attach`) answered
      `probeArtifactRefused` with a sentence about a probe. It now answers
      `diagnosticTransportRefused`, as the other files do. The exit was 65
      and is 65.
    - On the Python client, a roster or a qualification record that does not
      validate (`science sae-check`, `sae-show`, `sae-pin-plan`, `sae-pin`)
      answered `verbFailed` with exit 70. It now answers
      `diagnosticTransportRefused` with exit 65, as the Mac does.
    - On the Python client, `runner science-stage`, `science-export`,
      `science-fetch`, `science-call`, `cleanup-plan`, and `cleanup-apply`
      given too few arguments or flags answered `diagnosticTransportRefused`.
      They now answer `usage`. The exit was 64 and is 64.
    - On the Mac with `--json`, a flag given twice on a `science` verb, or
      on one of the `setup` and `remote` verbs that read their arguments the
      same way, answered `verbFailed` with exit 70. It now answers `usage`
      with exit 64, as the Python client does.
    - The sentence of a usage error on these verbs changed on both clients:
      it now names what is missing. A script should match the code `usage`,
      not the sentence.
    - The engine's workspace route, `POST /api/science/workspace/{action}`.
      Its status is 409 for every refusal, as before. A `requestFile` or an
      `archivePath` that is not there now answers the code
      `inputFileNotFound` (or `inputFileUnreadable`), where it answered
      `diagnosticTransportRefused`. Policy settings that are not valid JSON
      answer `diagnosticTransportRefused`, where they answered
      `probeArtifactRefused`. A roster or a qualification record that does
      not validate (`sae-check`, `sae-show`, `sae-pin-plan`, `sae-pin`)
      answers 409 with `diagnosticTransportRefused` and the action's repair,
      where it answered `500 Internal Server Error`.
    - The Mac's local web service, on the same path. A `requestFile` or an
      `archivePath` that is not there answers `404 Not Found` with the code
      `inputFileNotFound` (or `inputFileUnreadable`), where it answered
      `409 Conflict` with `diagnosticTransportRefused`. A relative
      `requestFile` or `archivePath` answers `400 Bad Request` with `usage`.
    - Every other refusal keeps its code and its exit.
  - **The engine's workspace route says what the command lines say.** `POST
    /api/science/workspace/{action}` runs the same local actions, so it now
    gives the same sentence and the same repair, chosen by the action that
    was asked: custody on the custody actions, and the action's own repair
    elsewhere. A file that is not there is told to give its full path. A
    relative path there is still read from the engine's working directory.
    No other route of the engine changed: the routes that stage, plan,
    submit, export, and clean up send what they sent.
  - **A caller that is not a command line has no current directory.** The
    Mac app and the Mac's local web service reach the same actions. A
    relative `requestFile`, `archivePath`, or `fromWorkspace` from either is
    now refused before anything runs, naming the field and asking for a full
    path. Before, the web service's `package` with a relative `archivePath`
    answered success and the archive was lost.

- **`cluster ensure` and `cluster connect` report a step that ran and failed
  as a failure.** Both commands take the steps a site still needs, in order.
  When a step ran and failed, they answered from the plan made before that
  step: `planned`, exit 0, the reason the step had been needed, and the next
  action `cluster ensure`. A push whose `rsync` exited 23 answered "no server
  payload is deployed at this site [payload: absent]", and a script that did
  as it was told repeated the failure for good. They now answer `failed`
  (exit 70), in the text output and with `--json`.
  - **What the answer carries.** `message` is the step's own sentence, and
    `step` names the step. `error.code` is the step's own code where it has
    one, and otherwise the code the single-step verb gives the same failure,
    where that verb gives one.
    `error.reason` is the message. `error.repairAction` is the step's own
    repair where it has one, with the site's id in the commands it names,
    and otherwise a sentence that says where to look. It ends with the
    command to repeat, which is the one that was typed (`cluster ensure`
    with its target and permission flags, or `cluster connect`), with the
    words "with any other option this invocation was given", and with what
    a repeat does for that step. The answer has no `nextAction` and no
    `retryAfterSeconds`. The operation record keeps the code and the repair.
  - **The codes.** Each is `failed`, exit 70, under both commands:
    `pushCodeFailed` (the payload path is blank, the payload does not verify
    against its manifest, or `rsync` failed); `bootstrapPlanFailed` (the dry
    run failed), or the code of the plan's own refusal, such as
    `environmentRenderInvalid`, `environmentFileIsLink`,
    `bootstrapPlanDisagrees`, or `environmentFileChanged`;
    `bootstrapApplyFailed`, or the code of a refusal the run reported, as
    the entry for issue #18 describes; `validateFailed` (a check failed, or
    the validation did not report); `controllerStartFailed` (the submission
    failed, or printed no job id); `controllerEndedBeforeServing` (the step
    was not taken, because the controller job this Mac last recorded ended
    before serving; see the item on such a job, below);
    `bootstrapApplyFailed` and
    `controllerStartFailed` again, where the step reported success and the
    site does not show its result (see the item on a bootstrap or a
    controller submission, below); `tunnelOpenFailed` (the forward could not
    be opened: a port something else holds, a port held by a forward of the
    Mac app that points somewhere else, a stale forward that could not be
    cancelled, or an `ssh -O forward` that failed); and
    `registerConnectionFailed` (the token was read from the site and the
    Keychain did not take it, the server refused the stored token, something
    answered that is not this server in working order and that waiting does
    not change, the URL cannot be used, or the registration could not be
    saved).
    `cluster connect` has no permission to push, to apply a bootstrap, or
    to submit a controller, so the steps it runs, and can now fail at, are
    the bootstrap plan, the validation, the forward, and the registration.
  - **A failed validation.** A validation that ran and failed under `ensure`
    or `connect` is `failed` (exit 70) with `validateFailed`, as it is under
    `cluster validate`. Its findings are in `advisories` and
    `advisoryDetails`, as before, and `error.repairAction` points at their
    repairs. Before 0.9.25 it was `planned` with exit 0. A validation that
    passed with warnings is not a failure, and that includes the client's
    own warning `profileValidateUnreadable`.
  - **A message says what the command said.** `cluster push` answered
    "rsync exited 23 — is the ControlMaster still alive?", `cluster
    controller start` answered "sbatch did not report a job id (exit 1) —
    check partition/walltime/account for this site", and `cluster controller
    stop` answered "scancel exited 1 — the job may already be gone": an exit
    code and a guess. Each message keeps those words and now ends with the
    last line the command printed that says anything ("… Its output ended:
    sbatch: error: Batch job submission failed: Invalid account or
    account/partition combination specified"). The same holds for `cluster
    controller start --render-only`, for a bootstrap dry run that failed
    ("dry run exited 1"), for a bootstrap that ran on the SSH host and named
    no failed step ("bootstrap exited 2"), for a bootstrap submission, and
    for the push of the rendered environment file, in the single-step verb
    and under `ensure`. A line that has the shape of a credential is not
    quoted, and the message says that it was left out. The read of the
    token file quotes nothing, because what that command prints is the
    token.
  - **A lost SSH session is said as that.** Exit 255 is the exit code `ssh`
    gives for a failure of its own, so a command that ends with it most
    likely did not fail on the site: the session was lost. Where a step's
    command ends with it, the message says "The SSH session to the site was
    lost, most likely: 255 is the exit code ssh gives for a failure of its
    own." Under `ensure` and `connect` the repair is then about the session:
    check it with `cluster auth status --site <id>`, authenticate again with
    `cluster auth open --site <id>` where it is not alive, and repeat. Where
    the session is alive, the command itself ended with 255, and the message
    says how its output ended. This holds
    for the bootstrap step too, whose repair used to say to correct the
    site or the profile. For a controller submission that was cut off, the
    repair also says to look in the site's queue for a job that was queued
    and not recorded, and to record it with `cluster controller adopt`,
    because a repeat that finds none recorded submits another.
  - **Four outcomes that are not failures have an answer of their own.**
    Each used to answer `planned`, exit 0, with the next action `cluster
    ensure`, and a repeat answered the same for as long as it was asked.
    None carries `error`. The next action of each is the command that was
    typed (`cluster ensure` or `cluster connect`), and `nextAction.detail`
    says what to do.
    - *A server that asks for a token where none is stored.* At the
      registration, a server that asks for a bearer token (HTTP 401) while
      this Mac holds none for the site answers `needsHumanAuthentication`
      (exit 10) at `registerConnection`, with `nextAction.requiresHuman` and
      no `retryAfterSeconds`, because nothing changes by waiting. This is a
      site reached directly: an SSH site's token is read from the site. The
      message says that the server asks for a token and that none is stored.
      The detail names the act: save the token in the Mac app (select the
      site in the Compute menu, choose Edit for it in the same menu, enter
      the token in the "bearer token" field, and press Connect), then repeat
      the command from a terminal a person is at. The app saves the token in
      the Keychain under the name the command line reads. The detail also
      says that pressing Connect makes that server the app's active machine,
      and that the first read of a token another program saved may bring up
      the Keychain's own prompt, which a person has to allow. Where a token
      is stored and could not be read, the answer says only to repeat the
      command from a terminal a person is at and to allow the read. The
      command line has no verb that stores a token.
    - *An endpoint that does not answer.* At the registration, an endpoint at
      which nothing answers at the connection (refused, timed out, reset), or
      at which what answers says to come back later (HTTP 408, 429, 502, and
      504, and a 503 that is not the engine's own), answers
      `degraded` (exit 13) with `retryAfterSeconds` 15. The message says that
      the server did not answer and may still be starting, and the detail
      says where to look if a repeat keeps answering the same.
    - *A step that reported success and is asked for again.* Where a step ran
      in this invocation and reported success, and the plan made after it
      asks for the same step again, the answer is `degraded` (exit 13) with
      `retryAfterSeconds` 15 at that step. The usual case is a forward that
      was opened onto a server that does not answer yet. The message names
      the step, the plan's reason, and the step's layer with what it reads
      now. For the forward, whose own layer reads `up`, it names the
      `serverHTTP` layer and its reason. The detail says that a repeat runs
      the step again, and what that does. The step is still not run twice in
      one invocation. This is the
      answer for the push, the bootstrap plan, the validation, the forward,
      and the registration, whose repeat costs nothing on the site. The
      bootstrap apply and the controller submission do not wait: see the
      next item.
    - *The Mac app's forward, pointing at this site's server.* See the item
      on the Mac app's forward, below.
  - **A bootstrap or a controller submission that reported success and is
    asked for again is a failure.** Every run of these two steps submits a
    scheduler job (or, for a bootstrap on the SSH host, runs the whole
    bootstrap again). A wait with an interval would tell an unattended
    caller to repeat, and each repeat that still found the site as it was
    would spend another job. So the same sequence answers `failed` (exit 70)
    with `bootstrapApplyFailed` or `controllerStartFailed`, no
    `retryAfterSeconds`, and no `nextAction`, where it answered `planned`,
    exit 0. Before the failure the site is read a second time, after a pause
    of at most three seconds, because the view of a site can be late: a
    queue may not show yet the job it has just taken, and a login node may
    not show yet a file that a compute node wrote. Where the second reading
    no longer asks for the step, the command goes on as the plan says. For
    the bootstrap the failure is a job that ended with an ok verdict on a
    site whose environment file does not source at either reading. For the
    controller it is a job that the queue shows as ended, or does not show
    at all, at both readings. Where the queue does not show it at all, the
    message ends "the queue may not show job N yet". The message names the
    step, the job, the plan's reason, and the layer with what it reads. The repair says to read the layer with `cluster status`
    first; that a repeat goes on without running the step where the layer now
    shows the step's result; and, where it does not, to find out why before
    a repeat, from the bootstrap job's log and status file or from `cluster
    controller logs`, because a repeat submits another job. For a controller
    job that ended on its own, or that the queue does not show, a repeat
    submits nothing (the next item), and the repair says that starting the
    next controller is a person's decision, with `cluster controller start`.
  - **`ensure` submits no controller job to replace one that ended before
    serving.** A controller job that died at startup was submitted again by
    every repeat of `cluster ensure --allow-controller-start`. One invocation
    saw the new job queued and answered `pending`, the next found it ended
    and submitted another, and no invocation said `failed`. A script that
    repeats `ensure` until it answers `ready` spent one job on every round.
    `ensure` and `connect` now answer `failed` (exit 70) with
    `controllerEndedBeforeServing`, no `retryAfterSeconds`, and no
    `nextAction`, with `--allow-controller-start` or without it, and submit
    nothing. A repeat answers the same and submits nothing, until a person
    starts a controller. (For a job that nobody saw end, that holds until
    its time limit has passed since it was recorded.) A step that comes
    before the controller is still answered first: a push or a bootstrap
    that lacks its flag is exit 11, a step that fails is that step's
    failure, and the message of either ends "; behind that step, …" with
    the controller's sentence (as does `error.reason`, for a failure).
    - *Which job.* The one that the command line's records on this Mac name
      last, where no `ensure` or `connect` on this Mac saw it running with
      this site's server answering, and one of these holds: the queue shows
      that it ended on its own (`FAILED`, `OUT_OF_MEMORY`, or `COMPLETED`);
      an `ensure`, a `connect`, or a `controller stop` on this Mac saw it so
      before the queue forgot it; or the queue does not show it, nothing is
      recorded of how it ended, `cluster controller stop` did not end it
      from this Mac, and its time limit cannot have passed since it was
      recorded.
    - *The repair is a person's decision*, and says so about the person and
      the agent, and not as steps for whoever reads it: an agent stops, and
      shows the person the answer and what `cluster controller logs`
      prints. The person corrects the cause, and starts the next controller
      with `cluster controller start`. That verb submits one job because it
      was typed, and its answer now says which job the new one replaces.
      `ensure` then goes on from that job.
    - *`cluster controller logs` reads the job's error file too.* A
      controller job writes what stops it at startup (an environment file
      that is not found, a token that is not exported, a server that does
      not start) to `steerlab-serverd.<job>.err`, beside its log, and the
      verb read the log alone, which for such a job holds a line or two,
      or none.
      It now reads the end of both. `--json` carries the error file's lines
      as `errorLogLines`, with `errorLogPath`, `errorLogLineCount`, and
      `errorLogTruncated`; the text output prints them after the log's,
      under a line that names the file. Where the log is read and the error
      file cannot be, the answer is `degraded` (exit 13) with the log's
      lines. `--follow` follows the log alone.
    - *`cluster controller logs` does not ask again for a file that will
      not come.* A job that never began to run (one cancelled while it was
      queued, one the scheduler could not launch) writes neither file, and
      a job started by hand may write no error file. A file that was not
      there was read as one that could not be read, so the answer for such
      a job was `degraded` (exit 13) with `retryAfterSeconds` 15 on every
      repeat. The site's shell now says that a file is not there, before
      `tail` is run. A log beside an error file that is not there is
      `ready` (exit 0) with the log's lines. Where the log is not there,
      the queue is read once: a job that has ended, or that the queue does
      not show, is `ready` (exit 0) with no interval, and the message says
      that a repeat finds no more; a job that is waiting in the queue is
      `pending` (exit 12) with `retryAfterSeconds` 30; a job that runs
      makes its output file as it starts, so it began to run moments ago or
      writes somewhere else, or the site's file system is late in showing
      the file, and the answer is `ready` (exit 0) with no interval and
      says that one repeat a minute later settles the first of these, where
      a wait would have been repeated for as long as the job ran; a job on
      its way out (`COMPLETING`, `STAGE_OUT`) is `ready` too; and where
      the queue could not be read, or does not yet show a job recorded
      seconds ago, the answer is `degraded` (exit 13) with
      `retryAfterSeconds` 15, as before. These answers carry
      `schedulerState` and `schedulerReason` where the queue showed the
      job. A file is said to be not there only
      where the nearest folder above it that is there can be searched: a
      file under a folder the account may not search, at any depth, is
      still one that could not be read. A site profile that declares no
      workspace storage root does not say where the job writes, so the
      verb reads nothing on the site and answers `blocked` (exit 64),
      naming the two files; it handed the profile's sentence about the
      folder to `tail` as a path, and answered `degraded` on every repeat.
    - *Started again as before*, with `--allow-controller-start`: a job that
      served and then ended; one that the queue shows, or that an `ensure`,
      a `connect`, or a `controller stop` on this Mac saw, ended at its time
      limit, cancelled, preempted, or on a node that failed; one that
      `cluster controller stop` ended from this Mac; one that may have run
      to its time limit; and one that a record written before this release
      first named. A job that something outside it ends at startup on every
      attempt is therefore still followed by a new job on each repeat, and
      so is one that serves, is seen serving, and then ends, every time.
    - *A job that is there under another word gets no second controller.*
      The queue can show a job as `SUSPENDED`, `STOPPED`, `REQUEUED`,
      `RESIZING`, `STAGE_OUT`, or under another word that is neither queued,
      running, nor an end. Such a job was read as one that had failed:
      `ensure` asked for `--allow-controller-start` (exit 11), with the flag
      it submitted a second controller beside the first, and `cluster
      controller start` did the same. Now nothing is submitted beside it.
      `ensure` and `connect` answer `pending` (exit 12) at the
      `controllerWait` step, with or without the flag, and say that `cluster
      controller stop` ends the job where a new one is wanted. `cluster
      controller start` answers `pending` (exit 12) and submits nothing, and
      `cluster controller status` answers `pending` (exit 12), where it
      answered `failed` (exit 70). The `controller` layer reads "in the
      queue (<job> <word>)". A word this build does not know is read the
      same way, so a new scheduler word never licenses a second controller.
      The queue's line is a state word, of letters and underscores, and
      then the separator: a line that is anything else (a login banner in
      front of the answer) is passed over. An answer that has lines and no
      such line, or two such lines that give different states, is a queue
      that could not be read, and not a job, so no controller is submitted
      and no stop is recorded over it. That answer shows the first line
      that came back, or the two lines that differ.
      `REVOKED` is read this way too: it is a federated job's copy that a
      sibling cluster took over, and not an end.
    - *`cluster controller stop` reads the queue before it stops a job*,
      because `scancel` exits with zero for a job that has already ended.
      A job that was queued, running, suspended, or held is recorded as
      stopped here. A stop over a job that had already ended answers
      "controller job <job> had already ended (<state>) before the stop;
      nothing was cancelled", records how it ended, and does not make
      `ensure` start another after a job that ended on its own. A stop over
      a job the queue does not show reads the queue once more after the
      stop, and where it does not show the job then either, says that, and
      records no stop. A stop
      over a job the queue shows as `COMPLETING` or `STAGE_OUT` (a burst
      buffer's stage-out, which starts when the job completes) answers
      "controller job <job> was already ending (<word>) before the stop;
      nothing was cancelled", and the queue is read once more after the
      stop for how the job ended. Where the queue could not be read before
      the stop, or did not show the job, it is read once more after it: a
      job it shows as
      `CANCELLED` is "cancelled controller job <job>; …", and one it shows
      under another end word is "…; a job that a stop ends reads CANCELLED,
      so nothing was cancelled". A job the queue did not show before the
      stop and shows as `COMPLETING` or `STAGE_OUT` after it is "the queue
      did not show controller job <job> before the stop, and it shows the
      job as <word> after it, which does not say how the job ended; these
      records do not say that the stop ended it". Every answer that says
      nothing was cancelled, and every answer for a job the queue did not
      show before the stop and does not show after it as `CANCELLED` or as
      still there (queued, running, or under another word that is neither
      an end nor `COMPLETING` or `STAGE_OUT`), carries `changed: false`,
      where it carried `true`, and does not begin "cancelled controller
      job". Where neither reading
      says how the job ended, the answer says so, and that `ensure` judges
      the job by what the queue shows next; after a first reading that
      could not be read, that answer still begins "cancelled controller
      job" and carries `changed: true`, because the cancel command ran and
      nothing that was read says that the job was not there. A job that
      ends on its own between the reading and the stop is recorded as
      stopped.
    - *`cluster controller stop` runs the cancel command the site profile
      declares* (`scheduler.slurm.commands.cancel`), as the engine does for
      its own jobs. It ran a literal `scancel`, so a site that wraps the
      command had its wrapper ignored. A profile that declares none runs
      `scancel`, as before. The declared command is one executable, by name
      or by path, as the engine accepts for its own cancel command; one
      that is anything else, that begins with `-`, or whose last name is
      `.` or `..`, is not run, and the stop answers `failed` (exit 70).
    - *`cluster controller start`, `cluster controller stop`, and `cluster
      controller adopt` take the site's lifecycle lock*, which `ensure` and
      `connect` hold while they run. While another of these holds it they
      run nothing on the site and answer `failed` (exit 70) with
      `operationInProgress`. They took no lock, so a `controller start`
      beside an `ensure` that was submitting a controller, or beside
      another `controller start`, could submit a second one, and an
      adoption recorded while an `ensure` was running stood in front of the
      job that `ensure` then submitted. The refusal, from these verbs and
      from `ensure` and `connect`, names an operation only where a record
      shows one running. It named the newest unfinished record, which can
      be an `ensure` that ended waiting days ago, and "(unrecorded)" where
      there was none. `controller stop` takes the lock before it reads
      which job to stop.
    - *A job recorded seconds ago that the queue does not show yet is not
      read as ended* by `cluster controller start` and `cluster controller
      status`. A queue can be late in showing a job it has just taken. The
      start read such a job as one that had ended and submitted a second
      controller, and the status answered `failed`. For 60 seconds after
      the records first name a job, both answer `degraded` (exit 13) with
      `retryAfterSeconds` 15 where the queue does not show it, and the
      start submits nothing. A job that was stopped from this Mac, or seen
      ended, is not waited for.
    - *A record that cannot be saved is a failure.* `ensure` and `connect`
      ignored a save of their operation record that failed, so a controller
      job or a bootstrap job that was submitted and not recorded was lost
      in silence, and a repeat that did not know of it could submit
      another. Where the record cannot be written at the start, nothing is
      run on the site. Where it cannot be written after a step, or at the
      end, the invocation stops, and the answer is `failed` (exit 70) with
      `storeUnwritable`, whose reason names the job and says how to record
      it (`cluster controller adopt`) before a repeat. `cluster controller
      start` answers the same way for the record of its own submission,
      and so do `cluster controller adopt`, which answered "recorded
      controller job <job>" with nothing recorded, and `cluster controller
      stop`, which answered "cancelled controller job <job>" with no stop
      recorded: its failure says what the stop did.
    - *A time limit among the controller's extra `sbatch` options is the
      one a job is judged by.* A job that the queue no longer shows, and
      that nobody saw end, is taken to have run to its time limit once that
      limit has passed. The limit was read from the header's `--time`
      alone. A `--time` or `-t` in `controllerJob.extraSbatch` comes after
      it in the script, and `sbatch` takes the last value, so that is the
      limit now.
    - *The queue's reason word is carried as `schedulerReason`*, a new
      optional field of the `--json` answer, for any controller job the
      queue shows: `NonZeroExitCode` or `TimeLimit` beside `FAILED` or
      `TIMEOUT`, as well as `Resources` beside `PENDING`. It was read with
      the state and carried for a queued job alone, inside the message.
      `None`, the queue's word for no reason, is not carried, and neither
      is the reason of a job that is answered under another word than the
      queue's (`COMPLETING` as `RUNNING`, `CONFIGURING` as `PENDING`).
      `diagnose --redact` passes the reason through the rules the message
      goes through. In the text output the job's line reads "scheduler job
      N STATE (Reason)". Where an answer carries no state for the job, that
      line names the job alone. It read "scheduler job N state unknown", which was said of a
      job the queue had answered about (one it no longer shows), and of a
      job that had just been submitted.
    - *Where else it shows.* The `controller` layer reads "ended before
      serving (<job> <state>)", or "ended before serving (<job> not in the
      queue)". In a plan the `controllerStart` step has the gating label
      `withheld` and asks for no permission flag. `cluster plan`, `cluster
      status`, and `cluster diagnose` give this answer where `ensure` would,
      with the same sentence.
      Where that step is the plan's next one, or stands behind a validation
      the verb did not run, `cluster plan` answers `failed` (exit 70) with
      the same code and repair, and `cluster status` and `cluster diagnose`
      answer `failed` (exit 70) with the next action `cluster controller
      logs`. Where another step comes first, they answer for that step,
      and name the controller behind it. Their state for such a step is
      their own, as before, and can differ from `ensure`'s: `cluster
      status` and `cluster diagnose` judge with every flag and take no
      step, so a push that lacks its flag, or a validation that failed, is
      `planned` (exit 0) for them, where `ensure` answers 11 or 70, and
      `cluster plan` answers 11 for a flag it lacks, as `ensure` does.
      `cluster controller
      status` answers `failed` (exit 70) for such a job, with the same next
      action; for one that the queue no longer shows it answered `planned`
      (exit 0), with the next action `cluster controller start`.
    - *What the records do not know.* Only the command line on this Mac
      records that a job was seen serving. A job that served while no
      `ensure` or `connect` ran here reads as never seen serving, and where
      the queue shows it ended on its own, or forgets it before its time
      limit has passed, the answer is this failure until `cluster
      controller start` starts the next one. So does a job that was ended
      from outside while nothing on this Mac was looking, once the queue
      has forgotten it. The reference lists the other such cases (§3.9.1).
  - **An endpoint that answers as something else is a failure.** At the
    registration, an answer that is not the engine's description of itself,
    and that waiting does not change, answers `failed` (exit 70) with
    `registerConnectionFailed`, where it answered `planned`, exit 0. That is
    any HTTP status other than 401, 408, 429, 502, and 504 (a 403 among
    them, with or without a token stored), the engine's own 503, a 2xx that
    is not the engine's description, an answer that is not HTTP, a redirect
    that does not end or leads nowhere, and an answer that asks for a
    sign-in. The engine's own 503 is a `{"detail": …}` body whose detail
    names one of the engine's settings (`STEERLAB_…`). Any other 503 is the
    wait. The message is the sentence it had, with what answered: the status
    and the body on one line, or the engine's detail, which for a 503 says
    what is not configured, and for the 403 of a peer that is not on
    loopback says that the server has no authentication configured. A body
    that holds the token the probe sent, or has the shape of a credential,
    or holds a `NAME=` whose name looks like a secret, is not quoted. In a
    `{"detail": …}` body, one kind of name does not count for that last
    test: a setting of the engine's own (`STEERLAB_…`) that is not a
    secret's name, as `STEERLAB_AUTH_MODE` is. The
    repair says where to look: for
    a site whose controller is a job, `cluster status` and `cluster
    controller logs`; for another SSH site, `cluster status` and the server
    on the site; for a site reached directly, the URL in the site profile
    and the server at it. A host name that cannot be found, and a secure
    connection or a certificate that was not accepted, are the same failure,
    and their repair points at the URL in the site profile.
  - **A token matter is HTTP 401 only.** A 403 was taken for a refused
    token: with a token stored the answer was "the endpoint rejected the
    stored bearer token", and with none stored it would have been "save the
    token". The engine answers 401 for a missing or wrong token. Its 403 is
    a refusal for another reason (a peer that is not on loopback where the
    server authenticates nothing, a host header, a cross-site request), and
    a proxy's 403 is the proxy's. A 403 is now the failure above, with its
    body. The observation and the plan follow the same rule: behind a 403
    the `bearerToken` layer stays `present` or `absent` and reads `rejected`
    only for a 401, the plan's reason does not say that the token was
    rejected, and on an SSH site the stored token is not replaced from the
    site. Where no token is stored, the site's token is still read, stored,
    and shown to the endpoint, behind a 403 as behind a 401: a refusal is a
    server that answered. The forward step adopts a forward behind a 401 or
    a 403 as before.
    Its sentence now says that a server answers through the forward and
    refuses a request made without a token, and "server identity verified"
    is kept for the engine's description of itself.
  - **A 2xx proves the identity only where it is the engine's description.**
    The probe took any JSON object in a 2xx answer for the engine's
    description, so `{}` from something else at the endpoint proved the
    identity, the endpoint was registered, and the site read `ready`. A 2xx
    is now the description only where it carries `serverVersion` as a
    string, which every released engine sends. Any other 2xx is something
    else that answered: the failure above at the registration, and
    `identityMismatch` in the `serverHTTP` layer.
  - **On an SSH site, something else answering behind the forward is that
    failure.** The observation turned every answer that is neither the
    identity nor a refusal into `unreachable` and dropped what answered. The
    plan then asked for the forward to be repaired, the forward step
    cancelled the forward and installed it again, and the command answered
    `planned`, exit 0, on every repeat. The observation now keeps what
    answered (the `serverHTTP` layer reads `identityMismatch (HTTP 404: Not
    Found)`). The forward step still settles whose listener it is, and
    leaves a forward that is not at fault as it is. The registration step
    then answers `registerConnectionFailed` at `registerConnection`, as on a
    site reached directly, from what the observation got. It does not ask
    such an endpoint again, reads no token from the site for it, and stores
    none, so the answer is the same with a token stored or without one, and
    whether or not the site's token can be read.
  - **A registration that could not be saved is a failure.** The last step
    saves the endpoint it verified. A save that failed was not noticed: the
    command said that the endpoint was registered and answered `ready`, and
    the next command found no registration. It now answers `failed` (exit 70)
    with `registerConnectionFailed`, and the message says that the
    registration could not be saved, with the error's words. The file is
    named by its last path component, and never by its whole path.
  - **The Mac app's forward is told from a port nobody can account for.**
    The app and the command line each open a forward for an SSH site, and
    each adopts the other's when a SteerLab server answers through it. Where
    nothing answers through the listener and the command line has no record
    of the forward, the answer was "close whatever holds the port", whoever
    held it. `ensure`, `connect`, and `tunnel open` now read the forward the
    app has recorded as its own, and never change it.
    - *When the record is believed.* The app keeps its record until it
      closes the forward itself, so a record can outlive its forward. It is
      believed only where the SSH master for its host is alive (`ssh -O
      check`, which asks the control socket on this Mac) and no other site's
      command-line record whose own SSH master is alive names the port. This
      command line's own record is believed, for a forward that is left as
      it is, only where its master is alive too.
    - *The forward points at this site's server.* Where nothing answers
      through it, the server is most likely still starting: `ensure` and
      `connect` answer `degraded` (exit 13) with `retryAfterSeconds` 15, say
      that the forward is the Mac app's and that the server behind it does
      not answer yet, and adopt the forward on a repeat once the server
      answers. Where something else answers through it, the forward is left
      as it is, and the registration says what answered.
    - *The forward points somewhere else.* `ensure` and `connect` answer
      `failed` (exit 70) with `tunnelOpenFailed`. The message says where the
      forward points, and the repair is an act in the app: Disconnect in the
      connection menu, the toolbar menu that shows the connection's state.
      Where the forward goes through another site's host, the message says
      that it serves another site, and the repair says that Disconnect ends
      the app's connection to that site through it.
    - *No record that can be believed names the port.* The same failure. The
      message no longer says "close whatever holds the port", because what
      holds such a port is usually an SSH session's forward. It says to find
      what listens on the port first, and, where it is an SSH session's
      forward, to cancel that forward and leave the session open. Where
      another site's command-line record names the port, the message says
      that, and where that forward points.
    - *`cluster tunnel open`* answers a forward it could not open as before
      (`degraded`, 13), with the same messages, and names the act in the app
      as its next action where the forward points somewhere else. That
      answer has no `retryAfterSeconds`: a person has to act, and waiting
      changes nothing. A forward that is up and was left as it is, because
      what answers behind it is not this site's server, is `ready` (exit 0),
      and the envelope carries an advisory, in `advisories` and in
      `advisoryDetails` (layer `serverHTTP`, code `identityMismatch`,
      severity `warning`), whose repair is to run `cluster connect`.
    `ensure`, `connect`, and `tunnel open` never cancel the app's forward,
    and no answer of theirs tells anyone to close an SSH session or to end a
    process. `cluster tunnel close` and `cluster disconnect` do close the
    forward to a site, whoever opened it, as they always did: they cancel it
    by its specification, and the app's forward for the same site has the
    same one.
  - **What is unchanged.** A wait and a boundary are not failures. These
    answer as they did: the SSH login needed (`needsHumanAuthentication`,
    10); a permission flag missing (`needsApproval`, 11); a controller job
    that is queued, or running and not yet published (`pending`, 12); a
    scheduler that could not be read (`degraded`, 13); another operation in
    progress (`operationInProgress`); a bootstrap job still pending when the
    poll ends (`planned`, 0); and a token that cannot be read from the site
    yet (`planned`, 0). No state, exit code, or `error.code` of a single-step
    verb changed: `cluster push`, `cluster bootstrap plan`, `cluster
    bootstrap apply`, `cluster validate`, `cluster controller start`,
    `cluster controller stop`, and `cluster tunnel open` answer as before,
    apart from what their messages now add, and the advisory `cluster tunnel
    open` carries for a forward it left as it is. `cluster tunnel open` still
    answers a forward it could not open as `degraded` (13) with no `error`,
    and `cluster bootstrap plan` still answers some refusals as `blocked`
    (64); under `ensure` and `connect` both are `failed` (70). `cluster
    status`, `cluster plan`, and `cluster diagnose` keep their states and
    exit codes, apart from what they and `cluster controller status` answer
    for a controller job that ended before serving (the item above). What
    their `serverHTTP` and `bearerToken` layers read for a
    403, and for something else that answers, is in the items above.
    `cluster controller adopt` refuses, with `controllerAdoptionUnverified`
    as before, where a forward is up and what answers through it is not this
    site's server. It kept a sorting of its own that never made that answer,
    so the refusal was never reached and the job was recorded.
  - **If a script reads these.** `cluster ensure` and `cluster connect` exit
    70 with `state` `failed` where they exited 0 with `planned`, whenever a
    step ran and failed. A loop that repeats `ensure` until it answers
    `ready` must stop on `failed` and read `error`: a repeat before the
    cause is corrected fails the same way, and after a failed bootstrap, or
    a controller submission that was cut off, it submits another job. A
    loop that passes `--allow-controller-start` on every round gets `failed`
    (70) with `controllerEndedBeforeServing` once the job it submitted has
    ended before serving, where every round used to submit another job. It
    must stop there: starting the next controller is a person's decision,
    and an agent shows the person the answer and starts no controller
    itself. The messages of `cluster push`, `cluster controller start`,
    `cluster controller stop`, `cluster bootstrap plan`, and `cluster
    bootstrap apply` continue after the words they had, so match their
    beginning, or match `error.code`. (`cluster controller stop` begins
    "cancelled controller job" only where it carries `changed: true`. Over
    a job that had already ended or was already ending, over one the queue
    did not show before the stop and does not show after it as `CANCELLED`
    or as still there, and over one the queue shows after the stop under
    an end word that is not `CANCELLED`, it says what the queue showed, and
    that nothing was cancelled or that the records do not say that the stop
    ended the job. Read `changed`, and `schedulerState` for how the job
    ended.)
    `cluster controller logs` ends its message with what it read of the
    error file, and answers `degraded` (exit 13) where it read the log and
    could not read the error file. For a log that is not there it carries
    no `logLines`, and answers `ready` (exit 0), `pending` (exit 12), or
    `degraded` (exit 13) by what the queue shows of the job: repeat it only
    where the answer carries `retryAfterSeconds`. On a site whose profile
    declares no workspace storage root it answers `blocked` (exit 64),
    where it answered `degraded` (exit 13). For the outcomes above that are
    not failures, the two commands exit 10 or 13 where they exited 0 with
    `planned`. Exit 10 at the
    `registerConnection` step has no `retryAfterSeconds`, and a repeat
    answers the same until a person has saved the token: a loop must stop
    there too. Exit 13 is repeated after `retryAfterSeconds`, and is never
    given where a repeat would submit a job. A registration that could not be
    saved exits 70 where the command exited 0 with `ready`.
    In the text output, a next action that needs a person is marked "(a
    person must act)" where the act is not the SSH login; every such action
    used to be marked "(a human must authenticate)". A 403 at the
    registration no longer reads "the endpoint rejected the stored bearer
    token": match `error.code`, which is the same. `cluster tunnel open` has
    no `retryAfterSeconds` where the Mac app's forward points somewhere
    else, and its message for a listener that no record names has new words
    after "no SteerLab forward record names it", and other words where
    another site's command-line record names the port. In the `layers` of every
    verb that reports them, `serverHTTP` can now read `identityMismatch
    (<what answered>)`, where it read `unreachable`, or `reachable` for a 2xx
    that is not the engine's description. `bearerToken` reads `present`
    behind a 403, where it read `rejected`.


## [0.9.24] — 2026-11-11

- **A site keeps each lens once, and a request can refer to it** (public
  issues #13 and #14). The converted file of a lens for a large model is
  several gigabytes. A managed request carried that file in its archive, so
  the archive could be larger than a site accepts in one upload (#13), and
  every request left another copy of the lens on the site (#14).
  - **The site's lens library.** An engine can keep converted lens files
    outside any workspace, once each, filed under the file's own SHA-256 (a
    lens record's `converted.sha256`). `GET /api/capabilities` reports it as
    `lensLibrary` (`available` and `partMaxBytes`). New routes under
    `/api/lens-library/` say what the library holds, receive a lens in
    parts, check the whole file before it is kept, take a file that is
    already on the site, and register a lens's record in the engine's lens
    store. An entry is created once and never edited, and there is no delete
    verb. The library is a cache of bytes. The workspace stays the source of
    a lens, with its record and its qualifications, and anything a site
    holds can be sent again.
  - **Sent once, in parts.** `steerlab-cli remote lens-push <lensID>`
    (`steerlab runner lens-push` on the Python client) verifies the lens's
    converted file against the hash its import recorded, then sends it in
    parts that follow its layers. Each part is checked against its own hash,
    no part is larger than the engine's `partMaxBytes` (its upload limit,
    and never more than 256 MiB), and the site hashes the whole file before
    it keeps it. The verb then registers the lens's record on the site,
    where a record the site already has gains any qualification it lacks.
    Run again after an interruption, it sends only what the site still
    lacks. When the site already holds the bytes, nothing is uploaded, and
    the record is still registered.
  - **What a site holds.** `lens-status <lensID>` says whether the site
    holds the lens and has its record, and only reads. A runner-role engine
    answers the read of one lens's record, so the verb says the same there.
    When the site's library has an entry under the lens's hash that a newer
    SteerLab wrote, which this engine cannot use, the verb says that, and
    the result carries `newerEntry`.
  - **A site that moves large files with its own tool.** With `lens-push
    <lensID> --adopt <path on the site>`, the site checks a copy that its
    own transfer tool placed beneath the engine's run root, and keeps it.
    Nothing is uploaded, and the copy is left as it is.
  - **A request refers to its lens.** `science input-plan` and `science
    package` take `--lens-reference` on both clients. The lens's converted
    file is still verified on the researcher's machine. It is then left out
    of the archive, and the plan and the archive name it by its hash
    (`libraryLenses`). The engine refuses to stage or admit the request
    unless its library holds every lens named, hashes the library's file
    once on the queued job, and reads the lens from the library and from
    nowhere else. A lens the site does not hold is refused by name
    (`lensNotInLibrary`), with the repair: send the lens with `lens-push`,
    then stage the request again. Both clients report that refusal as the
    engine gave it, with its code, its sentence, and its repair. A lens
    whose record does not name its converted file in its own lens folder, or
    does not name the lens as its folder does, cannot be referred to
    (`lensNotReferable`). A request packaged without the flag has the plan
    and the archive it had before, byte for byte, and runs on any engine.
  - **One lens, one name.** A custom lens is named from the files that were
    reviewed (`custom-lens-` and part of their hash). The same import gives
    the same lens ID in any workspace and on any machine, and importing the
    same files again finds the lens that is there instead of making another.
    A repeated import puts back a converted file that is missing, unless the
    machine's own lens library holds it, and refuses, without overwriting
    anything, when that file is there with other bytes. A lens imported
    before this release keeps the name it has, and is found by its files. An
    SAE decoder import still gets a fresh ID each time.
  - **A lens in a second workspace.** `science lens-copy <lensID> --from
    <workspace directory>` copies a lens into the current workspace under
    the same name and record. It reviews first, and writes only with the
    digest the review shows. On macOS the copy is a clone that uses no extra
    disk space, where the file system allows one.
  - **Where a site keeps its library.** A site profile names the folder as
    `constraints.storageRoots.lensLibrary`, which sets
    `STEERLAB_LENS_LIBRARY_ROOT` for the engine and the jobs it starts. Name
    permanent storage with room for several gigabytes per lens, not scratch
    that is purged. With no folder declared, only an engine in the runner
    role that runs its work on its own machine, such as `steerlab runner
    serve`, has a library, beside its own records. A workbench engine, a
    deployment that runs its work through Slurm, and an engine inside a
    scheduler job have none until a folder is declared, because an engine
    never guesses a folder on cluster storage. `steerlab runner serve`
    honours the variable as its shell declares it: a folder, or empty for no
    library. `profile validate` says whether a declared folder can be
    written.
  - **A lens fitted on the site stays there.** When a `jlens-fit` or
    `jlens-fit-merge` job ends on an engine with a library, the engine
    converts the fit as an import would and keeps those bytes, so that a
    `lens-push` of the imported fit finds them there and uploads nothing. A
    fitting round keeps its merged lens, not its shards. Only the bytes are
    kept. Importing the fit is still the researcher's reviewed step, and
    that import is what gives the lens its record. The job's result says
    whether the lens was kept (`lensLibrary`), and a failure to keep it
    never fails the fit.
  - **Importing a lens where it was sent.** An engine that was sent a lens
    holds its record and no import receipt. Importing the same files in that
    engine's workspace finds that lens when it has the name its files give
    it, as every lens imported with this release has. The import then writes
    nothing, makes no second copy of the bytes the library holds, and leaves
    the site's record as it is. For that answer the engine does not convert
    the files again. It answers on the record that was sent, and what that
    rests on is the sender: the client verified its own converted file
    against that record before it sent either. A lens that kept an older
    name is not found this way. Importing its files on the engine makes a
    second lens there, under the name the files give, with its own copy of
    the bytes.
  - **Reading a lens's record.** The engine's lens list and its read of one
    lens's record now answer strict JSON. A record that holds a number that
    is not finite (a qualification's check that could not be scored records
    NaN) is read with null there, as it is sent to a site. Before, both
    reads failed for such a record.
  - **Uploads.** The Mac streams an upload from its file and no longer reads
    the whole archive into memory. An upload now waits up to an hour for the
    engine's answer, on both clients. An upload that the engine refuses as
    too large says that a lens can be sent once with `lens-push` and
    referred to with `--lens-reference`.
  - **Engines with no library.** Both clients read `lensLibrary.available`
    first. Where it is not true, they refuse `lens-push`, and the upload of
    a request that refers to a lens, before anything is sent, and say why in
    the same words. A request that names no lens goes to any engine,
    whichever way it was packaged.
  - **Upgrade notes.** An engine from before this release has no lens
    library, so package requests without `--lens-reference` until the engine
    is updated. A cluster site has no library until its profile declares a
    permanent `lensLibrary` folder (not purged scratch) and its engine is
    started again with the environment rendered from that profile.
  - **Known limitations.** `steerlab run` retries its upload once after a
    transport error, so an engine that never answers now costs two uploads
    and up to two hours before the command fails. A finished fit's
    `nextStep` still says "add this fit to the lens library" for importing
    the fit into a workspace; "lens library" otherwise means a site's. On an
    engine whose run root is not `<root>/runs`, a managed request that was
    not staged still reads lenses from `<root>/runs/jlens-lenses/`, and so
    does not see a record that `lens-push` registered. A staged request
    carries its lens's record and is not affected. On a machine whose
    environment names a lens library that holds a lens's bytes (a site
    engine's own workspace), a repeated import leaves the file in the
    library, so `lens-push`, `lens-status`, `lens-copy --from`, and
    packaging run from that workspace still report the file missing. Work
    from the researcher's workspace.

## [0.9.23] — 2026-11-09

- **Panels pass on what a seat says, not what it thinks** (public issue #15).
  - **Answers, not reasoning.** A thinking seat's turn is split into its
    reasoning and its answer. Other seats, `{{outputs.<label>}}`, and
    contract inputs read only the answer, and endpoints and the voice lint
    are read from it. An endpoint notes `markerInReasoning` when the
    reasoning also wrote the marker.
  - **When in doubt, nothing is passed on.** A turn whose reasoning a token
    limit cut off, that stopped before its reasoning finished, or that has a
    reasoning tag where the answer should be passes nothing on, and its
    `reasoningStatus` says why. Whether the reasoning block opened in the
    prompt is read from the prompt each turn rendered.
  - **A seat's own reasoning.** A panel may declare `includeOwnReasoning` to
    show each seat its own earlier reasoning. It is off by default, as chat
    templates drop earlier turns' reasoning.
  - **Thinking and its budget.** A thinking seat gets the study's
    `reasoningMaxTokens`, and a baseline seat now follows the study's
    `reasoningEffort` (before, it never thought). A seat cast with an agent
    that asks to think is taken to think unless a probe of its template says
    it cannot.
  - **Temperature.** A seat may declare its own `temperature` in the panel.
    Every other seat runs at the study's, and an agent file's temperature is
    never used. `verify` names a seat temperature that equals the study's
    (`seatTemperatureChangesNothing`), and the seed rule reads each seat's
    temperature.
  - **Records.** Every thinking turn records its `reasoningStatus` and,
    when it has one, its `reasoning`. Every turn records its
    `reasoningEffort`, `reasoningMaxTokens`, `temperature`, and
    `temperatureSource`. The results export adds `reasoning`,
    `reasoning_status`, and `withheld_text` columns.
  - **Older engines.** Both clients refuse to send a panel that would run
    differently to an engine without `remoteStudy.panelAnswerRouting`, and a
    bundle that plays such a panel requires `panel-answer-routing-v1`. A run
    an older engine started is not resumed or merged under the new rule
    where that changes what its seats read.
- **An agent's own thinking level** (public issue #16). An agent file can
  now store `reasoningEffort`, checked against the model's chat template by
  the rule a study's `set-sampling --reasoning-effort` uses. A study runs
  the agent at that level, in an agent arm and in a panel seat alike. A
  level the older thinking switch cannot say (`on`, `low`, `medium`, or
  `high`) reaches the template even with no reasoning budget, and records
  stamp the level the template rendered (`agentReasoningEffort` on an arm's
  records, `reasoningEffort` on a panel turn, where a turn played as
  thinking never records `off`). `qwenThinkingEnabled` reads
  as before, and a file whose two fields disagree is refused.
  - **The study keeps the budget and the temperature.** A study whose own
    effort is off may declare `reasoningMaxTokens` when an attached agent
    arm, or an agent cast in one of its panel's seats, thinks. The budget
    reaches only the arms and seats that think.
  - **Promotion.** New promoted agents carry the thinking level their sweep
    ran at.
  - **The app's agent editor** replaces the "Qwen thinking mode" switch
    with a picker of the levels the model's chat template accepts (or, with
    no probed record, is assumed to accept).
- **Agents made by hand** (public issue #17). `agent create`, on both
  clients, makes an agent from a pinned model revision, one adapter, any
  steering vectors at chosen layers and strengths in residual-norm units, a
  thinking level, a system prompt, and a prompt mode. It previews first,
  writes only with the reviewed digest, and records how the agent was made
  and why (`handmade`). It has no `--temperature`, because the study sets
  every arm's temperature.
  - **Swept or handmade.** Agent inspection, attachment, results pages, and
    exports name each agent `swept` or `handmade`. A handmade steered agent
    passes the same freeze gates as a promoted one.
  - **Agent rules at every step.** `verify` names an attached agent arm
    that breaks a rule: a level the template does not accept, fields that
    disagree, more than one adapter, a thinking agent beside an answer-token
    instrument, a commit other than the study's, or a vector without that
    layer or its residual norm. On either client, it names every agent a
    panel's seats are cast with by the same rules, less the answer-token and
    revision ones, and the Mac command line's `panel check` refuses such a
    seat in a bound panel. A study frozen before these rules
    is noted at `verify` (`refusedWhenRun`), and refused at submission and
    at run start. A revision the spelling cannot check gets an
    `agentRevisionNotChecked` note.
  - **Repairs.** `attach-agent --replace <arm>` puts a corrected agent in an
    arm's place on a draft.

## [0.9.22] — 2026-11-08

- **A study that cannot run is refused before the queue, not after it**
  (public issues #9 and #10).
  - **The temperature-0 seed rule.** At temperature 0 decoding is greedy, so
    every seed gives the same response. A study that generates text there
    must list one seed. Before, a study that listed several passed `verify`
    and `freeze`. The Python engine then refused it only after the cluster
    queue and the model load, and the Mac engine wrote one identical record
    per seed, which analysis counted as separate observations. Now a draft
    with several seeds is refused at `verify` (so `freeze` refuses). A study
    frozen that way is warned at `verify` (`refusedWhenRun`), and refused
    when submitted, at a pipeline's start when its run is still ahead, and
    at run start on both engines.
  - **Readout-only studies.** A study that only reads answer tokens reads
    each item once and draws no seed, so its seed list and `samplesPerItem`
    are never refused, only noted. Such a study now runs on the Python
    engine, which refused it before.
  - **The repair.** `steerlab-cli experiment set-sampling --seeds <n>[,…]`
    is new. The Python client checks `set-protocol --set seeds` the same
    way.
  - **Older engines.** Both clients refuse to send such a study to an engine
    that lacks the rule (`remoteStudy.greedyRulesSampledTextOnly`), so it is
    never refused after the queue there either.
  - **Submission now also refuses** several samples per item at temperature
    0, an ordinal scale with no aggregation, answer-token instruments over
    items they cannot read, an attention-check rule with no checked items, a
    `pipeline` submission with no valid pipeline block, and a run with no
    arm to measure. Each repair is typed.
  - **Mac drafts.** A Mac draft that generates text at temperature 0 with
    several seeds can no longer extract, validate, sweep, or analyze until
    it lists one seed.
  - **The token check** now measures a scripted transcript whole, under
    every arm, not by its final question.
- **A repeated submission is recognised, and a long one no longer looks
  like a failure** (public issue #11). Both clients wait up to an hour for a
  submission, which the server answers only after measuring every task
  prompt. A submission that was sent but not answered is reported as
  `submitOutcomeUnknown` (pending, exit 12), with advice to list the jobs
  before submitting again. The Python client's `run` gives the exact
  command to repeat. A server that advertises `cluster.submissionKey`
  answers the same command with the same flags, from the same client, with
  the job it already made, however often the study is repackaged, and
  reports the job as it is now. A repeat from the other client is not
  recognised. Prompts are counted once per submission, and faster, with
  identical counts. The walltime check is advice and never refuses a
  submission, because a past job can be slow or fast for reasons that are
  not this study's. When its estimate, priced from past jobs of similar item
  length on the same model and GPU, and timed without the model load where
  the history records it, is
  over the requested walltime, both clients and the app (batch and template
  submissions included) show a plain warning. The
  warning gives the estimate, the walltime to ask for (rounded up to the
  hour), and splitting the study as the alternative; past twice the request
  it says the job is very likely to run out of time. It also says what
  happens at the walltime: a run keeps its finished records and can be
  resumed; a pipeline can be resumed only from its run stage; other steps,
  sweeps included, stop and must be submitted again. A GPU request of no
  named type keeps its own throughput history, and history filed under its
  old key is still read. Both
  clients also wait up to an hour for a resume, and report one that goes
  unanswered as an unknown outcome to check.
- **A split run that meets the cluster's job limit waits instead of
  cancelling itself** (public issue #12). When the scheduler refuses a part
  of a `--parallel` run because your job limit is reached (submitted jobs,
  or jobs running at once), the parts already accepted keep their place. SteerLab holds the rest and submits them, in
  order, as slots free. `remote status` and `runner status` show each held
  part. Held parts survive a controller restart, cancelling the run
  withdraws them, and Resume on a cancelled run holds them again. A part
  refused for any other reason still cancels the run, and the submission now
  exits nonzero on both clients. A held part that the scheduler refuses for
  a limit that never frees, such as a walltime above the cluster's maximum
  for one job, fails its run with the scheduler's words and a repair. It
  never holds up another run's parts. A Resume refused for a named limit
  is refused at once. A refusal that gives no reason holds the parts, says
  so, and is retried less and less often (up to every 30 minutes); after a
  day of such refusals the run fails, and can be resumed at a walltime within
  the cluster's limit, or retried at the walltime that was refused with
  `--retry-refused-walltime` (the app asks first). A walltime written in days
  is read as hours. A run never gives up while another of its parts is with
  the scheduler. A Resume whose parts
  end up held says so; one held after a refusal that gave no reason is
  reported as pending (exit 12). A maintenance window delays only its own
  run. The searches that keep a part from being
  submitted twice now reach back to their own record's time, across
  midnight, and an inconclusive search is never read as absence.

## [0.9.21] — 2026-11-06

- **Answer-token readouts read a long prompt the way generation does**
  (public issue #8). A study run's `answerTokenLogprob`, `choiceProbability`,
  and `ordinalScale` readouts read their whole prompt in one pass, and once
  per option. So a study that generated at 82,000 or 217,000 tokens on one
  80 GB card would have run out of memory in its readout. On the Python
  engine, a study run's readouts now read prompts by the run's prompt reading
  (on CUDA, 4,096-token chunks above 8,192 tokens), with steering at the true
  prompt end and at each option token, as in chunked generation. Chunked and
  single-pass readouts can differ only by rounding. When every option is a
  single token, the prompt is read once per item rather than once per option,
  on both engines, with unchanged numbers. New runs record
  `answerTokenReadoutsFollowRule: true` in `notes.promptReading`, and the
  capability snapshot's `longPromptReading` lists it. A run started earlier
  keeps single-pass readouts when resumed, and its log says so. A shard merge
  refuses parts whose readouts read any prompt differently. Sweeps, batteries
  scored outside a run, J-lens, and optvec still read in one pass, and so does
  the Mac's engine. Update a cluster's engine before submitting a long-prompt
  study with a readout.
- **`remote status` says when the scheduler is ahead of SteerLab's record.**
  The record moves only when the controller's own check of the scheduler
  sees a change, but a status read also asks the live queue. On a live job,
  the scheduler said RUNNING one check before the record did, and the message
  said only `submitted`. Both clients (`remote status`, `runner status`) now
  name the scheduler's state when a record that has not ended is behind it:
  a job that started, ended, or was queued again. A checkpoint exit is named
  as one, not as a bare `FAILED`. The `remote` guide topic says to go by
  `scheduler` for what a job is doing now.

## [0.9.20] — 2026-11-02

- **A very long prompt now fits on one CUDA GPU, and a study that cannot fit
  is refused before the queue** (public issue #6). A 27-billion-parameter
  hybrid model ran out of an 80 GB card on an 82,000-token prompt, although
  its finished cache needed under 6 GB: the engine read every CUDA prompt in
  one pass, and that pass's working memory, not the cache, ran out. CUDA now
  reads a prompt over 8,192 tokens in 4,096-token chunks, which fill the
  key-value cache in turn and leave the final prompt token to generation, as
  the Mac's MPS path already did; every token still attends to every earlier
  one, and a 217,000-token prompt fits the same card. Prompts of 8,192 tokens
  or fewer are read exactly as before. Chunked and single-pass reading round
  differently, so seeded texts can part at a near-tie; each run therefore
  records how it read its prompts in `config.json` (`notes.promptReading`:
  the rule, where it came from, the device, how many prompts were chunked,
  and the CUDA memory setting in force), and a resume or shard merge never
  mixes two readings. A resumed run that declares nothing keeps the reading
  it started with, so a run parked under 0.9.19 continues in one pass when
  `remote resubmit` replays it; a study's declaration or a submission's plan
  that would read the parked prompts differently is refused with a repair.
  A study can declare its own reading with `experiment set-prompt-reading`
  on either client (`--single-pass`, or `--chunk-tokens N --above-tokens M`);
  the declaration is frozen with the study, applies to the Python engine,
  and gets one advisory on the Mac's MLX engine, which reads in its own
  512-token steps. Servers advertise `remoteStudy.promptReading` and describe
  how they read long prompts on each device (and that they never split a
  model across GPUs); both clients refuse to send a declaring study's run,
  sweep, or pipeline to an older server, which would ignore it. Local judges
  read their prompts by the device's default rule whatever the study
  declares, record it beside their dtype, and a targeted evaluation resume
  refuses to mix two judge readings. The submission's memory check now sizes
  a run by its longest prompt, counted as the run counts it (from the
  controller's cached tokenizer; it says so when it cannot), plus the answer
  and reasoning budgets, and prices the cache by layer type (full, sliding
  window, or linear attention). It refuses only when the weights and the
  cache cannot fit the requested card; the prompt pass's working memory is
  an estimate, so it advises, and so does a cache priced by assumption. On
  CUDA every job of one submission (each shard, the continuation after a
  merge, a resubmit) gets the same reading; the default steps down to 2,048,
  1,024, or 512 tokens only when it would not fit, with a note that those
  texts will not match the default's token for token. Every GPU job the
  server renders now defaults `PYTORCH_CUDA_ALLOC_CONF` to
  `expandable_segments:True`, which let a fragmented 217,000-token read
  succeed; a site's own value under either of torch's names wins, and in a
  researcher's comparison 100 of 100 seeded texts were identical with and
  without it. CUDA runs record each record's peak GPU memory in
  `device-memory.jsonl`, summarised in `device-memory.json`. Runs made on a
  test build that already read in chunks carry no record and are taken as
  single pass: do not resume or merge them on this release.
- **Check on a cluster job from the command line** (public issue #7).
  `steerlab-cli remote status <job-id>` (and `steerlab runner status`)
  answers in one call that returns: why a waiting job waits and when the
  scheduler expects to start it; where a running job runs and how much of its
  time limit is left; how many records it has written and when the last one
  landed, counted the way a resume counts them; what the scheduler recorded
  when it ended (`result.schedulerOutcome`: a time limit, memory, a
  preemption, a node failure, or a cancel, saying whether SteerLab asked for
  it); and each part of a split run. It reads the scheduler through the
  site's configured commands, only for jobs this server submitted, within 30
  seconds. `remote logs <job-id> --tail N` (and `runner logs --tail N`)
  prints the last lines of the controller's log and of the job's own
  scheduler output, then exits. A cluster job's `startedAt` is now the
  scheduler's start time, empty while it waits (a split run's is its first
  part's); `createdAt` stays the submission time. An older engine is refused
  with `jobStatusUnsupported`.

## [0.9.19] — 2026-10-31

- **The app's command line now says when SteerLab is out of date, and can
  install the update once the researcher approves it** (public issue #5).
  Some researchers use SteerLab only through a coding assistant running
  `steerlab-cli`, and an update was invisible to it: studies were authored
  with a 0.9.8 command line while 0.9.18 was current. `steerlab-cli --version
  --json` (`install version`) now reports the newest release and whether it is
  newer than this copy, an honest `unknown` when GitHub cannot be reached (and
  the age of an earlier answer), and the SteerLab.app copies in
  `/Applications`, `~/Applications`, the folder holding this app, and
  `~/SteerLab`, with their versions and the one `~/.local/bin/steerlab-cli`
  runs. It shares the app's update settings, read and written in the app's
  own preferences domain: when the researcher turned automatic checks off in
  the app, the command line does not check on its own either, and one daily
  limit covers both. A check is recorded only once it got an answer, and the
  app now shows at launch a newer release its command line found, so neither
  hides the other's notice. Only `install version` may ask GitHub, at most
  once a day, within 5 seconds, and `--check` asks once the way Check for
  Updates… does; its probe of a code checkout beside the app never prompts on
  the terminal. A new `clientUpdateAvailable` advisory names
  both versions on `install version`, `workspace guide`, and `setup inspect`,
  from the last recorded answer only; it is in both clients' advisory
  vocabularies, and only the Mac command line emits it. `install update-plan`
  says what an update would download, check, replace, and keep, and that each
  cluster site needs a `cluster push` before it runs this version's engine,
  with a `planSHA256` that binds it; it downloads nothing but the release
  lookup. `install update --expect <planSHA256> --yes` re-derives that plan,
  refuses if it changed (without offering the new digest, so a changed plan
  goes back to the researcher), while SteerLab is open, or while another
  `steerlab-cli` runs from that copy, and then runs the app's own installer
  with every check unchanged (HTTPS from GitHub, checksum, signature and team,
  stapled notarization, version, the `-previous` copy). Every command these
  verbs print names the copy's own command line by its full path, since a bare
  `steerlab-cli` may run another copy. The agent guide (guide
  version 10) tells an assistant to run `--version` at the start of each
  session and to install only a plan the researcher approved. The app now
  records the newest release its own checks see, so its command line can read
  it, and treats an update its command line is preparing as in progress. The
  Python client's `steerlab --version` does not look for releases yet.


- **A study can measure the baseline agent alone** (public issue #4). A study
  whose only subject is the unmodified base model, such as a replication of a
  published study on that model, declares `studyType` `agentComparison`, pins
  its task prompts, and attaches no injection condition, agent, or SAE latent
  arm; concepts it carries are inert. Such a draft used to pass `pack apply`
  and `data check` and then refuse at
  `verify` as `emptyStudy`, and so at freeze, which `--force` does not reach;
  the only workaround, an agent with no interventions, ran every item twice.
  It now verifies, freezes, and runs on both engines as exactly one arm,
  `baseline`, with each item generated once for each sample. A new
  `baselineOnlyStudy` advisory says so at `verify`, at `freeze`, and from
  `analyze`, where it replaces `emptyAnalysis` because no effects is what the
  design produces. Freeze asks for no validation or capability-battery
  evidence, because nothing is steered: nothing is exempted or stamped, and
  the study is not marked forced. The settings summary says the study has one
  arm and promises no paired statistics. `results export`, the results page,
  the app's Results, and the results explorer describe the baseline as the
  only arm and say there is no comparison arm and so no effects, instead of
  reporting a missing analysis or an empty table. An undeclared draft, or a
  declared concept study, with nothing attached is still refused as
  `emptyStudy`, and the concept study's refusal that recommends declaring
  `agentComparison` now leads to a study that runs.
- **A baseline-only study's task prompts must be pinned.** They are the only
  input it measures, and a draft without them froze cleanly and then refused
  to run, when the repair was a duplicate. `verify`, and so freeze, now
  refuse it under `studyDeclaration`, and the repair names the verb that pins
  them: `experiment pin-prompts` on the Mac, `experiment import-prompts` on
  the cross-platform client.
- **An SAE latent arm counts as attached.** A declared study whose only arm
  is an SAE latent arm was refused as `emptyStudy` ("nothing is attached").
  The server executes latent arms, so both engines' `verify` now accept it;
  the Mac engine's run still says such arms run on the server.
- **A baseline-only study's paired rubric is refused at `verify`.** A study
  of the baseline alone that pins a paired comparison rubric used to freeze,
  run, and then refuse at `evaluate`, because paired judging compares a
  condition with the baseline. Both engines now refuse it at `verify`, and so
  at freeze, under `studyDeclaration`, and the repair names
  `experiment pin-rubric` with a rubric that codes each response
  (`perResponseCoding`).
- **The empty-study refusal names the baseline-only declaration.** The
  `emptyStudy` repair now says that, to measure the unmodified model alone, a
  study declares `studyType` `agentComparison`, and how: a study pack, or the
  app's study type on the Mac; `experiment set-protocol <name> --set
  studyType=agentComparison` or a study pack on the cross-platform client.
- **An intervention policy's added vector now takes its strength in
  residual-norm units, like a static agent's α.** Before, a policy multiplied
  the stored vector by its strength directly, so a strength meant a different
  dose for every vector and layer, and could not be compared with the α of a
  static agent. A new policy (schema version 2) adds strength × R / ‖v‖ × v,
  where R is the vector's stamped mean residual norm at the policy layer, the
  same number a static agent uses. At a block-output (`residualPost`) site, a
  fixed policy at α over both stages, at the last position, now adds what a
  static agent at α with no band or neutral basis adds, to activation
  precision. Rule values, bounds, and the strengths an expert provider returns
  are all in these units. Review records R, its convention, and the vector's
  norm in the policy, beside the vector artifact and its sidecar hash, so the
  policy's hash covers them; attaching the policy to an agent refuses if the
  sidecar in the workspace now says otherwise. A vector with no stamped norm at that layer, or a direction
  given as numbers, is refused with `policyResidualNormMissing`; the repair is
  `vectors backfill-norms`, or an explicit `"strengthUnits": "rawMultiplier"` on
  that action, which keeps the old meaning and is recorded as a choice. The
  app's guided authoring starts an added vector at 0.1 within bounds of 0 and
  0.2: 0.1, a tenth of the layer's typical residual norm, is the usual
  starting strength (the Playground's default when no promoted agent exists),
  and a full norm (1.0) usually makes generation incoherent. Every published version-1
  policy keeps its meaning, a raw multiplier, and still attaches and runs.
  Review no longer writes version 1 (`policyVersionOneSettings` says how to
  convert a settings file). An engine from an earlier release refuses a
  version-2 policy, and clients check for the new `policy-v2` capability
  before submitting one. Ablation and token actions are unchanged.
- **Policy evidence states its units.** Each decision row now records the
  units of its strengths (`strengthUnits`) and, for an added vector, the
  multiplier applied to the stored direction (`appliedScales`), which compares
  directly with the multiplier a static agent applies to the same vector.
  Collection refuses a row whose units or multiplier contradict the policy it
  names, and each policy declaration in the evidence states its
  `schemaVersion`. `intervention-scope.json`, `science policy-review`,
  `policy-publish`, and `policy-inspect` state each action's units, and
  `science evidence-analyze` summarizes the applied multipliers. Evidence
  recorded before this change stays admissible. A strength at a
  fractional bound, such as 0.2, is no longer refused when evidence is
  collected: execution bounds strengths in float32, and the check now does too.
- **A policy can steer while the model reads a declared part of the prompt.**
  A version-2 policy with `"positions": "span"` acts only at the tokens of a
  declared span, such as an instruction sentence, while the prompt is read,
  and never while the model responds. The span is declared once for the study
  (`substring`, `anchors`, `userMessage`, or `allPrompt`, matched exactly) and
  resolved on every prompt as the agent renders it, once per distinct prompt.
  Every item is checked before anything is generated: an item the span does
  not match refuses the whole run and names the item, with a repair. The dose
  is `perPosition` (each span token gets the strength) or `fixedTotal` (the
  strength is a total, spread as strength / n), in the action's units. Each
  response records the span's tokens, its dose, and what each action applied
  over it, and the run stamps each resolution once in
  `span-resolutions.json`. `intervention-scope.json` describes where the
  policy acts and what a result can claim: it changes how those prompt tokens
  are represented while the prompt is read, not where a concept lives. To
  compare steering while reading with steering while responding, pair the
  span policy with a `lastPosition` policy over both stages, which at a
  `residualPost` site adds what a static agent adds. Span policies run in
  single-prompt sampled studies on the Python engine; scripted transcripts,
  panels, and agent chat refuse them, and per-item declarations are later
  work.
- **A span policy has matched controls.** `science policy-review` derives
  one from a published span policy when the settings name it in
  `controlOf`, and `policy-publish` publishes it with the review's hash. A
  random-direction control replaces each direction with a seeded random
  direction of the same norm, at the same layer, with the same span,
  strength, dose, and R, so each span token receives an offset of the same
  norm, in residual-norm units and as a raw multiplier alike. A location
  control moves the same dose to another declared span, typically a neutral
  sentence; on every prompt its token count must equal the controlled span's
  and it must share none of its tokens, and the run refuses before generating
  anything, naming each item, when either fails. Each control
  records its kind, seed or controlled span, and the policy it controls, and
  that record travels into every response's evidence and the scope stamp.
- **A new agent version can drop its static steering.** `science
  policy-attach-review` and `policy-attach` take `"staticSteering": "remove"`,
  which makes a version that changes the model only through its policies, so a
  span policy can be studied on its own.

- **A study can now declare a J-lens run readout.** The Python engine has long
  read, priced, and enforced a study's `jlensReadout` block, but no command
  wrote it, so no researcher could arm one. `experiment set-jlens-readout
  <name> <lens-id> --layers <l,…>` declares it on a draft, on both command
  lines: the top-k tokens (`--top-k`, up to 50) and the watched tokens'
  scores (`--watchlist`, up to 64 token ids) at the chosen source layers, at
  the final prompt position and every generated token. The logit-lens
  companion rides along unless `--no-companion`, `--qualification` pins a
  passing qualification, `--keep-tokens` keeps the exact sampled tokens,
  and `""` as the lens id clears the readout. The verb prices one response at
  the study's token cap the way run start does and says how many responses
  the budget covers: at a 2,048-token cap, top-50 at 8 layers with the
  companion costs 32,768 full-vocabulary projections and about 41 MB of trace
  per response, so the default budget covers 6 responses. The `--max-…` flags
  declare other ceilings, and a readout that cannot fit one response is
  refused. The Python client reads the pins from the workspace's imported
  lens and the model cache, and pins the qualification and configuration
  hashes run start recomputes. `steerlab-cli` never reads a lens, so it takes
  the lens's pins as flags; the client's `--dry-run` prints them with the
  exact `steerlab-cli` spelling (`result.macCommand`), and both write the same
  block. A lens that is missing or fitted on another model is refused with a
  repair, as is a layer the lens never fitted, and a frozen study refuses
  with the duplicate repair. Freezing and `data check` are unchanged.
- **Two run-start changes keep a declared readout valid.** On the Python
  engine, run start now compares the readout's `configHash` with the
  qualification the block itself pins (none, when it pins none). Before, it
  used whatever qualification the runtime resolved, so a block that pinned
  none refused as "drifted" once the lens had a passing qualification for the
  runtime. A qualification run start resolves is still stamped on every trace
  row, and is now also logged. A block that pins its qualification hashes
  exactly as before, and a pin computed the old way is still accepted. Run
  start also hashes the tokenizer of the study's pinned revision, where it
  read the newest cached snapshot whatever the study pinned. So a study whose
  pinned revision is a ref name such as `main`, or a revision this machine's
  model cache does not hold, now records no tokenizer hash (`null`), where it
  used to hash the newest snapshot. A study that pins no revision still reads
  the newest snapshot.

- **A prompt set can be probed through a J-lens on a cluster GPU.** The new
  managed operation `jlens-probe-batch` reads every position of many prompts
  as one GPU job: the model loads once, and the converted lens is verified and
  its armed Jacobians are placed on the GPU once, however many prompts there
  are. Before, the only route was the one-prompt probe, which loads the model
  in the serving process, so a cluster run meant an ad hoc job that paid the
  lens hash and the Jacobian transfer (about 6.6 GB for 63 layers at hidden
  width 5120) on every prompt, with the results copied home by hand. The prompt
  set is a pinned JSONL file (an id, the text, and optional labels such as a
  condition), and the request takes the probe's settings plus an agent,
  prompt mode, and system prompt; the agent's vectors, adapter, and neutral
  basis travel with it, hash-checked. Before submission the plan states each
  prompt's token and projection counts, an itemized memory estimate compared
  with one GPU of the selected type, the output size, and a walltime from a
  formula checked against one recorded A100 run. It refuses a prompt over the
  probe's 200,000-projection ceiling, output one export cannot carry, and
  weights plus Jacobians that alone do not fit the GPU, naming a declared type
  that does; when only the worst-case activations push the estimate over, the
  plan says so as an advisory with the levers, as it does when the host-side
  capture may exceed the job's memory request. The run is one directory: a
  `probe-batch.json` manifest and, per prompt, the files one probe of that
  prompt writes, with the same numbers and CSV bytes; each `probe.json`
  records `runDirectory` relative to the workspace, and its `runID` is the
  prompt id. The manifest is written when the run starts and replaced after
  every prompt, and a prompt's directory appears only once it is complete. A
  cancel or the walltime leaves the run marked `interrupted` with the prompts
  that finished named, while the job keeps the scheduler's own outcome; an
  interrupted batch is not exported, so resubmit it with a longer walltime or
  split it into batches sized by the review's estimate. A completed run comes
  home with `science-export` and `science-fetch` under custody. Author it with `science interview jlens-probe-batch` on
  either client; the Mac's Research methods sheet shows the review.
- **The J-lens probe route takes the CLI's agent and rendering settings, and
  an explicit zero.** `POST /api/jlens/probe` accepts `variantPath`,
  `promptMode`, and `systemPrompt` with the CLI's precedence, and `topK: 0`
  now asks for a directions-only probe instead of being read as the default
  of 10 (absent values still mean the defaults; a negative, fractional, or
  text value gets a 400 before any job). On a cluster controller the route
  refuses before starting a job, with a typed refusal whose repair names
  `jlens-probe-batch`; it used to start a job that loaded the model on the
  controller's CPU. `/api/jlens/qualify` and `/api/jlens/g0`, which also load
  the model in the serving process, now refuse the same way. No managed
  operation does their work on a GPU node yet, so their repair says so and
  names the engine command (`steerlab-server jlens qualify` or `jlens g0`) to
  run inside a GPU allocation.
- **Reading a concept vector back through a J-lens works over HTTP again.**
  `POST /api/jlens/support` answered every request with a server error before
  starting a job: a reader-fit validation block had been copied into it by
  mistake and named code the route never imports. The block is removed; the
  route's own settings (`layers`, `budget`) are unchanged.

- **A declared `seedPolicy: derivedSHA256` now decides the seeds at one
  sample per item (issue #3).** Both engines chose the seed rule from
  `samplesPerItem` alone, so a study that declared `derivedSHA256` with
  `samplesPerItem` 1 and a temperature above 0 reused the fixed seed list
  for every item, silently. Two items with the same text then drew the same
  random stream, and a design that draws respondents with replacement
  reproduced earlier answers exactly. Such a study now draws a seed per
  record, derived from the study hash, condition, prompt ID, and sample
  index, and each item runs `samplesPerItem` times, not once per listed seed.
  Studies that declare `manifestSeeds`, or no policy, are unchanged: each item
  runs once per listed seed. Earlier runs of such a study stamped
  `seedPolicy: manifestSeeds` on every sampled record, so their records stay
  accurate about what they did. The count of responses a run generates for
  each item follows the same rule wherever the engine computes it: the run
  loop, sharding, the J-lens readout budget, submission sizing, and the
  throughput family's description. Labels that describe the declaration
  (the Mac's `set-sampling` echo, the design summary, and the results
  export's samples-per-item line) still show the declared `samplesPerItem`.
  The Python engine's run `config.json` now stamps the seed policy the
  records use rather than the declared one, as the Mac engine's already did,
  so a declared `derivedSHA256` at temperature 0 stamps `manifestSeeds` there
  too. The results export and the results page state the policy every
  response's record states, and say so plainly when a run's settings
  disagree, as they do for a run of such a study made before this release.
  Resuming such a run on this release is refused (`manifestEpoch`), because
  its finished cells would keep the fixed list's records while the rest got
  derived seeds; finish it on the engine that started it, or start a fresh
  run. Merging shards whose records state two seed rules, from a fan-out
  that straddled an engine update, is refused in the same way. Engines now
  advertise `remoteStudy.declaredSeedPolicy`, and a client refuses to
  submit a study of this shape to an engine without it, with the repair to
  update that engine; every other study submits as before. The composite
  `run`, the app's submissions, and a server-resident submission always
  check. `runner submit` and `remote submit-bundle` name only a staged
  bundle, so they check only when this workspace holds the bundle's study
  under the same name and content hash; without a workspace, or for a
  bundle built elsewhere, they submit unchecked.
  Derived seeds include the condition, so arms draw distinct streams for the
  same item: the design is paired at the prompt level, not by common random
  numbers, whereas the fixed list reuses one set of seeds across every item
  and arm. A new advisory, `seedSettingNotUsed`, says at `verify` and at the
  sampling write (`set-sampling` on the Mac, `set-protocol` on the client)
  when a declared seed setting will not be read: `derivedSHA256` at
  temperature 0, where decoding is greedy and no seed is used, or
  `derivedSHA256` beside a seed list of more than one entry. The study help
  in the app and the CLI now says what each policy does and when. Manifests,
  their content hashes, and frozen-manifest verification are unchanged; only
  execution changes.

## [0.9.18] — 2026-10-25

- **An analysis of an unfinished run is no longer presented as the finished
  run's.** A run paused at a checkpoint gains records when it is continued,
  in the same folder, and an analysis named its run by folder alone. So an
  analysis made while a run was paused (for example, an effect of 6 over two
  pairs) could later be exported as the completed run's analysis, although a
  fresh analysis of all four pairs gives 3. Every analysis now records which
  records it read, in `source-snapshot.json`: the run's status at that moment,
  the number of records, and a SHA-256 hash of them. An export now copies the
  analysis that matches the run as it stands. When the only analysis read an
  earlier or unfinished state of the run, the export copies it as before but
  says so beside the effects, in the methods summary, in `manifest.json`
  (`analysisSourceSnapshot`), and under what is not available, with the
  command to analyze the run again. The results page (`results report`, and
  `report.html` in an export) says so first, the app's Results page and the
  Results Explorer show the same notice above the headline, and the
  first-study checklist does not count such an analysis as the run's results. An analysis made before this change records
  nothing, so it is never assumed to match; it is flagged only when its run
  was paused and continued.
- **On the Python engine, an analysis reads the newest completed run by
  default.** Before, it read the newest run with any records, even one still
  paused or running. When no run has completed, it still analyzes the newest
  run as it stands, and says so. Naming an unfinished run explicitly still
  works, with a warning, and the `--json` answer carries the new
  `unfinishedSourceAnalyzed` advisory. A run continued before 0.9.16, whose
  completion report sits beside a pause that was never settled, counts as
  completed: its records are final. The Mac engine analyzes completed runs
  only, as before. No statistic changes: given the same run, an analysis
  reads the same records it always read.
- **A missing expected file now fails the Python tests.** Five Python tests
  wrote their expected file (a "golden") when it was absent and passed, so
  deleting one by accident regenerated it from the code under test. A missing
  golden now fails, as on the Mac. Writing one takes
  `STEERLAB_WRITE_CLI_ENVELOPE_GOLDENS=1` or
  `STEERLAB_WRITE_CROSS_ENGINE_GOLDENS=1`, the variables the Swift suites use.

## [0.9.17] — 2026-10-25

- **On the Mac command line, `--workspace` now wins over
  `STEERLAB_WORKSPACE`.** Before, the environment variable outranked the flag,
  so a variable left over from an earlier workspace silently won over the
  folder you named on the command, and the command worked on the wrong
  workspace. The flag typed on a command now takes precedence, as `--root`
  already did on the app-free client. The app is unchanged: it still treats
  `STEERLAB_WORKSPACE` as a pin that its own workspace switching does not
  override. Every `--json` answer names the workspace it used.
- **Reinstall Packages keeps the Python engine's packages in step with an
  update.** Refresh Engine copies a new version's engine but keeps the
  packages already installed, so when a release pins different packages (a
  newer torch or transformers, say), the engine setup used to say only that
  the lock had moved, and the one way to match it was to delete the
  environment by hand. The setup now offers **Reinstall Packages** beside
  Refresh Engine, and offers it as soon as Refresh Engine finishes when the
  new version needs it. Before anything downloads, it says the most it will
  fetch (up to about 2 GB; only packages that changed are fetched, and ones
  already downloaded are reused) and asks you to confirm. Anything the lock
  does not list, including packages you added to that environment yourself,
  is removed. Like Refresh Engine, it will not start while the engine is
  running. The notice on the first launch after an update now says when
  this will be needed. A reinstall that fails before changing anything (for
  example, offline) leaves the old packages working; one that stops partway
  leaves the engine unable to start until Reinstall Packages is run again
  and finishes. It is offered only for the engine the app installs: the
  environment of an engine that runs from a code checkout, including one
  made by `scripts/start-local-server.sh`, is left as it is.
- **`cluster bootstrap plan` shows the plan it asks you to approve.** It
  printed only the plan's hash, so reviewing what `bootstrap apply` would run
  meant finding the dry run in a log file. The answer now carries the dry run
  itself (`planTranscript` under `--json`, printed first without it): the
  environment file it installs, the exact command, and one line per bootstrap
  step. Like the command it describes, it shows the site's paths and
  scheduler settings as they are, so check it before sharing it.
- **`steerlab-cli --help` lists `install link` and `workspace guide`,** which
  the setup instructions send you to.
- **The app-free client no longer says Windows is supported.** Its refusal to
  start a local runner on Windows used to call authoring there "fully
  supported"; it now says SteerLab does not support Windows and that client
  verbs pointed at a runner elsewhere are untested there.
- **Documentation corrections.** The guides now describe the 0.9.16 battery
  rule for policy agents that also carry vectors or adapters, list every exit
  code (including 10 to 13), give current download sizes, count `site
  qualify`'s ten checks, add the bootstrap re-run to the cluster update steps,
  and give manual setup steps for Linux as well as the Mac.

## [0.9.16] — 2026-10-23

- **`instrumentation-cost` reads a study's task file.** A line of its prompt
  file may give the prompt as `text`, as study task files do, instead of
  `prompt`; when a line has both, `prompt` is used, as a study run reads it.
  The readers guide already said a study's own file could be used, but the
  operation refused one at its first line. Every line still needs an `id`.
- **A run that was paused and then resumed to completion now counts as
  complete.** When a cancel or a walltime limit paused a cluster run, the
  run folder recorded the pause. Resuming finished the run, with every
  response and its report, but the pause record stayed, so the app read the
  finished run as a failure record and no evidence gate would accept it.
  When a run, a panel run, or a sweep finishes after a pause, the record
  now says completed and keeps the pause as history. A run that failed
  keeps its failure record, and a paused run that was never resumed still
  reads as incomplete. Runs imported before this change are not rewritten:
  a completed run whose record still says "checkpointed" reads as
  incomplete, as before.
- **A resumed run leaves no empty temporary file.** A job stopped while it
  was saving its place left an empty `resume-state.json.tmp`, which then
  came home with the run's evidence. Resuming or finishing the run now
  removes it.
- **Resuming a cancelled job reports the responses it actually keeps.** If
  the job had been stopped once before while saving its place, the message
  counted from that older saved place (for example, 15) while the run folder
  held more finished responses (18), all of which the continuation keeps.
  The count now comes from the responses in the run folder.
- **Facts, not verdicts.** SteerLab no longer calls a study "citable",
  "non-citable", or "evidence-grade". Whether results support a claim is the
  researcher's judgment, so every page and message now states what ran,
  which checks applied, and which were skipped. The app's run header reads
  "Frozen — every freeze check passed" (or "that applies passed" when the
  capability battery did not apply to an agent) and "Frozen with force",
  with the skipped gates beside it. Freeze advisories, CLI help, results
  pages, exports, the workspace guide, and the docs say the same in facts,
  as do the trained-vector evaluation's note in `eval.json`, the J-space
  readout's qualification stamp, and two SAE roster messages (their wording
  only; every computation is unchanged). The stamps (`freezeForced`, `forcedGatesSkipped`,
  `capabilityBatteryNotApplied`), the content hash, the freeze gates, and
  `--force` are unchanged, and no stored manifest, run, or generated file is
  rewritten; pages and summaries generated from now on use the new wording.
- **A policy agent's fixed steering gets its own battery reading.** When an
  agent uses an intervention policy and also carries vectors or adapters,
  validation reads that steering with the policy removed and records it
  inside the agent's not-applicable row, labelled "*agent* without its
  policy", never as the agent's own score. Freeze now requires that reading,
  as it requires battery evidence for any fixed steering. A policy agent with
  no fixed steering stays exempt exactly as before. Both engines write and
  read the same row, and a study validated before this change needs a new
  validation run before it freezes. Only validate from SteerLab 0.9.16 or
  later takes the reading, and the refusal says so, so a runner on an older
  engine must be updated first. The data readiness checklist shows the
  reading as its own row, owed until validate evidence records it.
- **Results pages and exports say which conditions have no battery
  reading.** For every condition the run executed without a capability
  battery score, the page now says "No capability battery reading was
  recorded for *condition*", with the recorded reason when there is one.
  Older runs gain these lines when their pages are regenerated, from their
  own files, and never with an exemption their manifest does not stamp. The
  app's battery column shows "not applicable" (with the reason) or "not
  recorded" instead of a dash. When no battery ran at all, the export's
  methods summary now says so, as the results page always has. A forced
  freeze that skipped nothing is told apart from one whose settings do not
  list the skipped gates, and the export's manifest records that list as
  it is, or null when the settings carry none.
- **The settings summary of a forced freeze says so.** A study frozen with
  force from now on gets a "Freeze" section naming the gates that were
  skipped. Summaries of unforced studies are unchanged.
- **The floor battery points to the policy-free reading.** `battery run
  --agent` on an agent that uses an intervention policy now refuses before
  any model loads, with the new code `interventionPolicyUnsupported`. Its
  repair makes the same agent without its policy under its own name and
  reads that agent instead, so the report names it, not the policy agent.
- **Guidance for policy studies.** `CONDUCTING-A-STUDY.md` §5.2 and the
  workspace guide's freeze topic say what a policy study can claim without a
  capability control on the policy itself.
- **A policy or measurement that fails during generation keeps its failure
  record.** When an agent's intervention policy, or a study's probe
  measurement, failed while the model was generating (for example, two token
  constraints with no token in common, a policy set to stop on error, or a
  non-finite score), the run stopped with the right error, but the promised
  `policy-failure-*.json` or `probe-failure-*.json` was never written, so the
  decisions and readings made before the failure were lost. The engine now
  writes that file in the run directory (for a panel turn, in that
  transcript's own folder). It holds the decisions or readings made up to the
  failure, the failure's reason, and the token IDs the model had sampled
  before it. A response with both a policy and a measurement gets one file
  from each, and the measurement's file gives the policy's error as its
  reason. As before, the file is partial evidence: it never counts as a
  response or as a resume point, and `FAILED.md` and `run-status.json` read
  as they did. If the file cannot be written, for example on a full disk,
  the run still reports the original error. Runs that failed this way on
  0.9.15 or earlier have no such file; run the arm again to get one.
- **Agents with intervention policies work in multi-turn agent chat.**
  Chatting with an agent that carries an intervention policy failed when the
  request was a multi-turn conversation rather than a single prompt: the
  reply ended in a server error, and a streamed reply stopped before any
  text arrived. Both now run the policy, and the full reply carries the
  policy's decision records, as single-prompt chat already did. Agent chat
  remains exploration, not study evidence.

## [0.9.15] — 2026-10-23

- **Cluster bootstrap keeps the site's torch.** When a site's torch index
  did not carry the lock's torch, bootstrap kept the site's build, as
  designed, but then installed the rest of the lock unconstrained. The lock
  pinned setuptools 84 and a CUDA 13 runtime, which a cu128 torch 2.11
  forbids, so pip replaced that torch with PyPI's CUDA 13 build, and
  bootstrap reported success. Bootstrap now:
  - holds the installed torch exactly while the lock and the package install;
  - leaves torch's CUDA runtime (`cuda-*`, as well as `nvidia-*`) to the site;
  - drops any locked pin the site's torch forbids, naming it;
  - fails if torch changes anyway;
  - reinstalls a torch built for a different CUDA than the index provides,
    or fails.

  When the index does not carry the lock's version, bootstrap installs the
  index's newest by number, so a torch installed from elsewhere is replaced
  rather than kept.
- **The Linux lock pins torch 2.11.0.** That is the newest version the
  cluster's cu128 index carries, so every other pin in the lock is one that
  build can run with: setuptools moves to 81.0.0 and triton to 3.6.0, and
  transformers and everything else stay where they were. `update-locks.sh`
  now keeps the committed pins unless a constraint has to move them, and
  `--upgrade` resolves fresh. A cluster gets the new lock and bootstrap after
  `steerlab-cli cluster push`, then a bootstrap re-run.

## [0.9.14] — 2026-10-22

- **Re-reading a run's choices analyzes that run.** `results check-choices
  <study> --run <run>` checked the run it was given, but the command it
  suggested analyzed the study's newest completed run, which could be a
  different one, and on the Mac there was no way to name another. `experiment
  analyze` now takes `--run runs/<run>` (the form the check prints; a run's
  directory name or full path also works), and the check's suggested command
  names the run it checked, on both clients; so do the repairs of an analysis
  refused for its run. The app-free client's `run` and `runner submit` take
  `--source runs/<run>` for an analysis or an evaluation, and a runner given
  `--target-root` now reads that run from the target root's `runs/`. In the
  app, Analyze on a run's page analyzes that run, on this Mac or on a server;
  a server engine older than this release analyzes its newest run, and the
  app says so. `evaluate --run`, `rescore-style --run`, and `remote
  submit-bundle --source` accept `runs/<run>` too.
- **Hand one link to your coding assistant.** Give it
  [docs/AGENT-SETUP.md](docs/AGENT-SETUP.md) and ask it to set SteerLab up.
  The page is written for the assistant: it checks your computer, shows you a
  plan, and asks before downloading anything. On an Apple Silicon Mac it
  downloads the app, checks its checksum, signature, and Apple notarization,
  installs it in your SteerLab folder, creates a workspace for your study, and
  offers to open the app on it. On x86_64 Linux it sets up the app-free
  client, and on any other computer it says SteerLab does not support it.
- **The app opens the workspace it is given.** `open -a SteerLab <folder>` now
  opens that workspace the way Open Workspace… does, in the window that is
  already open. Before, the app ignored the folder and showed whichever
  workspace it had open last. A coding assistant's handoff includes the exact
  command as `openInApp`. A folder that is not a workspace, given this way or
  chosen with Open Workspace…, now gets a plain explanation naming the folder,
  instead of its full path and the files the app looked for.
- **A coding assistant finds the command line in later sessions.** When the
  app opens a workspace, or starts up on one, it records where its command
  line is in `.steerlab/mac-app/command-line.json`, which stays out of the
  workspace's git history, and the workspace's AGENTS.md says to look there.
  `steerlab-cli install link` puts the command line on your PATH as
  `~/.local/bin/steerlab-cli`, and updates keep the link working. It never
  replaces a file that is not SteerLab's, and never uses the name `steerlab`,
  which belongs to the app-free client.
- **The preregistration summary states each condition's α units.** A
  condition that steers now ends its line in the summary written at freeze
  with `α in residual-norm units` or `raw α (not scaled by the residual
  norm)`, the wording agent lines already used. Before, `fear@L14 α=0.8` read
  the same whether 0.8 was a fraction of the residual-stream norm or a raw
  coefficient, and those are very different doses. Random matched-norm
  controls are labelled too, because they steer. Baselines and ablation-only
  arms carry no label, because ablation strength is never scaled by the
  residual norm, and in an arm that both steers and ablates the label covers
  the steering α only. The Mac app, `steerlab-cli`, the app-free `steerlab`
  client, and the server write the same text. Only new freezes change:
  studies already frozen, and their summaries, are untouched.
- **The Playground explains its starting α correctly.** For a vector with no
  promoted strength, the note beside the default α of 0.1 now says it is a
  tenth of a residual-stream norm, the convention's starting fraction. It
  used to say one residual-stream norm.
- **The chat importer says when held-out texts are also extraction texts.**
  `concept import-chat` holds out pairs by row, so a reply that repeats in the
  source files can land in both `validation.jsonl` and the extraction files.
  The import still succeeds and still writes every copy, but it now reports,
  for each side, how many kept replies repeat an earlier one and how many
  validation texts the extraction files also contain (`result.repeatedTexts`).
  When validation texts are also extraction texts, it says so in a
  `validationOverlapsExtraction` advisory, also printed for a person: the
  validation can read better than it would on unseen text, and removing the
  repeated rows from the source files, or writing `validation.jsonl` from
  texts the extraction files do not contain, gives a hold-out with no exact
  repeat in extraction. Only exact repeats on the same side are counted.
  Both command lines give the same counts and sentence, and the app's Import
  chat pairs shows it before the sheet closes. The written files are
  unchanged.

## [0.9.13] — 2026-10-21

- **`remote submit-bundle` sends model work to the cluster's own executor.**
  Typed without `--executor`, the verb used to send `local`, so on a Slurm
  site an extract, validate, sweep, or run executed inside the controller's
  small CPU allocation instead of its own GPU job, and the controller
  answered slowly until it finished. It now uses the server's own executor
  (Slurm on a cluster). `analyze` and `verify`, which load no model, still
  run on the controller, and the cross-platform client's `run` and `runner
  submit` now treat those two the same way. `--executor local` still works
  for a CPU smoke test with a small model, and now warns. The envelope's
  `executorSource` says where the choice came from.
- **A freeze refusal names `--run-substrate` when it is the fix.** When the
  only validate run matching a study's pins came from the other engine (a
  cluster validate, imported, meeting a freeze on this Mac), the refusal now
  says so and gives the `experiment freeze <name> --run-substrate server`
  command, ahead of the old repairs. A study frozen for the server now points
  at `remote package` as its next step, not at this Mac's `experiment run`.
- **A baseline arm no longer needs `--alpha-units`.** A baseline carries no
  α, so `declare-condition <study> <arm> --baseline` now works without the
  flag, on the Mac and the cross-platform client alike, and both stamp the
  same value (norm). Arms with slots still require it.
- **Cluster bootstrap installs the lock's torch version.** Bootstrap used to
  ask the site's torch index for its newest torch, so every node drifted from
  the committed lock from the day it was set up. It now asks that index for
  the version the lock pins (the site still chooses the CUDA or ROCm build),
  and keeps or installs the index's own torch, with a warning, only when the
  index lacks that version. The run-start drift advisory now says how to
  re-align: reinstall from the lock, which on a cluster means re-running
  bootstrap, because a push deploys code only.
- **Validate on a cluster names only the study's own concepts.** Its note
  about concepts that are not validation controls listed every concept in
  the cluster's shared workspace, which includes other studies'. Under a run
  bundle it now considers only the concepts the bundle carried.

## [0.9.12] — 2026-10-20

- **Save Changes no longer writes over an agent a run saved.** The agent
  library also lists agents stored in a run's folder: the Python engine's
  save and promote put them there, and imported evidence carries them. A
  run's folder is evidence, and Delete already refused to touch it. But
  Save Changes in the agent editor wrote over the agent's file whenever the
  edit kept its promotion record, or when it had none, so the run's folder
  no longer held what the run saved. For such an agent the button now reads
  Save as New Agent, and the caption under the picker names the run and
  says why. Saving puts your edits in a new agent in the library (named
  `<name>-edited` if the name is taken) and leaves the run's agent, and any
  promotion record it has, as they are. A save with nothing edited says
  there is nothing to save instead of making a copy. Re-saving to add a
  system prompt's missing hash, as a freeze refusal asks, still works: it
  makes the copy, which you then attach to the study. Agents in the library
  save as before, including the question about a promotion record. If you
  saved changes to a run's agent in 0.9.11 or earlier, its run folder holds
  the edited version, not the one the run produced.
- **Read a sweep's replies cell by cell.** In **Agents** → **Optimizations**,
  clicking a cell in the sweep grid now shows the reply that cell wrote to
  each dev prompt, beside the unsteered model's reply to the same prompt.
  Before, the grid showed only the numbers computed from those replies,
  although the Demo Workspace's guide asks you to choose a cell by reading
  them. Where the sweep also steered with a random direction of the same size
  at that cell, its replies appear as a third column.
  - The prompt text appears only when the dev prompts are still the ones the
    sweep used. If they have changed or gone missing since, each reply is
    shown under its prompt number, and the view says why.
  - Nothing about what a sweep records has changed. The app's sweep, the
    command line's, and the Python engine's on a server all keep the same
    record of replies, so their runs read the same way. A sweep run older than
    that record says plainly that its replies were not recorded.
  - Step 5 of the Demo Workspace's guide now points to this view.
- **The preregistration says how far an agent's band reaches and what its α
  means.** An attached agent's line printed each steering injection as
  `concept@L<layer> α=<α>`. An agent with a band width of 2 or more also
  steers the layers either side, and the line never said whether α was in
  residual-norm units or raw. A steering injection now says how far the band
  reaches, the way a condition's slot does, as in
  `fear@L14 α=0.8 (band width 3: ±1 layer)`. A band width of 2 reaches one
  layer either side, like 3, and a band width under 2 states nothing. The
  line then states the agent's α units once, as `α in residual-norm units` or
  `raw α (not scaled by the residual norm)`, whenever the agent steers. An
  agent saved without a recorded α unit reads as raw α, which is how both
  engines run it. Ablating injections are unchanged: they already name the
  layers they cover, and λ is never scaled. Both engines write the same
  lines, and summaries already frozen are not rewritten.
- **An agent's ablation layers mean the same thing on both engines.** An
  ablating injection in a saved agent can list the layers it covers
  (`layers`). No control in the app writes this list, so only agents whose
  list was written by hand or by the command line were affected. On the Mac
  engine:
  - A list with gaps ablated every layer from the first to the last, so
    `[3, 7, 10]` also removed the direction at layers 4 to 6 and 8 to 9.
  - A list out of order, such as `[10, 3]`, stopped the run with a crash.
  - A list naming only layers the vector does not have ablated every layer,
    where the Python engine ablated none.

  The Mac engine now ablates exactly the listed layers, as the Python engine
  always has and as the preregistration's line (`L3+L7+L10`) says. The
  list's order and repeats no longer matter: the preregistration names the
  layers in ascending order, once each. A list naming a layer the vector
  does not have now stops the run on both engines, with a message that names
  the layer and the repair: remove it from the list, or delete the list to
  ablate every layer. Before, the Python engine skipped such layers. The
  Playground also says so when it loads such an agent. A study already
  frozen with such an agent no longer runs: the message says to save the
  corrected agent as a new agent, duplicate the study, attach the new agent
  to the copy, then validate and freeze it. If a study run on the
  Mac attached an agent with a list, its ablation arm may have removed the
  direction at more layers than the agent listed, so run it again. Agents
  without a list (every layer) are unchanged, and so are runs on the Python
  engine whose listed layers all exist.
- **Import a concept from chat-format data.** Contrast data is often
  published as two chat files, one per pole, each row a user prompt and an
  assistant reply, with row *i* of one file answering the same prompt as row
  *i* of the other. Before, SteerLab refused those rows and you converted
  them by hand. Now one step does it: in the app, **New Dataset…** →
  **Concept stimulus set** → **Import chat pairs**; on the command line,
  `concept import-chat <name> --positive <file> --negative <file>` (the same
  verb on `steerlab-cli` and on the `steerlab` client).
  - Each pair's two assistant replies become matching lines of
    `positive.jsonl` and `negative.jsonl`.
  - A pair is dropped when its user prompts differ, when its two replies are
    identical, or when a reply is empty. The import says how many were
    dropped for each reason, and which rows.
  - `--validation-pairs <n> --seed <n>` holds out pairs as the concept's
    `validation.jsonl`, drawn with the seed you give.
  - `provenance.json` records the source files' names and SHA-256, the
    counts, the dropped rows, and the seed.
  - It refuses, writing nothing, when a row cannot be read, a row does not
    hold exactly one user and one assistant message, the files have different
    numbers of rows, or the concept already exists.
  - The two command lines write identical files for the same input and seed,
    apart from the import time recorded in `concept.json` and
    `provenance.json`. A reply's text is kept exactly; characters a reader
    might break a line on (U+0085, U+2028, and U+2029) are written escaped,
    so each row stays one line. The Demo Workspace guide's "Bring your own concept: consciousness"
    section now uses the importer. The importer bundles and downloads no
    data: it reads the files you name.
- **The exported methods describe an ablation as the run performs it.** The
  methods file that `results export` writes said an agent's ablation without
  a layer list acted "at layer N", and gave its strength "in raw activation
  units". An ablation without a list covers every layer, a list is exactly
  the layers it names, and an ablation's strength is the fraction of the
  direction removed. The file now says so. Steering lines are unchanged.

## [0.9.11] — 2026-10-19

- **Saved agents steer in the Playground.** Picking a saved agent, whether
  made in the app or by the command line (the Demo Workspace's four
  included), filled in its steering rows. But sending a message refused with
  "this row's vector does not resolve to an artifact". The agent names its
  vector relative to the workspace, and the Playground kept that spelling
  where it looks vectors up by their full path. The rows now name the vector
  that matched.
  - An ablation agent's rows ablate.
  - The Playground's "Center ablations on the neutral mean" setting changes
    to match the agent's ablations, and the Playground says so when it does.
  - When the agent loads, the Playground says what it cannot reproduce: a
    layer subset, mixed centering, or a vector the Python engine extracted.

  In 0.9.0 through 0.9.10, set Agent to None and pick the vector, layer, and
  strength by hand. Studies were not affected by this bug: they attach
  agents by a path the engine resolves correctly.
- **Related fixes to agents.**
  - **Strength default.** Picking a vector in a local workspace now fills in
    the strength from a saved agent that uses it, promoted agents first.
    Before, it always fell back to the default. A strength recorded in the
    other unit system (raw against residual-norm units) is not adopted,
    because the same number would be a different dose. The session's own
    default is used instead, in its own units, and the explanation says why.
  - **Agent editor.** In a local workspace, the editor shows a saved agent's
    vectors as pickable entries, not as "not in this workspace's catalog".
  - **Saving keeps ablations.** Saving an agent no longer loses an
    ablation's mode, layer subset, or centering. Before, opening an ablation
    agent and saving it turned it into a steering agent. Save Agent in the
    Playground keeps each row's mode and centering too. It refuses when a
    row's vector is missing, rather than saving an agent without it. Capture
    Condition records an ablation row as an ablation condition, not a
    steering one, and says when the Playground's centering will not carry
    over (study conditions ablate the raw direction). If a study's ablation
    arm passed through one of these paths, check that its condition or agent
    still says ablate.
  - **Promotion records survive Save Changes.** The agent editor rebuilt an
    agent from its controls and wrote it over the file, so Save Changes
    erased the record of how a promoted agent was chosen, even with nothing
    edited. A save that leaves what the agent does unchanged, such as a
    rename, now keeps every stored value, with only the name changed. It
    also adds a system prompt's missing hash, which a freeze refusal asks
    for (re-save the agent, then attach it to the study again). A save that
    would change what the agent does now asks first, because the record
    would vouch for settings it never tested. Save as New Agent keeps the
    original and its record, and names the copy `<name>-edited` if the name
    is taken. Save Changes and Remove the Record goes on. An agent a run
    saved can only be saved as a new agent, because its folder is evidence.
- **Saved agents run in a server workspace.** A saved agent names its
  vectors relative to the workspace, and a server lists them by full path.
  The app compared the two literally. So the Playground's agent picker, the
  Agent Library's "Runnable on server" chip and filter, and the robustness
  check blocked every saved agent with "vector refs not in this server's
  catalog", and the Library could mark it "Missing artifact". A server agent
  picked in the Playground loaded, but its rows said "kept by path" and lost
  their layer range, norm checks, and injection preview, and Add Vector
  repeated the agent's vector instead of the next unused one. Picking a
  server vector did not fill in the strength of the agent promoted from it.
  The agent editor showed no vector for an older agent that names it by full
  path. Both spellings now match. Sending is unchanged: a row keeps the
  agent's own reference and concept, and the server resolves it.
- **The preregistration names every arm.** The settings summary written at
  freeze listed declared injection conditions only, so a study comparing
  agents froze with an empty Conditions section. It now lists every arm the
  run will execute, in run order: the baseline (marked when the run adds it
  implicitly), each injection condition the study runs, each attached agent
  with its base model, its interventions, and the SHA-256 of its pinned
  artifact, each SAE latent arm, and a panel's two scenario arms. Arms a study
  carries but never runs, such as injection conditions in a study comparing
  agents, are named after the list instead of in it. Both engines write the
  same lines, except that the Python engine prints a whole-number strength
  as stored (`1.0` where the Mac prints `1`). Summaries already frozen are
  not rewritten, so the Demo
  Workspace's `agent-personalities` summary still shows the empty section.
- **The preregistration says when a condition ablates or steers a band.** An
  injection condition's line printed every slot as `concept@L<layer> α=<α>`,
  so an ablation at λ=1 read exactly like steering at α=1 on one layer, and a
  band width was never shown. An ablating slot now reads
  `fear ablated λ=1 at every layer`, which is what the run does: a condition's
  ablation covers the whole network, whatever layer the slot names. A steering
  slot whose condition has a band width of 2 or more now says how far the band
  reaches, as in `fear@L14 α=0.8 (band width 3: ±1 layer)`; a band width of 2
  reaches one layer either side, like 3. Every other line is unchanged, and
  summaries already frozen are not rewritten.

## [0.9.10] — 2026-10-19

- **A Demo Workspace for this Mac.** "Four concepts, four personalities"
  runs on Gemma 3 4B with the engine built into the app. It covers four steps:
  - extract French, hungry, fear, and Golden Gate Bridge directions, and check
    each on pairs held out before extraction;
  - try them in the Playground;
  - sweep layer and strength, and promote one agent per concept;
  - give the four agents and the unsteered model the same sixteen everyday
    prompts.

  Both studies ship finished, with every run, so the results can be read
  before the model is downloaded. Its guide gives every step twice: what to
  click in the app, and the commands for a coding assistant. The guide also
  says how the agents were chosen. Claude Opus 5.5 read the sweep's replies
  and picked the cells; the read was not blinded, and each pick is recorded as
  a manual override with its reason. The guide advises judging your own
  studies with a much stronger model, under a rubric declared in advance. It
  points to the consciousness data from "The Consciousness Cluster" and says
  how to convert it, since that data cannot ship. Open it from Research
  Setup, or run `workspace init <folder> --demo mlx`.
- **No size limit for a whole Demo Workspace.** A finished study keeps a copy
  of its vectors in every run, so four concepts with their runs come to more
  than the old 8 MB. The 4 MB limit for one file stays, because the public scan
  does not read larger files.

## [0.9.9] — 2026-10-17

- **Lettered choices are read correctly.** When a reply did not answer
  cleanly, the choice reader took the first option mentioned anywhere in the
  text and ignored case, so the word "a" counted as option A: "This is a hard
  case; my answer is B." was read as A. A JSON answer the model wrote with a
  stray quote mark or a line break inside its reasons could not be parsed, and
  fell through to the same rule, so the model's own `"answer": "B"` was
  recorded as A. Steering makes replies messier, so these errors gathered in
  steered conditions and could look like a steering effect. Both engines now
  read, in order: a JSON answer; the answer field of JSON that does not parse;
  the whole reply; then, for a reply that finished, the last "Final answer:"
  or "my answer is" line, an option opening the reply, and only then a
  capital letter standing alone. For items with letter options and
  free-text replies, ask the model to end with "Final answer: A".
- **Re-read stored choices without re-running a study.** A choice is
  stored when a run writes its records, and the run is never changed, so
  a run made earlier keeps its old reading until you ask otherwise.
  `results check-choices <study> --run <run>` shows, per condition, how
  many stored choices the current reader would read differently, and
  writes nothing. `analyze --reread-choices` (in the app, the "Re-read
  choices" box beside Analyze) analyzes with the current reading, taking
  each item's options only from the study's verified task prompts; it
  writes `choice-reread.json` beside the new analysis, every results view
  says so, and the run itself is untouched. An ordinary analysis now
  advises when stored choices would read differently. A re-read on a
  server or cluster needs that engine to be current: the client checks the
  engine before submitting and its answer afterwards, and refuses with the
  repair (push the engine) rather than let an older engine quietly analyze
  the stored choices. A reply from an engine too old to record why it
  stopped, stored with no answer, is re-read as possibly cut off, so a
  correct "no answer" is never turned into the first option it mentions.
- **Install Update in the Mac app.** The update notice now offers Install
  Update, which says what will happen, downloads the release from GitHub,
  and checks it on your Mac before anything moves: the checksum, a safe file
  list, Apple's notarization, your copy's own Developer ID team, and a newer
  version. Your current version is kept beside the new one as
  `SteerLab-<version>-previous.app`, and the app reopens. It waits while work
  is running (a study, a model loading or downloading, and other tasks),
  cancels cleanly, and puts the original back if any step fails. Older kept
  copies go to the Trash. A copy that cannot replace itself (one built
  locally, or one not in a folder you can write to) says why and keeps the
  link to the Releases page. Nothing about your installation is sent.
  **Refresh Engine** brings the local Python engine up to date after an
  update and keeps its installed packages. If a SteerLab code checkout sits
  beside the app, the local engine runs from it, and the update gives the
  two `git` commands that bring it to the new release. A cluster site's
  engine still needs pushing again.
- **Older results say only what their files establish about `n`.** An
  analysis made before 0.9.8 did not record whether its pairs count items or
  responses, and the readers called a row item-level whenever it counted no
  more pairs than the run's items. Exclusions, missing values, or a subgroup
  can make five responses to one item look like five items. The readers now
  settle a row from one sample per item, from the engine and version that
  made the analysis, or from more pairs than items; otherwise they show the
  stored numbers and say the analysis did not record the unit. Nothing stored
  changes.
- **A multi-judge report's top-line tally covers every judge.** The Python
  engine's `judge-report.json` reported the first judge's counts as the
  report's own; it now adds up the panel, as the Mac engine does, and says so
  (`conditionsScope: "allJudges"`). The explorer labels an older report's
  tally as the first judge's.
- **Workspaces keep machine details out of git.** New workspaces ignore
  `.steerlab/` (server names, receipts with this Mac's paths, caches, and
  locks) except the compute choice in `.steerlab/workspace.json`, and ignore
  `exports/` and the local server's process file. The `workspace` guide topic
  says what to add to an older workspace. Mac judge reports now name the run
  they judged as `runs/<name>` instead of an absolute path; older reports
  still read.
- **Statements brought up to date.** Local runs take any temperature: at 0 a
  run repeats exactly, and above 0 each record is sampled from its own seed.
  The help, the CLI reference, the study interviews, and the browser
  companion said otherwise, and the companion refused to run a study above 0.
  The interviews show the current way to turn a model's thinking off
  (`reasoningEffort: "off"`), and the choice-prompt README says which item
  fields reach the records. The app says "seat assignments" and "created"
  where it said "casting" and "minted".
- **The app's bundled command line describes itself.** `steerlab-cli
  --version` inside SteerLab.app reports the app's version, build, and
  resource list, instead of "this tree was never stamped".
- **The browser companion pages through every response** and shows the true
  count, instead of the first 80.
- **Tools.** The privacy scan finds owner IDs recorded in zip archives and no
  longer prints the addresses it finds. An interrupted launch check stops the
  app it started. Client setup refuses a package missing a guide topic. Swift
  golden tests fail when their golden file is missing instead of writing it.
  `steerlab-cli serve --help` prints its help instead of starting a server.

## [0.9.8] — 2026-10-12

- **Every effect row records its unit of analysis.** The unit is what one
  paired difference is: an item (a prompt, its answers averaged), a
  transcript (one multi-agent conversation), or a sample. Both engines left
  the `unit` column empty on their main rows, so the app, the export, and the
  results page worked it out from the run's records: a large cluster run, of
  which the app reads only the first records, then showed "not established"
  for a result that was in fact per item, and so did results whose records
  were not at hand. Both engines now write `item`, or `transcript` for a
  multi-agent study, on every row. No number changes, and analyses made
  earlier are read as before.
- **Custom code is found however it is written.** Two gaps, both found by
  an external review and its follow-up, let a policy's custom code run
  without the notice or an acknowledgement. Packaging a standalone diagnostic
  looked for the code by the literal text `sourceText`, but JSON can write
  that key with escape codes, which the policy reader decodes. Every input
  that starts as JSON is now searched for the key or an escape that could
  spell it, and parsed where either appears, including JSON Lines, UTF-16,
  and UTF-32 files; escapes of ordinary text, such as accented letters, do
  not cost a parse. A file too large to parse whole is read line by line when
  it is JSON Lines, so a large corpus is checked rather than refused; one
  large JSON document that might hold code is still refused. And a policy
  attached inside an agent is now read from its bytes, as the code that runs
  it reads it: a byte-order mark, or text whose bytes spell UTF-16, had hidden
  its code from the study's run check as well as from packaging.
- **Builds use the release Xcode and never prefer a beta.**
  `scripts/build-app.sh`, `scripts/install-cli.sh`, `scripts/run-app.sh`, and
  the two Finder launchers built with `/Applications/Xcode-beta.app` whenever
  it existed, so installing a newer beta would have silently changed the
  toolchain of every build. They now share one rule,
  `scripts/resolve-xcode.sh`: `DEVELOPER_DIR` when it is set, otherwise the
  Xcode `xcode-select` selects, then `/Applications/Xcode.app`. That Xcode
  must be 27 or later. An older one builds nothing, and the refusal says what
  to install or select. A build names the Xcode it used, and warns, with the
  install command, when that Xcode cannot run the Metal compiler MLX's
  shaders need.

- **The app build's launch check no longer leaves the checked app
  running.** `scripts/app-bundle/launch-check.sh` killed the subshell it
  launched the app from, not the app itself. The app was reparented to
  launchd and kept running against a scratch workspace the build had already
  deleted, and blocked the next install until someone killed it by hand. The
  subshell now execs the app, so the check stops the app itself: it sends
  SIGTERM, waits `--grace` seconds (default 5), and then sends SIGKILL. The
  check fails, and names each process, if anything from the checked bundle is
  still running afterwards.

- **Pipeline bundles and diagnostic archives no longer give the workspace's
  location.** A pipeline's ledger (`pipeline.json`) named each stage's run,
  each promoted agent, and an abort's evidence by its full path, and a
  pipeline bundle repeated those paths in its description
  (`missingEvidence`) and its portable ledger (`originalPaths`). The ledger,
  the abort record (`pipeline-abort.json`), and the judge fan-out request now
  name runs relative to the workspace (`runs/<run ID>`), and a parked chain's
  reason and a gate's detail spell paths as failure records do. A chain
  started before this change still resumes: its ledger's full paths still
  read, and its next write makes them relative. A standalone diagnostic
  archive's description no longer records folders: an input archive drops
  `sourceRoot`, and an evidence archive drops the server's `servingRoot`,
  `metadataRoot`, and `executionRoot`. Cleanup takes those from the server
  instead. A custody receipt made from an earlier archive is refused for
  cleanup, with the repair: fetch the evidence again (`science-fetch`) and
  plan with the new receipt. `scripts/ci/public_scan.py` now also opens xz
  and bzip2 archives, tars without the ustar magic, and zips with bytes
  before them; it reports archives it cannot open (zstd, 7z, rar, lz4, and
  compress) instead of skipping them, and reports archive members that
  record extended attributes.
  Two things are unchanged. Ledgers written before this change keep their
  paths, because a run directory is never rewritten. The release zip from
  `scripts/build-app.sh --package` still stores each file's
  `com.apple.provenance` attribute, an opaque identifier with no name or
  path: the zip has to keep extended attributes, because `mlx.metallib`'s
  code signature is stored in one.
- **A partial evidence bundle's failure record no longer names the computer
  that packaged it.** When a run fails, its partial bundle records the error and, from the
  Python engine, the traceback. Both gave full paths: the traceback named
  every file of the server's installation, usually inside a home folder, and
  the error often named the run's own files. In the bundle, the server's
  files now read `<steerlab_server>/…`, the run's files `runs/<run ID>/…`,
  and other locations `<workspace>`, `<site-packages>`, `<stdlib>`, `<tmp>`,
  or `<home>`, so the traceback still shows each module and line. The job
  record on the computer that ran the job keeps the full paths. Neither app
  reads these fields beyond noting that a failure is recorded, so importing
  is unchanged.
- **Bundles no longer record the account that packaged them.** Every file in
  a study or evidence bundle recorded the packaging account, including its
  user and group names, as its owner. A study bundle packed on a Mac also
  carried each file's extended attributes, such as where it was downloaded
  from. An evidence bundle's description gave the run's full path, which on a
  researcher's computer is inside their home folder. Bundles now record no
  owner and no extended attributes, and give the run's location relative to
  the workspace (`runs/<run ID>`). Importing is unchanged, because neither app
  read any of these, and bundles written earlier still import.
  `scripts/ci/public_scan.py` now opens committed archives, so a name or path
  inside one is caught. The cross-engine fixture bundle that carried both has
  been regenerated. The cluster logs a bundle carries under `diagnostics/`
  still name the node they ran on (each Slurm log opens with it), and are
  kept as written because they are diagnostics.
- **A failed run's own record no longer names the computer it ran on.**
  When a stage fails, either engine writes `FAILED.md` and `run-status.json`
  into its run directory, and a partial evidence bundle carries that
  directory home unchanged. The error in both files, and the Python engine's
  traceback, gave full paths: the traceback named every file of the server's
  installation, usually inside a home folder, and the error often named the
  run's own files or a model folder. Both files now spell paths as
  `runs/<run ID>/…`, `<workspace>`, `<steerlab_server>/…`, `<site-packages>`,
  `<stdlib>`, `<tmp>`, or `<home>`, so the traceback still shows each module
  and line. The rewriting happens when the files are written, not when they
  are packaged, because a bundle's files must match the run directory byte
  for byte. The job record on the computer that ran the job keeps the full
  paths, and runs recorded before this change keep their original text.
- **Older Mac analyses are described by what they counted.** Before this
  release, the Mac engine paired every response of a study run with several
  samples per item and counted responses, not items. `results export`,
  `results report`, the app's results views, and the results explorer now
  check each stored effect against the run's records (for an analysis, those
  of the run it analyzed): a row that counts more pairs than the run has items
  is labelled as paired responses from so many items, its interval is said not
  to be an item-level finding, and the minimum-pairs rule counts its items. A
  row the records cannot place is described as pairs whose unit is not
  established. The stored numbers are unchanged; analyzing the run again gives
  item-level rows. The app now also reads a multi-agent analysis's
  `unit-of-analysis.json`, so those rows count transcripts there as well.
- **Custom code in a standalone diagnostic gets the same notice.** The cost
  instrument, or a battery whose agents carry policies, can run a policy's
  expert provider. `science input-plan` now shows the notice and the code,
  and `science package` packages such inputs only once the code is
  acknowledged, earlier or with `--custom-code-sha256` and the SHA-256 the
  plan shows. In the app, the diagnostic sheet shows the code and asks before
  packaging.
- **Large numbers in settings an older app does not know are kept exactly.**
  A draft saved by an older app used to round integers above 2^53 in settings
  added by a newer version, such as a 64-bit seed.
- **The client installer no longer takes a running setup's lock when it
  cannot check it.** In a sandbox that refuses process inspection, a second
  setup used to take the first one's lock and delete its staging folder. A
  lock is now reclaimed only when its owner is shown to be gone, or shown to
  be some other program; when the owner cannot be checked, the setup stops
  and says how to clear the lock if no setup is running.
- **A quick card for coding assistants.** `workspace guide verbs`, on either
  command line, gives one line per task: the command, and the rule that
  applies. It is about 5 KB, where the topics an assistant used to load for a
  routine command run 17 to 22 KB, so less of the assistant's working context
  goes to instructions. The workspace's `AGENTS.md` (guide version 5) sends an
  assistant to the card first, and the workspace handoff's first steps now end
  with it instead of `--help`. Both test suites check every command and flag
  on the card against the client's own verb table.

## [0.9.7] — 2026-10-05

- **Home guides a first study.** A seven-step checklist, from a workspace to
  exported results, marks each step from what the workspace holds and offers
  Open Demo Workspace. The sidebar groups Probes, Multi-Agent, and Analysis
  under Advanced, as Data does for Adapter Training and OptVec. Method guides
  read as formatted text, with command lines in a part for coding assistants.
- **The app notices a coding assistant's work** without a restart: switch back
  to it, or press Refresh in Studies, Templates, or the Agent Library. A study
  or template file it cannot read is listed with the reason. Both command
  lines record where each job they submit went, so the app imports its
  evidence without a reconnect.
- **Rename and delete from either command line**: `experiment rename|delete`
  for drafts, `design rename|delete` for templates, and `agent delete`. Each
  previews first and applies with the reviewed digest and `--yes`. Deletes
  move into a `.trash-<time>` folder; nothing in `runs/` changes. In the app,
  every Studies refusal shows its reason, what to do, and the command-line
  repair, and template and agent deletes move to trash instead of erasing.
- **The app offers the Python engine wherever a method needs it**: on the
  quick start, a switch to This Mac, full capabilities; on the Python engine,
  a Connect button. The app says "coding assistant" for your AI tool, "agent"
  for a configured model, and "template" for reusable study settings.
- **Method limits while authoring.** The catalog says where each operation
  runs, on both command lines, and `experiment verify` and the readiness
  checklist say, without blocking, when the workspace's compute cannot run
  something the study declares.
- **Custom code notice.** A shared study whose intervention policy carries
  custom code says so on `pack apply`, `bundle import`, `attach-agent`, and
  the app's study page. A step that runs it waits for `experiment
  acknowledge-custom-code` (or the app's button), which records who
  acknowledged which SHA-256, and when. `SECURITY.md` explains what is code,
  what the update check sends, and the open local engine.
- **The Mac keeps settings it does not know** when it saves a draft, and
  refuses to freeze them, asking you to update.
- **`results report <study>`** on both command lines, and Open Report in the
  app, write a run's stored results as one self-contained HTML page outside
  `runs/`. `results export` includes it as `report.html`.
- **Marker density is the same on both engines**: accented and non-Latin words
  count. Python-engine runs record marker density. The Mac engine analyzes
  multi-agent studies per conversation, as the Python engine does.
  `steerlab experiment pin-rubric` computes the rubric hash for you.
- **A sturdier client installer.** Downloads are bounded and retried; each
  failure has a code; a lock left by an interrupted setup is reclaimed; the
  plan states the download size; Ctrl-C or Cancel stops cleanly. A person's
  environment can no longer redirect the managed Python download or weaken
  TLS. The app-free client is described everywhere as a preview that authors
  studies and submits them to a runner.
- **Documentation for researchers**: a getting-started page for both routes,
  four guides (concepts and glossary, working with a coding assistant, models
  and hardware and limits, reporting and troubleshooting), `CONTRIBUTING.md`,
  issue forms that ask for nothing sensitive, and a filled-in citation file.
  The documents agree with the code on judges (one is allowed) and sampled
  runs (either engine).
- **Release engineering.** `scripts/release-gate.py` runs every release check
  in order, and `RELEASING.md` is the procedure. Release builds ship only the
  analysis script the app runs, the artifact scan no longer mistakes a
  checksum for a private name, and tests that need a cached tokenizer report
  as skipped.
- A refused local workspace action, such as `science report`, now exits 65.
- **Results lead with the outcome the study is about.** The app, both
  analysis envelopes, and the results explorer lead with the outcome the study
  declared (`experiment set-primary-outcome`, or the Studies page), else a
  judged outcome, else a choice or numeric outcome, a reader score, reasoning
  style, marker density, and surface measures last, and say which rule chose
  it. An effect is said to survive correction only when more than one
  comparison was corrected, and a row with fewer than three pairs shows no
  interval.
- **Both engines pair the same outcomes from the same records.** The Mac
  engine gains choice, parsed-number, and reader-score effects, and the Python
  engine pairs marker density where the records carry it. Every analysis
  writes `outcome-coverage.json`, saying what was computed and what was not
  available, and why.
- **`results export <study>`** on both command lines, and Export Results… in
  the app, write a run's stored results to a new folder outside `runs/`:
  tables for R, Stata, SPSS, or a spreadsheet, transcripts, a methods summary,
  a codebook, and a manifest of hashes. Nothing is recalculated.
- **The study Results view reviews every response and judge row**, in pages
  with exact counts. It labels cut-off, failed, and noncompliant rows, reads
  judge reports from server and cluster runs, shows the agreement and stamp
  figures each report holds, and lists judge evaluations that stopped.
- **Results explorer.** Export and Download work inside the app through a save
  panel. Exported CSV files start with a plain header row, and the column
  descriptions are a separate "Column notes" file. The explorer shows the
  study's freeze state, what the analysis did to the records, failed
  conditions, cut-off generations, and judge rows with no verdict. Invented
  demo results are no longer in the app.
- **`science report <run folder or report.json>`** on both command lines turns
  a J-lens assessment report into one self-contained HTML page: a plain
  summary, every comparison with its hashes, charts and tables by layer, each
  lens's fitting texts, and every omission. New assessment runs hold the page
  as `assessment-report.html`; older runs get it under `reports/`, and run
  folders are never written to. The app's Open Report shows the same file, and
  a mixed lens lists each text it was fitted on.
- **Demo Workspaces.** SteerLab can carry Demo Workspaces, one per compute
  backend. Open a verified copy with `workspace init <folder> --demo
  <backend>` on either command line, or with Open Demo Workspace… in Research
  Setup. New workspaces no longer include example task prompts. The command
  line reports 7/7 resource families.
- **The cross-platform client reaches a freeze without `--force`.**
  `run --verb validate` and `--verb extract` accept a draft and report whether
  freeze will accept the evidence. Refusals on each command line name only
  that command line's commands; the engine names both clients.
- **"The Mac and Python sources differ"** now names both versions and where
  the helper files are, and suggests starting again; no server is involved. A
  remote stage checks this before uploading work.
- **A study that declares a J-lens readout** stops before running on the
  built-in engine and says where it can run. One agent that fails to load no
  longer hides a study's validation evidence.
- **`instrumentation-cost`**, a managed operation, measures what probe
  readings and intervention policies add to generation: prompt time, decode
  throughput, wall time, peak memory, and evidence bytes, with warm-up,
  repeats, a shuffled order, and dispersion. It reports numbers and sets no
  target.
- **Effect sizes on the Mac engine are computed per item.** When a study
  samples several responses per item, the responses are averaged within each
  condition and paired with the same item's baseline, as the Python engine
  already did. Sampled studies with derived seeds previously reported no
  effect sizes at all, and studies with several shared seeds counted every
  seed as a separate item, which overstated significance. Re-run
  `experiment analyze` on such runs. Studies with one response per item are
  unchanged.
- **A study whose agent uses an intervention policy freezes without
  `--force`.** The capability battery cannot run a policy, so that condition
  is exempt from the battery gate alone. The frozen study records it in
  `capabilityBatteryNotApplied`, says so in its settings summary, and is not
  marked forced. Every other condition and every other gate is checked as
  before.
- **A cancelled managed run can be resumed by a person**, from
  `remote resubmit`, `runner resubmit`, or Resume in Server Jobs, and keeps
  every completed response. The engine first confirms with the scheduler that
  the cancelled job has ended. Automatic resume still never revives a
  cancelled job. A run cancelled in the middle of a long response, before it
  could save its place, resumes from the response records it had completed; the
  answer says how many were kept, and that the response in progress is
  generated again. A run that completed no response is still refused.
- **Panel studies name the seat that spoke.** Each turn in `generations.jsonl`
  carries `speakerAgentID`; older runs without it still open. A seat ID or
  turn ID used twice in a panel is refused, by name, when the panel is
  checked, imported, compiled, frozen, or run.
- **First launch.** With no workspace chosen, the app shows a welcome with
  Create and Open, and Research Setup reopens until a workspace exists. A
  packaged build no longer falls back to a source path, and the Mac command
  line refuses with `noWorkspace` and a repair.
- **Compute is three plainly named choices**: "This Mac, quick start" (the
  built-in engine), "This Mac, full capabilities" (the Python engine on this
  Mac's GPU, which runs every method), and "Another machine". New workspaces
  default to the quick start. The workspace file keeps its format, with one
  optional `computeLocation` key.
- **A workspace's `AGENTS.md` is a short core guide**, the same from both
  clients. The detail moved to topics: `workspace guide` lists them, and
  `workspace guide <topic>` prints one with the commands of the client in
  use. Unedited guides in existing workspaces refresh themselves and only
  ever upgrade; an edited guide is never touched.
- **First steps for a coding assistant.** Freezing, verifying, or validating
  an empty draft is a typed `emptyStudy` refusal on both clients, with a
  repair that says what to attach; `pinDrift` is reported only for real
  drift. `science list --brief` returns a short method index. The handoff
  leads with the study interview. `steerlab --help` lists every family.
- The Mac command line no longer labels a non-zero temperature "server
  substrate only"; sampled runs work on either engine.
- **Release builds.** The app is compiled from a neutral build folder, so its
  binaries no longer embed the build machine's paths, and every built
  artifact is scanned for identifying strings before it is signed. The app
  and the client release carry `LICENSE`, `NOTICE`, and third-party notices.
  The Results Explorer is always built from source. `build-app.sh --package`
  packages the bundle that was just built, and refuses an ad-hoc or untagged
  build unless told otherwise.
- Managed science jobs take a per-request scheduler walltime, shaped like the
  per-request GPU type: `walltime` (`HH:MM:SS` or `D-HH:MM:SS`) beside the
  request on `/api/science/plan` and `/api/science/submit`, `--walltime` on
  `steerlab-cli remote science-plan`/`science-submit` and `steerlab runner
  science-plan`/`science-submit`, and `walltime` plus a per-shard
  `shardWalltimes` map on fitting-round `plan`/`submit`/`cancel`. It is
  validated, refused above the site cap (the configured default walltime),
  rendered as `--time`, bound into `planSHA256`, and recorded in the plan's
  `resources`, the job's `scientificPlan`, and the round state. Without one,
  a `jlens-fit-assess` plan gets a backfill-sized default from its own
  reviewed workload (three times a conservative allowance plus thirty
  minutes, rounded up to fifteen minutes, at least one hour, capped at the
  site cap); every other operation, including every `jlens-fit` shard, keeps
  the site default. `walltimeBasis` (`requested`, `estimated`, `siteDefault`)
  and `walltimeReview` say which rule applied. Slurm plans reviewed before
  this change hash differently; review again before submitting. See
  `docs/SCIENCE-WALLTIME-2026-09-21.md`.
- `jlens-fit-assess` takes several candidate lenses and several held-out
  corpora in one request: `candidateLensIDs` (list of registered lens IDs)
  and `corpora` (list of `{path, sha256}`) beside the unchanged single
  `candidateLensID` and `corpus`; one form per axis, never both, with
  distinct candidates, distinct corpus paths, and the reference excluded from
  the candidates. Each distinct lens is inventoried and uploaded once,
  activations are captured once per corpus and shared by every candidate,
  and candidates are compared one after another with one lens layer pair
  resident, so the reviewed budget is the maximum over corpora, not a sum.
  Every report gains a `comparisons` list, one identified entry per
  candidate and corpus with its own `comparisonSHA256`, also written alone
  under `comparisons/<candidate>--<corpus-sha8>.json`; a list-form report is
  `schemaVersion` 2 and holds the shared config, runtime, and lens records
  without the single-pair top-level mirror, while the single form keeps its
  `schemaVersion` 1 shape byte-for-byte apart from the added list. A single
  pair through the list form produces the same comparison content as the
  single form. The interview exposes both list fields (new `texts` and
  `fileRefs` field kinds); managed inputs gain the `lenses` role. Lenses are
  not reused across requests. See
  `docs/JLENS-MULTI-CANDIDATE-ASSESSMENT-2026-09-21.md`.
- Fitting-round actions (`status`, `plan`, `submit`, `merge-plan`,
  `merge-submit`) now run inside one `input_hashes` scope, so a request reads
  each input once: the capsule verification in `context()`, the round plan,
  and the re-plan inside `scientific_execution.submit` share digests within
  that request, and every reuse still compares the file's fingerprint. One
  `merge-submit` over an eight-shard 27B round hashed its roughly 106 GB
  closure twice (about five minutes each); it now hashes it once. New
  `input_hashes.recheck()` (stat-only) runs before every state write, so an
  input that changes after review refuses before `mergeAttempts` or
  `attempted` is recorded and before anything is submitted; the queued child
  verifies in its own scope as before, and nothing is cached across requests
  or processes. See `docs/FITTING-ROUND-HASH-SESSION-2026-09-21.md`.
- Added `allowMixedCorpora` to `jlens-fit-merge` (default `false`; also an
  interview field). Fits on different pinned corpora are still refused by
  default; opted in, their raw per-layer sums are added at equal row weight
  into one mixed-corpus lens, so an existing general-text fit can be reused
  with a new domain-text fit without refitting. Model, revision, estimator,
  layers, position policy, and numerical runtime must still match; rows are
  identified per corpus, so overlap within a corpus is still refused while
  equal indices in different corpora are not. The merged identity records one
  contribution per corpus and a composite `corpusSHA256` (SHA-256 of the
  canonical JSON of the sorted contribution list) with no unioned
  `rowIndices`; the report and `artifact-description.json` carry `corpora` and
  `mixedCorpora`, the lens record gains `fit.corpora`, and a mixed lens can be
  merged again only with the same opt-in. Single-corpus merges produce the same
  identity and bytes as before; their reports additionally list their one
  corpus. Fitting rounds stay single-corpus. Additive schema change; no schema
  number moves. See `docs/JLENS-MIXED-CORPUS-MERGE-2026-09-17.md`.
- Fixed study probe measurements losing every reading on MPS (a live study run
  on an Apple Silicon Mac, 2026-09-14: 6912 of 6912 readings `missing`).
  `probe_observation.py` converted each observed activation with one combined
  `.to(device='cpu', dtype=torch.float64)`, which asks the source device for
  float64; MPS has none, so single-position selections raised (`Cannot convert
  a MPS Tensor to float64 dtype`) and whole-prompt selections with storage
  offset zero came back as undefined host memory without raising (`The probe
  produced a non-finite score.`, or a silently wrong finite score). The observer
  now transfers to CPU first and casts there (`to_cpu_float64`), bit-identical
  on CPU and CUDA; the non-finite reason names the stage that produced it (the
  observed activation, standardization, or `Layer k arithmetic`); the reading
  stays `missing`. The P5 policy scoring path already computed in float32 on
  the activation device and is unchanged. Tests cover the two transfer orders
  on CPU, the MPS path on a bf16 `(1, 40, 2560)` tensor plus the observer end
  to end on MPS where available, and the stage-named reasons.
  `scripts/ci/audit-residual-runtime.py` models this rewrite exactly (the
  standardization and layer arithmetic stay pinned to `bda6d71`), pins the
  helper's transfer-then-cast body, and rejects the combined call as a
  negative control; the compiled Python client identity is regenerated.

- Made the build script's launch check offline and bounded evidence transfer
  on both sides (a live controller on 2026-09-13: `scripts/build-app.sh`'s
  eight-second post-assembly launch ran the app for real against the saved
  sites, defaults, and Keychain; through a live tunnel the app connected, its
  evidence auto-import began fetching every succeeded job's bundle the local
  ledger had never seen — hundreds of downloads — the script killed the app
  mid-transfer, and the controller stopped answering even
  `GET /api/capabilities` for more than half an hour).
  - App: `STEERLAB_LAUNCH_CHECK=1` puts the app in offline mode — no site
    connection (`ClusterConnectionStore.client` is nil and `connect()`
    refuses), no SSH tunnel (the tunnel runs no `ssh`), no evidence
    auto-import or remote polling, no update check, and every `ClusterClient`
    is built on a URLSession that refuses requests; it reads an isolated
    defaults suite and an empty site registry. Refused attempts are recorded
    and the app prints one verdict line
    (`launch-check: offline mode, no network activity`, or a `VIOLATED` line
    naming the attempts). `scripts/build-app.sh` sets the switch, points
    `STEERLAB_WORKSPACE` at a scratch workspace the bundled CLI bootstraps,
    and fails the build unless the offline verdict is present
    (`scripts/app-bundle/launch-check.sh`; `scripts/tests/launch-check-test.sh`
    exercises it against fake executables). `--no-verify` is unchanged.
  - App: `EvidenceAutoImportService` transfers nothing for the first 60 s
    after it starts (`settleDelay`; Import now is immediate), transfers at
    most five new bundles per automatic pass (`maxImportsPerPass`), downloads
    through a process-wide gate of at most two concurrent bundle downloads
    (`EvidenceTransferGate`), and records every decision as a `.deferred`
    event in its `events` feed. Science exports serialize through the same
    gate (one at a time) and remain explicit-only: auto-import has no path to
    `POST /api/science/jobs/{id}/export` (confirmed from the code — the only
    callers are the Fetch and verify evidence button and `remote
    science-fetch`).
  - Engine: `GET /api/bundles/download` is async and streams on a dedicated
    bounded executor (`STEERLAB_DOWNLOAD_CONCURRENCY`, default 8) with
    `FileResponse`-identical headers and bytes; a saturated pool answers
    `503` with `Retry-After` instead of queueing, and a client that
    disconnects releases its slot within one chunk (uvicorn advertises ASGI
    spec 2.3 and returns silently from `send()` after a disconnect, so a
    stock `FileResponse` read its whole file into the void, every chunk
    borrowing from the same 40-token anyio limiter every sync route uses).
    `POST /api/science/jobs/{id}/export` runs on a single-worker export
    executor — exports serialize and never occupy the request threadpool.
    Route paths, success bodies, refusal shapes, and the
    `require_http_transfer` gate are unchanged.
- Bound the Slurm controller's auto-resubmit-on-checkpoint (a live controller
  on 2026-09-13 re-ran a seven-week-old test record's sbatch script minutes
  after starting). The automatic path now refuses, with a deduplicated note on
  the job and no other change to the record, when the scheduler recorded the
  original Slurm job as `cancelled` (cancelled beats checkpointed on the
  OBSERVED state, not only the record's own cancel flag), when the record's
  last activity is older than `autoResubmitMaxAgeSeconds` (per request; env
  `STEERLAB_AUTO_RESUBMIT_MAX_AGE`; shipped default 48 hours), or when the
  controller merely adopted the checkpointed record at start instead of
  witnessing the checkpoint itself (it still repairs a missing `resubmittedAs`
  stamp). The manual Resume verb is unchanged. The poll loop stamps the
  observed scheduler state on the record (`result.lastSchedulerState`, plus
  `checkpointedAt`, both preserved across child-record folds) and handles a
  fold-restored `checkpointed` over a terminal scheduler state once instead of
  re-logging the transition every tick; child-record folds skip files whose
  bytes this process already folded (the operator's reconcile verbs still
  force a full fold), so an unrelated job's terminal transition no longer
  re-folds every sibling record in a shared records directory. `sacct` polls
  read the `End` column so the guard measures the job's real end time.
  See `docs/AUTO-RESUBMIT-STALENESS-GUARD-2026-09-13.md`.

- Make the Compute section's Server Jobs actions legible at the column's
  minimum width: Refresh and Import runs stay on the toolbar, and Run
  scientific diagnostic…, Stage inputs, collect evidence, clean up…, and
  Reconcile job records move behind an Actions menu with labels that say what
  they do. The scientific-diagnostic form lists the workspace's capability
  batteries by name (with a Finder chooser constrained to the workspace and a
  typed server path behind a disclosure), offers the server's installed
  models, and fills the pinned revision from the server's model cache; blank
  agent lines no longer reach the server. The inputs/evidence/cleanup sheet
  becomes a grouped, wrapping form that fits inside the window, with the
  campaign and fitting-round controls collapsed until needed. In the log
  header, Recovery review… is Controller recovery… and Stream/Stop stream is
  one Follow log/Stop following toggle.

- Add matched plain-residual baselines and optional paired float32 readout to
  managed J-lens assessment, with a shared app/CLI/API precision choice. Preserve
  historical native comparison arithmetic and absent-option request encoding;
  report matrix differences, actual readout precision, and extra parameter storage.
  These comparisons do not automatically qualify a lens or establish causal use.

- Route study probe readings and existing residual interventions through explicit
  pre/action/post dispatch. Preserve legacy addition, ablation, and SAE arithmetic
  and order; isolate measurement state across responses and agent seats. Native
  model adapters expose block inputs and outputs for scoped runtime readers.
  Conditional policies and token-selection actions remain a later slice.

- Select trained probes as study measurements through the app, either client,
  or the workbench API. Python runs record prompt/decode scores at explicit
  residual sites, preserve seat/sample identity, and carry exact probe bytes
  through freeze and bundle transport. Results displays the recorded readings;
  optional activation retention is bounded. Native MLX execution and live
  qualification remain separate work. Existing studies without measurements
  retain their encoding and generation behavior.

- Capture labeled activations, fit mean-difference, linear, or small nonlinear
  probes, and evaluate saved probes through shared managed operations. Probes
  now opens the same guided forms as both clients and the HTTP workflow;
  original Playground-reader controls move out of the Data panel. Reports keep
  fitting, selection, and final-test evidence separate and explain known overlap.
  Capture uses a prepared Python model engine; fitting and evaluation use CPU
  owners. Study-time measurements and interventions remain follow-up work.

- Inspect saved probes in a dedicated Probes section, through both clients'
  `science probe-list` and `science probe-inspect` commands, and through the
  workbench HTTP API. All paths share one library owner, preserve legacy bytes,
  and explain incomplete provenance. New portable binary probe documents cover
  mean-difference, linear, and small nonlinear scores with a CPU reference
  scorer; training and study-time measurement remain separate follow-up work.

- Create-only directory publication now works on filesystems that reject the
  no-replace rename flag (Lustre and NFS answer EINVAL): the engine claims the
  target name with `mkdir` and renames the staged directory over the empty
  directory it just created, so a name another author holds still refuses and
  nothing created by anyone else is replaced. Staging diagnostic inputs,
  fitting checkpoint snapshots, corpus publication and artifact imports were
  all refused on the cluster before this.

- J-lens checkpoint continuation now uses a versioned numerical compatibility
  contract, retaining source hashes as provenance so documentation-only deploys
  do not prevent continuation. The reviewed original driver is recognized;
  dependency versions and numerical settings remain checked. Early fitting
  failures retain their phase and recovery references. Shared request reviews
  show costs from cached model metadata, with worked examples and explicit
  status while large checkpoints are verified. No model download or numerical
  estimator change is introduced.

- Fit a J-lens from a researcher-supplied text corpus through the shared app,
  client, and HTTP scientific workflow. The engine uses the pinned reference
  Jacobian estimator and a prepared model, with a small pilot by default,
  captured inputs, timing diagnostics, and explicit checkpoint continuation in
  a new run. Returned fits include a description for the existing reviewed lens
  importer. Fitting preserves model weights and does not qualify the instrument;
  real-model GPU qualification remains separate.

- `steerlab-server serve --help` (and `-h`) now prints the verb's usage page
  and exits 0 before anything else happens. The flag was unrecognised: the
  invocation resolved the auth posture, wrote the token file when it was
  absent, created the `.steerlab` bookkeeping directory in the working
  directory, and started the server, exiting only when the bind failed. The
  other hand-parsed engine families (`docs`, `profile`, `bundle`,
  `housekeeping`, `panel`, `jlens`, `optvec`, `sae`, `gemmascope`) answer
  `--help` and `-h` the same way, on stdout at exit 0 ahead of any positional
  (`bundle run --help` used to try to package an experiment named `--help`),
  and `finetune` and `ledger` accept the short spelling too. A `--help` after
  the `--` separator of `bundle create|submit` still belongs to the wrapped
  command. The usage error keeps printing the same page on stderr at 64.

- General fitted-artifact imports beneath the J-lens and SAE dialogs, with the
  same reviewed owner available to agents through both clients and the workbench
  API. Import explicit layer mappings from safetensors, numeric NPZ, or safe
  tensor-only PyTorch checkpoints; retain original bytes, hashes, and unknown
  provenance without rewriting existing artifacts. SAE decoder features use
  measured model calibration. Imports confer no scientific qualification.
  Custom lenses declare testing or evidence intent independently of published
  model policy; evidence use still needs runtime qualification. Selected tensor
  loading and native-precision lens validation reduce import memory overhead.
  Folder aliases work without admitting source redirects.
  Token-vector derivation now checks known fit model and revision identities for
  existing published lenses as well as custom lenses; mismatches need the
  matching checkpoint or lens, and unknown fit revisions remain unknown.

- Researcher guidance and authoring: unified vector creation, guided OptVec and
  SAE dialogs, discoverable J-lenses, per-vector Playground switches, readable
  JSONL results, and simpler template and adapter controls. Projection builds
  stay responsive locally, and Python workspaces expose their corpus and basis
  catalogs. Agent guidance asks before generating data or delegating authorship.
  Scientific qualification and live acceptance remain separate from UI access.

- A cancelled Slurm job now cleans up its node-local scratch. The rendered
  sbatch script traps the cancel's SIGTERM separately from the walltime
  USR1: it forwards TERM to the child and bounds the wait (15 s by default,
  `STEERLAB_SLURM_TERM_GRACE_SECONDS`, well inside the scheduler's KillWait),
  SIGKILLing a child that is still winding down so the script exits through
  its own EXIT trap — stage-directory removal, then the job-end marker —
  instead of dying with the child under KillWait's SIGKILL, which left a
  staged model behind. Exit-status semantics are unchanged (85 when the child
  checkpointed in time, the child's own status otherwise); the `exec` launch
  path still installs no trap, and the ad-hoc wrapper deliberately keeps
  none on TERM.

## [0.9.6] — 2026-09-07

- Scoped MLX sampling for ordinary, saved-agent and multi-agent measured runs,
  including reasoning budgets. Run records carry effective seeds and sample
  indices; new provenance records the model/runtime configuration. Stochastic
  designs retain the researcher's backend choice. Python sampling restores MPS
  state and serializes overlapping scoped worker records. Historical runs remain
  unchanged; seeded execution is not a claim of cross-backend token equality.
- Technique declarations now live in small per-operation specifications, with
  one regeneration/check entry point and an exercised disposable extension.
  Backend probes record limited local evidence and provide a reproducible CUDA
  handoff; the inventory continues to distinguish implementation from qualification.

- Native scientific parity: reader final-test rows stay outside fitting and
  selection, with optional app authoring controls and preserved evidence-role
  fields; measured ordinary/saved-agent runs record intervention scope; native
  `experiment extract-stability` writes reproducible row/order diagnostics;
  completed MLX training records its direct adapter multiplier. Historical
  artifacts stay unchanged. Numerical fixtures are not hardware qualification.

- Technique-extension guide and backend parity foundation. A disposable managed
  operation example, catalog-checked substrate inventory, and ordered execution
  plan distinguish implementation, artifact compatibility and measured scientific
  evidence. Qualification guides exploration rather than adding permission gates;
  the sampling plan preserves ordinary and multi-agent seed policies explicitly.
  No scientific arithmetic or existing artifact identity changes in this slice.

- Researcher first run. The app opens Research Setup on an incomplete setup
  and keeps it in the Workspace menu; the app-free release ships a wheel, a
  hashed dependency lock and a pre-Python installer (`install-client.sh plan`,
  then `install --expect <planSHA256> --yes`) that downloads a verified uv and
  managed CPython, installs the lightweight client into an isolated environment
  and activates it atomically, never replacing a directory it did not create.
  Both clients gain `workspace init/inspect/handoff` and
  `setup start/inspect/plan/apply/repair`; `steerlab setup start <dir> --create`
  creates a complete workspace and returns readiness plus an agent handoff.
  The workspace seed and agent guide are generated from one manifest for both
  clients and packaged into the Python client. See `docs/CLIENT-FIRST-RUN.md`.
- Shared method interviews resolve blank optional answers to their declared
  defaults; every managed interview is tested through its real config validator.
  Evidence import requires an existing destination workspace.
- Mac scientific workspace actions can use a lightweight client environment and
  the app's bundled Python payload without a checkout. A compiled source identity
  refuses mismatched clients before workspace dispatch; see
  `docs/PYTHON-CLIENT-RUNTIME.md` for setup and release checks.
- Cancellation lifecycle tests now wait for the durable terminal result, closing
  a timing-dependent assertion against SQLite before the final write completed.
  Lens audit controls require the intended relocation and reject real mutations.

- Standalone diagnostic inputs can be reviewed, packaged and staged as isolated
  execution copies. Completed output exports import without replacement and
  retain byte-pinned custody receipts that both clients and the app verify offline.
- Explicit diagnostic retention policies permit reviewed cleanup of isolated,
  successful output copies after fresh local custody verification. Cleanup binds
  policy, dependencies and output bytes, holds durable job registration during
  removal, and retains inputs, export archives, job records and an audit record.
- Existing advanced scientific HTTP actions are callable through both remote
  clients and the app's shared method catalog. Route/service authority is checked
  against the maintained census; Python-engine-only methods remain explicit.
- Thirteen managed scientific operations (style rescoring, SAE family report and
  qualification record, OptVec train/eval/geometry/fracture/interpret/family/
  gradient/mint/campaign, and J-space as its own `jspace` operation) share one
  interview source: `science interview/draft/publish` on both clients and the
  app's method form resolve conceptual answers into an exact request with pinned
  input bytes, publish create-only under `requests/<name>/`, and execute through
  the existing plan/submit path with a root-scoped config validation that loads
  no model. Campaigns materialize first; `POST /api/science/campaign/{job}/{action}`
  reviews, tops up or cancels cells explicitly. `science sae-check/sae-show/
  sae-pin-plan/sae-pin` inspect and pin SAE rosters offline. Imported J-lens
  records resolve their canonical converted tensor in a relocated workspace.

- Reviewed cluster profiles can be accepted through `cluster sites accept`, the
  setup wizard, and Mac `/api/cluster/sites/guide|review|accept`. Acceptance pins
  companion bytes, retains citations privately, and refuses replacement.
- Standalone battery and stability jobs now have `/api/science/plan|submit`,
  Python `runner science-plan|science-submit`, Mac `remote science-plan|science-submit`,
  and Server Jobs controls. Plans bind staged inputs and declared resources;
  queued input drift refuses. Output types are preserved and these jobs do not
  support checkpoint resumption. Partial battery output locations remain visible.
- Controller recovery is exposed through both remote clients, HTTP and the app,
  using the existing ownership review and explicit attestation gates. Python
  `runner resubmit` joins the existing checkpoint-resume API and app controls.
- The scientific catalog/reference gate now checks engine dispatch declarations,
  including family help references, instead of checking resource copies alone.

- Shipped scientific method guidance: `science list`, `science guide <method>` and
  `science operation <operation>` on both `steerlab-cli` and `steerlab`, the same
  catalog and twelve guides over `GET /api/science/catalog|guide/{method}|operation/{operation}`
  on the Mac workbench and the Python service, and a Research methods and guides
  sheet in Studies. Discovery only; it executes nothing. Sources live in
  `WorkspaceSeed/prompts/method-guides/` and a drift gate checks both packaged copies.
- Engine `experiment complete-sweep-judgment <study> --awaiting-run <run> --judgments <file>`
  completes a deferred sweep through the existing intake owner and may repair a
  missing draft recommendation. `complete-judgment` and `rescore-style` now return
  full envelopes with `runDirectory`, and the three CPU adapters exit 64/65/66/70
  (malformed, refused, missing input, failed) instead of a generic 1. Scripts that
  tested for exit 1 should read the envelope. Scientific bodies are unchanged.

- Model preparation now has Python client and Mac remote plan/install/status/cancel
  adapters over the durable job service, with reviewed target digests, cache-file
  inspection and deployment egress enforcement. The app exposes remote planning;
  site environment renderers carry the known egress declaration to the engine.
- Python agent discovery/attachment, semantic panel publication/casting and reviewed
  pipeline editing now interchange with Mac authoring owners. Casting expansion
  previews distinct batch rows on both clients. Changed app panel saves create
  immutable input versions, preserving prior study pins. Updated app/CLI and engine
  builds, plus rematerialized approved site configuration, enable the new workflow;
  no historical studies or runs are migrated.

- Python reusable design list/inspect/describe/save/update/instantiate/batch and
  reviewed agent inspection now support conceptual study authoring across clients.
  Shared study interviews teach the same pack and casting workflow in Python,
  the Mac CLI, HTTP and the app. Portable authoring lineage is versioned explicitly
  while existing design stamps, frozen studies and runs retain their identities.


### Added

- Cross-platform client study assembly: `steerlab pack preview/apply/export`,
  `experiment inspect`, `import-prompts`, `inspect-artifact` and `attach-artifact`.
  Reviewed writes use external file digests; prompt versions and existing runs
  remain immutable. Pack results distinguish draft creation from verification,
  and report failures to pin named inputs. Python/Mac pack interchange is tested.

- Conceptual study interviews, reviewed study-pack preview/apply/export, full-record
  JSONL import, and vector inspection/attachment through the Mac CLI and Swift
  workbench HTTP API. Native pack and vector dialogs use the same owners.
  Imports report verification issues separately from successful draft creation.

- Shared study authoring operations across the Mac app, `steerlab-cli`, and
  the workbench HTTP API: manifest inspection, reviewed agent attachment,
  agent listing/inspection, and design listing, inspection, description,
  instantiation, batch instantiation, saving and updating. Design writes bind
  the reviewed source and destination file digests; frozen sources remain
  unchanged. Batch results report each row and partial changes honestly.
- Named workbench operations for protocol editing and prompt versions;
  authoring uses shared owners with external stale-write preconditions.
- Mac `cluster sites guide/review` for sourced cluster facts and unresolved
  questions, plus `data custody/verify-custody` and workbench custody operations
  for locally retained, verified evidence archives.
- Mac `model plan/install` and workbench local-model plan, install, status and
  cancellation operations share the app's model installer and revision handling.
- Engine `jobs recovery <job-id>` provides a read-only owner review and snapshot
  token. `jobs recover` requires that token, `--confirm-owner-exited` and a reason;
  it records an operator attestation in the job database. Scheduler-hosted
  controllers record their own allocation identity and can recover across nodes
  when its exact accounting record proves exit. Legacy and uncertain owners are
  reported at startup and left unchanged. See [controller recovery](docs/CONTROLLER-RECOVERY.md).

### Changed

- Native draft commands retain reviewed file versions; sweep grid and selection
  save together. Rename/delete/import dialogs retain explicit targets. Late
  auxiliary server observations cannot populate a changed workspace context.
- Breaking pre-1.0 Swift authoring APIs: raw/table prompt imports publish immutable
  versions through `TaskPromptsAuthoring`; the overwrite-oriented import helpers
  are removed. Panel imports, sweep edits and rename/delete commands require
  retained reviews. New public write routes require external preconditions; no
  manifest schema or frozen scientific identity changes.

- Freeze, draft-sync, server-run and pipeline consumers now call focused Swift
  controllers directly; the remaining two coordination bridges are removed.
  Operations capture and recheck their workspace and server before credential
  resolution can redirect them. Delayed pipeline actions retain reviewed bytes
  and selection; ledger observation uses its captured root without credential
  access. Server-draft reviews are also scoped to the serving directory.

- Swift study-management consumers now call `StudyManagementController` and
  `StudyDesignLibrary` directly. The management compatibility bridge and its
  six property/sixteen command forwards are removed; study creation supplies
  workspace model context explicitly. Store behavior and scientific artifacts
  are unchanged by this caller migration.

- **Manifest write API compatibility:** GET manifest returns the exact bytes
  with an ETag. PUT requires a strong `If-Match` digest, or `If-None-Match: *`
  for creation. Missing preconditions return 428; stale preconditions return 412.
  Preconditions and cross-process locks remain outside scientific JSON and
  content hashes; no frozen study or historical run is migrated.
- **Python save compatibility:** updating an existing file via `save_raw`
  requires a `Document` from `load_raw`, or an explicit `expected_file_sha256`.
  `Document.copy()` and `copy.deepcopy(Document)` preserve the read metadata;
  `dict(Document)` and JSON round trips discard it. A plain dict without a
  precondition is create-only. Retain the returned document for later writes.
- `serve --service-role` / `STEERLAB_SERVICE_ROLE` select `workbench` (default)
  or `runner`. A runner allows RUNNER and BOTH routes, refuses WORKBENCH
  authoring with a typed repair, and refuses undeclared routes. Authentication
  remains a separate boundary. Derived execution artifacts remain permitted.
- Profiles with any non-HTTP transfer method now advertise and enforce
  `externalTransferRequired`, regardless of profile name. Prohibited HTTP
  upload/download returns 403 `external_transfer_required`; clients preflight.
- Low-level engine study submission, HTTP study submission, and Mac
  `remote submit-bundle` require an explicit operation (`--verb` / `verb`).
  The intentionally composite `steerlab run` keeps its documented run behavior.

### Fixed

- Python study-pack verification issues remain in `result.verificationIssues`
  instead of emitting invalid bare-string envelope advisories.
- Reviewed prompt import accepts LF, CRLF and CR record separators on both
  clients and publishes matching LF-normalized versions without changing
  previously pinned files or escaped JSON content.

- Observing jobs no longer sweeps another controller's work. Recovery claims
  recheck the complete job and owner snapshot atomically; scheduler uncertainty
  is never treated as proof of death, and a known live owner cannot be overridden.
- Remote actions and evidence imports retain their captured server/workspace
  origin, verified reuse checks complete file bytes, and imported pipelines stay
  visible independently of the selected compute target.
- Shared authoring prompts describe matched-norm random controls as a test
  against comparable random perturbations, not proof of construct specificity.
- Background-shell Python tests check restoration of the original SIGINT
  handler rather than assuming the shell supplied the default handler.

### Deployment and remaining qualification

- **Deploy the updated app/Swift CLI before the updated engine.** The old engine
  ignores the new precondition header; the old app cannot satisfy the new engine's
  428 requirement. Coordinate other manifest PUT clients before engine rollout.
- Choose a deployment's service role separately. This branch does not change
  private launch profiles, install an app, or deploy an engine.
- All four Swift compatibility bridges are retired; independent review and
  interactive qualification remain required before 1.0. The bridge release
  gate passes. Complete journey/UI/GPU qualification and the remaining
  [implementation scope](docs/RESEARCHER-WORKFLOW-IMPLEMENTATION-STATUS.md)
  before claiming the researcher workflow vision is complete.

## [0.9.5] — 2026-09-05

### Added

- **A reasoning protocol on the manifest, replacing the Qwen-specific
  boolean (both engines).** `experiment set-sampling --reasoning-effort
  off|on|low|medium|high|xhigh --reasoning-max-tokens N` declares whether the
  chat template renders in thinking mode and gives the reasoning block a
  budget of its own, counted up to `</think>`; `--max-tokens` is then the
  answer budget, counted from the token after it. A LEVEL is refused unless
  the model's capability record (below) says the template accepts one
  (Qwen3-14B/-32B ignore the level: declare `on`). A manifest frozen under the
  old `qwenThinkingEnabled` still reads (`true` meant the template's default
  effort) and is never rewritten. An orphan leading `</think>` — a template
  that opens no reasoning block but the model closes one anyway — now
  terminates the reasoning preamble instead of being carried into the answer.
  The reasoning effort, the reasoning budget and the answer budget all land in
  every run's manifest snapshot and in the frozen preregistration's Sampling
  line.
- **Chat-template capability records, probed rather than assumed.**
  `steerlab-cli model capabilities <modelID> --probe` (and the server's twin)
  renders probes against the PINNED template and writes
  `prompts/models/<owner>--<repo>@<revision>.json`: whether the template has a
  system role, a thinking switch, effort levels. The declarations that depend
  on those facts — a system prompt delivered as a system turn, a reasoning
  level — are gated on the record; a model without one falls back to the old
  family rule and every gated verb says so with an advisory. The vocabulary
  gains `on` and `high`; a heuristic fallback is stamped as such; frozen
  manifests read the record as advisory only.
- **A J-lens may be imported for any model that has a published one.** The
  curated table (the Gemma-3 27B, 12B and 4B instruction models) now fixes
  only the evidence TIER of the models this study has decided about. The
  published repository carries lenses for some forty models — Gemma 2/3/4,
  Llama 3, Qwen 2.5/3/3.5, OLMo 3, GPT-OSS, DeepSeek — and `jlens supported
  --published` lists them. Acquisition for an uncurated model is two scoped
  pulls (the published `config.yaml` files say which folder names the model;
  then that folder alone); `jlens import <model> --tier evidence|testing` is
  REQUIRED off the table, because nothing upstream can say whether a study
  treats a model as evidence or rehearsal, and the declaration is stamped
  with its provenance. Freeze, qualify, run start and the J-space report
  resolve the tier through one helper; a lens with no tier cannot be frozen.
  The lens id names the corpus the config declares (DeepSeek's is pile-10k).
- **The final-norm gain convention is observed, never assumed from a family
  name.** The readout folds the final RMSNorm's gain into the token rows, and
  two parameterizations exist: `1 + weight` (Gemma 1/2/3, Qwen3.5,
  Qwen3-Next, …) and `weight` (Llama, Qwen2/3, OLMo, GPT-OSS, and — despite
  the name — Gemma 3n). Reading the wrong one shifts every gain entry by one,
  which reorders the vocabulary rather than rescaling it. The engine now runs
  a float32 copy of the model's own norm on a seeded vector and accepts the
  fold it reproduces; the checkpoint-only paths (`derive`, `support`) do the
  same against a weightless instance of the architecture's norm class built
  from `config.json`. A norm the fold cannot reproduce (a LayerNorm with a
  bias, a mean-centering norm) refuses by name. The observed convention is
  stamped on the readout, the qualification, the G0 check and every derived
  direction.
- **Every intervention path describes its own scope, and a run stamps it.**
  The additive path edits the final prompt position and each decode step's
  last position; ablation edits every position; the trainable injector edits
  an item's answer position (or every non-pad one) in a single teacher-forced
  pass; an SAE latent edit decodes only the induced delta. Each class now
  returns an `InterventionScope` — site, layers, positions, prefill and decode
  behaviour, centering, dose units, the matched control the codebase actually
  builds for that path, and a verbatim claim limit — and the run driver
  writes `intervention-scope.json` beside the run's other provenance, one row
  per condition, identical on every shard (never into `config.json`'s closed
  key set). `docs/INTERVENTION-SCOPE.md` is the reader's version.
- **`experiment extract-stability <name> <concept>`.** Captures one concept's
  rows once through the extractor's own seam and re-derives the direction
  under seeded subsamples (paired rows kept paired, the same subsets at every
  layer) and order shuffles, writing a diagnostic under `diagnostics/` stamped
  with seeds, hashes, recipe identity and build commit — and with a verbatim
  note that this is stability under resampling of the direction's own
  contrast, not evidence the direction is the concept and not behavioural
  validation. `docs/EXTRACTION-RECIPES.md` describes every recipe as executed,
  with code citations and where each departs from its source.
- **`steerlab-server ledger impact`.** An evidence-backed exposure ledger for
  the artifacts the 2026-09-05 fixes (below) could have reached: one entry per
  candidate run, adapter or promotion under `diagnostics/impact-ledger-<stamp>/`
  with its producing revision, the pins it carries, the finding, an exposure
  of exposed / unaffected / unknown, the facts read, and a required action.
  Missing metadata is never read as non-exposure; `--code-checkout` resolves a
  stamped build commit's ancestry against each fix. Promotions whose analysis
  retained its effect sizes are re-scored under the current dose rule into a
  reassessed file beside a verbatim copy; nothing under `runs/` is touched.
  `docs/IMPACT-LEDGER.md`.
- **The J-space readout's arithmetic is stated honestly.** Energy is a
  squared norm and squared norms are not additive over a sum, so
  `directEnergy + emergentEnergy` never equalled `deltaEnergy`; the partition
  is now three-termed with the signed cross term reported at every level and
  a stamped note that no share here is causal. `nullDraws` (default 1,
  byte-identical to before) buys k independent seeded matched-norm draws per
  artifact, reported as a mean beside the per-draw list, the sample SD, the
  exceedance count and the resolution floor `1/(k+1)`. Each vector reports the
  nominal dose against the realized change at the injection layer — the
  empirical noise floor at that dtype — and the report stamps the producing
  engine and a `quantities` block saying which of three questions each table
  answers. `docs/OPTVEC-JSPACE.md`.
- **A RepE reader says which split chose what.** Every reader stamps an
  `evidenceRoles` block — which split signed the direction, which ranked the
  layers, the role of each accuracy — because `heldOutAccuracy` is the score
  of the winner of two selections made on the very rows it is computed over.
  A third split role, `finalTest`, is read by nothing that fits or selects and
  is scored once as `finalTestAccuracy`; `test` keeps meaning held out. A
  held-out or final-test row whose text repeats a train row's is a leak and
  refuses at parse and at fit. A vector derived from a reader carries the
  roles in its sidecar. Swift parity is owed (below).
- **The three training recipes, published side by side, and a named adapter
  scale convention.** PEFT applies `lora_alpha / r`; the MLX adapter `scale`
  is a direct multiplier with no rank in it. The Python adapter sidecar stamps
  `adapterScaleConvention` and the resolved `effectiveAdapterScale`, and the
  fine-tune wire gains `hyperparameters.adapterScale` — the multiplier itself
  — which the server resolves into PEFT's alpha and stamps on the plan and
  the sidecar (declaring both spellings is a typed refusal). The Mac panel's
  scale therefore trains at the same strength on both engines; at rank 8 it
  used to differ by a factor of eight. `docs/TRAINING-RECIPES.md` is the
  supported-recipe matrix, cell by cell.
- **The production validation matrix, pre-declared.** `docs/VALIDATION-MATRIX.md`
  lists fifteen checks with their runner, the comparison each makes, the
  tolerance it is held to, and what a pass licenses — explicitly unexecuted.
  `CONDUCTING-A-STUDY.md` §5.5 states the dose gate's observed-direction
  policy where it bites; `METHODS.md` points at the recipe, scope and
  validation pages; `ONBOARDING.md` gains a J-lens section.
- **`finishReason` on every generation record, and an optional per-cell
  truncation gate (`maxLengthStoppedFraction`).** Field incident 2026-08-30: a
  run capped at a token budget produced outputs where a large fraction never
  reached their required final line. The generation record carried 28 fields
  and not one of them said whether the model had stopped because it finished
  or because it hit the cap — so the loss was invisible in the record and
  surfaced only when a human read the text. And it was not random: it fell
  almost entirely on one arm of an order manipulation and dropped the longer
  class of output roughly 16:1, which silently biases any endpoint computed
  from those records.

  Three answers, both engines:

  1. **The field.** Every generation record now carries `finishReason` —
     `"stop"` when the decode ended itself (EOS or a stop sequence) and
     `"length"` when it hit the token cap. Read from the generation, never
     inferred from the text: the server compares the sampled token count
     against `max_new_tokens` and, at exactly the cap, checks whether the last
     sampled id is a stop token, so an EOS landing on the final budgeted step
     is recorded as the natural ending it is; the Swift/MLX engine reads
     `GenerateCompletionInfo.stopReason` directly, which is why it also has
     the third spelling `"cancelled"` (its stream genuinely has that ending;
     the server's record-writing paths do not). The choice parser's truncation
     flag now derives from the same field, so a record and its parse cannot
     disagree. A record WITHOUT the key means an engine that predates it,
     never a generation nobody classified.
  2. **The gate.** A new optional manifest key `maxLengthStoppedFraction` (a
     fraction in [0, 1]; absent = off, which is every manifest written before
     it) makes a run refuse — typed `lengthStopped`, with a runnable repair —
     when a CELL's length-stopped fraction exceeds it. Per cell (condition ×
     promptID), never pooled over the run: pooling is exactly what hid the
     incident, since one arm was fine and the other was not. Checked as each
     cell completes, which is the first moment its fraction is trustworthy and
     long before the whole budget is spent. The key is optional and
     omit-when-nil on both engines, so existing manifests keep their content
     hash byte-for-byte; a declared ceiling is manifest data and freeze pins it
     through the ordinary hash.
  3. **The report.** Per-cell length-stopped counts land in `report.json`'s new
     `truncation` block and in `summaries.csv`'s new `lengthStopped` /
     `lengthStoppedFraction` columns **whether or not a ceiling is declared** —
     the last incident was invisible precisely because nothing counted.

  Authoring the ceiling today means declaring the key in the manifest; a
  `set-sampling --max-length-stopped-fraction` flag is the obvious next verb
  and is deliberately not in this change.

### Changed

- **A shard merge appears atomically, and an import never certifies a
  report-less run.** The merge assembles in a staging directory and lands by
  rename; the reconciler adopts, finishes or repairs a parent a dead
  controller left half-written; cancel is a no-op on a finished fan-out; and
  `cluster import` holds back a directory whose stage has not finished — by
  content, never by asking the scheduler — under its own summary key
  (`skippedInProgress`), because the transfer fills gaps and never rewrites,
  so a record file copied mid-write would be frozen locally for good.
- **The J-lens reference agreement compares in float32 by default.** The
  reference computes at the runtime dtype, and a bf16 logit's grid spacing
  exceeds the 0.05 tolerance once a logit reaches magnitude 8, so the
  runtime-dtype comparison was failing on the reference's own rounding (4B
  testing lens: 0.0837 at bf16 against 1.9e-6 promoted). Only the reference's
  output head is promoted, never the decoder stack. `STEERLAB_JLENS_REFERENCE_FP32=0`
  is the runtime-dtype diagnostic; any other value fails the check; the record
  stamps the mode, its source and the head's dtype every time.
- **An SAE qualification's dose-response claim is checked against its own
  rows.** A declared `monotone` or `signSymmetric` must be borne out by the
  construct-probe rows through the shared `dose_monotonicity` helper (one
  way: a record may claim less, never more), enforced at `record` and at
  citation and reported by `show` with the computed geometry.
- **Dose response needs two distinct doses, and flat is not monotone, on
  both engines.** A single-dose ladder and a flat one no longer satisfy
  `promotionRule.doseMonotone`; the rule reads its direction off the sorted
  endpoints, so a consistently decreasing response passes, and a confirmatory
  study that needs an expected direction enforced requires a declared,
  versioned rule — never a silent positive-only default.
- **Bundle metadata is held to the member rule everywhere.** A
  metadata-derived destination (the experiment name, an artifact path) must
  be one path segment — never absolute, never `.`/`..`, no separators — before
  anything is imported, executed or submitted; the client refuses an
  unverifiable download, an explicit digest pin it cannot check
  (`malformedDigestPin`), and a mismatched digest, instead of treating any of
  them as absent.
- **A condition authored on the server keeps its slot mode and its control
  type.** `experiment_store._condition_entry` used to project a declared
  condition to `{concept, layer, alpha}` and drop `mode` and `controlType`,
  so a server-authored ablation was stored — and frozen and run — as a
  steering arm at α = λ, and a random control as a duplicate treatment cell.
  `mode` is written only when it is `ablate` and `controlType` only when
  declared, so every existing manifest keeps its content hash; both are
  checked against closed vocabularies, and a control paired with the wrong
  slot mode is refused.
- **`steerlab-server optvec` exits in the shared vocabulary.** Every
  `optvec` verb (train, eval, geometry, campaign, interpret, family, jspace,
  gradient, fracture) answered every typed error with exit 2 and let untyped
  ones escape as tracebacks; the process code now comes from the envelope's
  state table (`cli_envelope.STATE_EXIT_CODES`), the one every agent-path
  verb uses: **64** for usage or a config that breaks its own contract,
  **65** for a typed refusal by an input (a missing choice-row dataset is
  the shared loader's `sweepSelectionRule` refusal, 65 here as under
  `experiment sweep`), **66** for a named config, artifact, lens,
  neutral-text file, gradient file, survey or campaign directory that does
  not exist,
  **70** for an operational failure (traceback on stderr). One classifier in
  the CLI (`_optvec_exception_envelope`) does the mapping, and a test asserts
  every exception class the optvec modules define is in it. The verbs' own
  behavior is unchanged — same stdout, same run directories, `campaign
  submit` still exits 3 on a fan-out failure — and the stderr line keeps its
  `optvec <verb>: <reason>` shape, now followed by the repair. Two library
  refinements make the split readable without message-matching:
  `OptVecGeometryConfigError` and `OptVecFamilyConfigError` (subclasses of the
  errors callers already catch) mark the config-contract sites, and the six
  loaders that test for existence themselves chain an explicit
  `FileNotFoundError` cause (`lens_store.resolve` included, so a J-space run
  against a never-imported lens is a 66, not a 65). A caller that branched on
  `== 2` for these verbs must branch on 64/65/66 instead.

### Fixed

- **The J-lens full-vocabulary readout applied no final-norm gain.** The
  watchlist path folded the gain into its token rows; the full-vocabulary
  path dropped it, and because the gain varies per coordinate that reorders
  tokens rather than rescaling them — every top-k table, emergent-token table
  and full-vocabulary rank taken from that path before this release read a
  distribution the model does not compute. Qualification now holds BOTH paths
  to the reference. Artifacts from the broken path must be re-run, not
  recomputed (producers keep no residuals); `ledger impact` finds them.
- **LoRA gradient accumulation optimized a micro-batch-dependent objective.**
  It now optimizes the token-average objective it claimed to, independent of
  where the micro-batch cut falls.
- **The MLX instruction trainer rendered the completed answer with a
  generation prompt.** It now renders the answer without one, and refuses a
  template whose prompt render is not a prefix of the completed render.
- **A cancelled local job now stops its child, and a failed local child's
  partial evidence comes home with the failure** instead of being lost.
- **The results explorer's standalone type check** has a source for the
  Cloudflare runtime declarations, and CI runs it.

### Known limitations

- **Swift parity owed** for this release's Python-only descriptors: the RepE
  reader's `finalTest` role and `evidenceRoles` block (a dataset using
  `finalTest` must be fitted on the Python engine until then, since the Swift
  reader would read those rows as held out), the `InterventionScope`
  descriptors (a Swift-executed run stamps no `intervention-scope.json`),
  `directionStability` in `SteeringVectorMath`, and the `readerEvidenceRoles`
  sidecar key (a Swift round trip drops it).
- The Python client's `experiment declare-condition` still takes the
  three-field `--slots` grammar and has no `--control`; a fourth field is
  refused as usage, never dropped, and an ablation or a control is declared on
  the Mac or through the manifest document.
- `docs/VALIDATION-MATRIX.md` is a pre-registration of checks, not a record
  of executed ones, and says so.

## [0.9.4] — 2026-08-29

### Added

- **`steerlab-cli remote resubmit <job-id> [--walltime hh:mm:ss]` — the
  managed resume of a checkpointed job.** Field incident 2026-08-29: a
  sharded run's shard hit its walltime, checkpointed cleanly (the trap
  flushed its records, wrote the resume pointer, exited with the checkpoint
  code 85, record status `checkpointed`) — and the designed resume,
  re-executing the shard's own rendered `run.sbatch` so the resume pointer
  beside its child record is consulted, had **no managed spelling**: neither
  the `remote` nor the `cluster` family could run it, and the fix was a
  hand-rolled scheduler command. The workspace operating contract calls that
  a missing verb; this is the verb.

  The CLI calls the server's existing manual-resume implementation (the
  Resume button's `POST /api/jobs/{id}/resubmit` — the same single core
  auto-resubmit uses), which locates the submission's rendered sbatch script
  from the job record and re-submits it **byte-for-byte**. `--walltime`
  (new, both surfaces) raises the scheduler limit for the continuation on
  sbatch's **command line** — flag beats `#SBATCH` header — so a shard that
  parked AT its limit gets a longer one while the identical-script contract
  (gres, cleanup trap, record path) holds untouched. The override is encoded
  only when given; a server that understood it echoes `walltime` back, the
  envelope carries `walltimeRequested` beside the response, and the CLI
  warns when the echo is missing (an older server ignores unknown fields
  silently). Refusals are typed (`resubmitRefused`, 65; `notFound`, 66) with
  runnable repairs; a resume that races an existing continuation reports
  `alreadyResumed` and submits nothing; a sharded parent fans the resume out
  to its checkpointed shards and needs nothing else — it merges when its
  shards finish. The gate also re-asks the scheduler before refusing a stale
  record: a job recorded `running` or `failed` whose sacct ExitCode is the
  checkpoint code is corrected to `checkpointed` and resumed, while
  succeeded and cancelled records are never re-asked (cancelled beats
  checkpointed). An idempotent re-run of a continuation whose run already
  completed remains the child's own answer (`alreadyComplete`), per the
  bundle-execute reliability contract.

- **The standalone capability battery: `steerlab-server battery run
  <battery-file> --agent <ref>…`, with a charter, a second operating regime,
  and a pinned evidence run.**

  **The motivating insensitivity.** The per-cell battery a sweep already runs
  is short and greedy — 24 tokens, temperature 0 — and it scored accuracy
  **1.0** at a dose that three independent instruments had separately
  confirmed degraded. Nothing was wrong with the scoring. A short greedy
  answer simply has no room for the failure modes an agent actually fails in:
  length inflation, variance collapse, incoherence. An instrument that cannot
  move where the thing it measures moves is not a lenient control; it is a
  control that reports a pass by construction.

  **The charter (maintainer ruling, 2026-08-29)**, recorded in the code
  (`battery.py`), in the authoring brief (`battery generation-prompt`), in
  `docs/CLI-REFERENCE.md` §6.10 and in `docs/CONDUCTING-A-STUDY.md` §5.2:

  1. A battery is **ex ante justified, study-blind, and fixed**. An agent
     precedes any study it appears in, so the battery inherits no study's
     protocol, domain, or difficulty target. It is a **floor** —
     instruction-following, basic multi-step reasoning, factual recall, fluent
     extended generation, moderate difficulty — never a frontier
     differentiator. The recorded boundary example: a study measuring relative
     performance on very hard, lengthy real-analysis proofs must **not** find
     that capability probed, much less gated, by the battery. Study-specific
     capability is the study's own business, settled by performance in the
     study itself.
  2. The **operating regimes are generic and owned by the battery spec**: both
     greedy short-answer items *and* long-form generative items at a standard
     positive temperature with a generous token budget — justified because
     agents are used generatively, never because some study samples.
  3. **Sensitivity is validated, never defined, by known positives.** A
     battery version proves itself by *failing* a known-degraded state; if it
     cannot, it is revised on ex ante grounds until it can. The known positive
     is a check on the instrument, not a tuning target — a battery tuned until
     one dose fails has become the difficulty target clause 1 forbids.

  **`batteryFormat: 3`**, additive: format 2 plus a `generativeProtocol`
  header block (`temperature` 0.7, `maxTokens` 512, `samplesPerItem` 3 by
  default, all the battery's own) and a third scoring mode
  `generationHealth` — items with no answer and no grading, generated under
  that protocol and read for word count, distinct-2 and completion rate, per
  sample, with means and population spreads per agent. A format-3 battery is
  deliberately **not pinnable** into a study on either engine
  (`battery.PINNABLE_FORMATS`, `PinShapeValidation`): scored per condition
  inside a run matrix, a sampled multi-sample regime would be a second outcome
  measure wearing a control's name. Existing format-1 and format-2 files are
  byte-identical in meaning and keep their pinned hashes.

  **Agent references** (repeatable `--agent`, the `panel compile --seat`
  shape, plus `--agents a,b,c`): `baseline`, a condition spec
  `<concept>:<layer>:<alpha>` resolved against the workspace's vector
  catalogue, a promoted agent artifact by name or path, and `<name>=<ref>` for
  any of them. Doses are built through the same `variant_injections` path a
  study condition uses, so a battery dose and a study dose are one arithmetic.

  **Sequential agent custody.** Agents group by `(modelID, revision, dtype)` in
  declaration order, and every container the remainder of the run will not use
  is released before the next model loads — the agent twin of the judge-column
  release seam, with the same guarantee: peak device memory is the **max** of
  any one still-needed model, never the **sum**. Order is never reshuffled;
  `--dry-run` prices what the order costs first.

  **Honest pricing.** Records are `agents × (graded + health × samplesPerItem)`
  — a sampled long-form item is one record *per sample* — divided by the
  sampled family's own observed rate where there is one, times the standard
  margin, plus the fixed startup cost **per model load**, because sequential
  custody means a two-model run pays two cold loads. No throughput history
  gives no estimate rather than an invented one.

  **Evidence.** An immutable `runs/<stamp>-battery-run/` with `battery.jsonl`
  and `battery-report.json`, keyed by pins throughout (battery digest, model
  revision, vector-artifact hashes, dose, protocol) so two studies using the
  same agent at the same dose cite one floor reading instead of each buying
  their own. Health comparisons speak the sweep's own coherence vocabulary
  (`distinct2Ratio`, `lengthInflated`), and everything is **reported, never
  gated**. Sampled generations are seeded per record under the house
  `derivedSHA256` discipline keyed on the battery digest with an empty
  condition field — common random numbers across agents, so a health
  difference is the intervention and not the dice.

  **Refusals**, all upstream of the run directory so a refused invocation
  writes nothing: `notFound`, `malformedBattery`, `batteryLintBlocked` (the
  battery must lint clean before a number from it is worth having),
  `unknownAgent`, `ambiguousAgent` (a concept naming two extractions refuses
  and lists both — which extraction a dose was read at is a provenance fact),
  `agentModelConflict`, `agentReference`, `agentNameCollision`, `noAgents`,
  `modelRequired`. New closed-vocabulary advisory
  `singleRegimeCapabilityReading` (both engines) for a floor reading taken
  against a one-regime battery.

  The `battery` family joins the agent path for this verb; `battery lint` and
  `battery generation-prompt` keep their historical human output and exit
  codes byte for byte. The verb exists on the **engine alone** — it loads
  models, so it cannot live on an authoring client, and unlike every other
  model-loading verb it is not manifest-shaped, so no bundle route carries it
  either (`docs/PORTABILITY-CONTRACTS.md` §10.9). The battery CONTENT itself
  is not authored in this change: `battery generation-prompt` now emits the
  charter, and the first floor battery written against it will be validated
  against a positive control before it ships.

- **An in-flight model load is cancellable, and a load that would download
  says so first.** Field incident 2026-08-29: selecting an uncached 27B on
  the app-managed local engine silently began a ~55 GB hub download inside
  the load, which held the engine's only resident-model slot —
  `POST /api/models/unload` answered `unloaded: 0` (a loading placeholder is
  never evictable), no cancel existed anywhere, the busy-slot refusal said
  "cancel the work holding it" with no such cancel in existence, and the only
  way out was SIGTERMing the engine process by hand.

  Engine: `POST /api/models/load/cancel` interrupts in-flight load(s)
  cooperatively — a hub download stops within seconds (cold-cache downloads
  now run through the install verb's cancellable child process instead of
  inline in `from_pretrained`, and carry that verb's semantics: the FULL
  snapshot, which the announced size prices honestly — on a legacy
  multi-format repo that is more than `from_pretrained` used to fetch, and
  it is what the install-complete marker has always asserted), a weight
  copy stops at its next phase boundary — and the slot frees through the
  ordinary failed-load path. The
  load stream's FIRST event announces an impending download with its
  hub-metadata size (`willDownload` / `downloadBytes`), heartbeats carry
  live download progress, `GET /api/models/preflight` answers
  cached/downloadBytes before a load commits the slot, unload's answer names
  the cancel verb when a loading slot blocked it, and the busy-slot refusal
  names a repair that exists. Capabilities: `chat.loadCancel`,
  `chat.loadPreflight`.

  App: a server-workspace load of an uncached model asks first
  ("Download ~N GB and load?") — the same rule the local tier always
  enforced with its separate Download… verb; Cancel Load now also cancels on
  the engine (capability-gated); and the Local Engine Details pane gained a
  running-engine section: resident models with live load phase (download
  progress included), Unload Models, Cancel Load, and Restart Engine…
  (identity-gated stop, then re-provision).

- **`evaluate` gained a seeded, stratified subsample:
  `--sample-per-condition <n>` with `--sample-seed <hex-or-int>`.**
  Field-discovered 2026-08-29, and the discovery is the shape of the gap: a
  7,200-record corpus needed judged classification, the preregistered design
  was a stratified 2,400-record subsample, and the instrument had no honest
  spelling for it. `evaluate` codes a whole source run on both engines, so the
  only routes available were coding all 7,200 — a different design, judged at
  three times the cost the power computation asked for — or hand-building a
  run directory holding the chosen records, which the reviewing agent
  correctly refused as evidence-chain corruption under immutable `runs/`. The
  operation was legitimate and preregistered; nothing could say it.

  **Both flags or neither.** A sample with no seed is a subsample nobody can
  redraw; a seed with no sample size would be stamped on a coding it did not
  shape. Either half alone refuses at 64, and there is deliberately no
  fraction spelling — an absolute per-condition `n` is what a power
  computation produces, and "40% of whatever happened to be there" is not a
  design.

  **The draw** (`EvaluateSubsample` / `evaluate_subsample.py`, twins): within
  each condition, `floor(n / P)` records per promptID over that condition's
  `P` promptIDs, the `n mod P` remainder handed out one at a time in seeded
  promptID order — a promptID already at its population is skipped and its
  quota passes on, so exactly `n` records are drawn even from a ragged source
  run; within each `(condition, promptID)` cell the records are drawn over
  `sampleIndex` ascending. Every choice is a partial Fisher–Yates over
  SplitMix64 seeded from SHA-256 of the seed and the stratum's length-prefixed
  names — the neutral token bank's primitive, adopted for its reason (2026-08-28
  audit, convention note 9): a subsample whose membership can move under a
  runtime upgrade while its seed stamp stays identical is not reproducible
  evidence. promptIDs sort by UTF-8 bytes, because Swift's `String` ordering
  normalizes and Python's does not. The same `(source run, n, seed)` therefore
  selects **byte-identical records on both engines**, pinned by a shared
  fixture of `(condition, promptID, sampleIndex)` triples and by the
  derivation string's SHA-256 in both suites.

  **It never clamps.** An `n` above any condition's codeable population
  refuses, naming the binding condition and its count: clamping would code a
  smaller design than the preregistered one while every stamp still said
  `samplePerCondition: n`.

  **Per-response coding only.** The paired judge's unit of analysis is a
  `(baseline, variant)` PAIR rather than a record — "baseline" there is not a
  sampled condition but the other half of every comparison — so a
  per-condition record count does not name a set of pairs. A paired rubric
  refuses rather than half-executing a correct-looking command line, the rule
  `--shard` already follows; so does the flag on any non-`evaluate` verb.

  **Loud stamping, non-negotiable.** `coding-report.json` and the evaluate
  run's `config.json` both gain a `sampling` block —
  `{samplePerCondition, sampleSeed, sampledRecords, sourceRecords, rule}`,
  where `sampleSeed` is the canonical `0x` + 16 hex digits (JSON has no
  unsigned 64-bit integer, and a decimal a parser rounds is a seed that no
  longer redraws its own sample) and `rule` is the derivation verbatim. Every
  human line reads `coded N of M (seeded subsample)`, and so does the
  envelope's success message. The block is additive: its ABSENCE means the
  full corpus, so every report written before this reads back byte-identically.

  **Every surface.** `steerlab-cli experiment evaluate`, `steerlab-server
  experiment evaluate`, `bundle execute --verb evaluate`, `study submit --verb
  evaluate`, and `remote submit-bundle` (wire fields `samplePerCondition` /
  `sampleSeed`, encoded only when given so older servers see the body they
  always saw, echoed at `result.samplePerConditionRequested` /
  `result.sampleSeedRequested`). Submit-time refusal, not compute-node
  refusal, for the same reason `--source` gets one. The walltime preflight now
  prices a sampled evaluate at the SAMPLED record count rather than the full
  manifest matrix — an evaluate coding a third of a corpus was asking for
  three times the walltime it needs.

- **The study's system prompt gained a headless writer on both surfaces:
  `experiment set-system-prompt <name> "<text>"`.** Field-discovered
  2026-08-28, and the discovery is the shape of the gap: a persona-carrying
  replication study — one whose donor manifest arms every arm with a
  judge-persona frame — could not be authored headlessly. On the Mac there was
  no writer at all; the Study Setup panel's "Baseline system prompt" field was
  the only one. On the cross-platform client the field *was* reachable as a
  `set-protocol` key, but nothing on either surface **named** it, so an
  authoring agent looking for the verb found none. Running the study without
  the persona would have been a different study, so it correctly stopped
  rather than improvising one. Reachability is not authorability.

  Both spellings now exist and behave identically — `steerlab-cli experiment
  set-system-prompt` and `steerlab experiment set-system-prompt`, over
  `ExperimentStore.setSystemPrompt` and `experiment_store.set_system_prompt` —
  and the engine redirects the verb naming both, as its siblings do. Inline
  **text**, because that is what the manifest stores: no path field and no
  hash beside it, so there is deliberately no `--file` (a file the manifest
  does not pin would read as provenance the study does not have) and no hash
  flag (a record's `systemPromptHash` stamps the *effective* prompt, computed
  at run time). The value is trimmed and `""` clears — byte-identical to the
  panel's own save path, so the two writers cannot disagree about the bytes a
  study was armed with. Draft-only through the standard gate. `systemPrompt`
  **stays** a `set-protocol` key: it is a plain field assignment, unlike the
  two derived-pin declarations beside it.

  **What is written reaches the model, and the verb says by which route.** The
  maintainer's condition on this writer was that the text be *either prepended
  to the initial prompt or inserted as a genuine system prompt depending on
  model capability* — which is what the renderer already does, and is now
  asserted end to end rather than assumed: a family whose chat template has a
  system role gets a genuine system turn, Gemma (which has none) gets the same
  text prepended to the first user turn, and `rawCompletion` prepends it to the
  prompt text. Every route delivers it, so there is no prompt-mode gate. The
  capability itself is now named on both engines
  (`PromptRendering.hasSystemRole` ↔ `prompt_render.has_system_role`) instead
  of being re-derived from the family at each branch, `result.delivery` echoes
  `systemTurn` or `prependedToFirstUserTurn`, and the help text states the rule
  so a researcher arming a persona knows what the model sees before running
  anything. Composition is unchanged: an agent arm reads under *persona*, blank
  line, *this frame*.

  **The one path a declared frame does not reach is no longer silent.** A
  pinned task item whose scripted `transcript` opens with its own `system` turn
  replaces the study frame for that item — the transcript is the more specific
  declaration, one rule on both engines — so a persona typed into the frame
  simply does not arm those items. That is now the closed-vocabulary advisory
  `systemPromptNotApplied` (non-blocking, exit code unchanged), raised at the
  moment the frame is declared and naming the real counts: *N of M pinned items
  … the frame declared here reaches the other K only.* Its detail sentence is a
  twin literal like every other cross-engine sentence.

- **A judged run releases each finished judge's model before the next one
  loads, so a panel needed sequentially costs the MAX of its models, not the
  SUM.** The maintainer's ruling, verbatim: *any runs that require two models
  will need to unload and load models in order not to OOM. We need to ensure
  this happens.* The incident behind it (2026-08-28, the two-judge
  calibration): a per-response-coding evaluate with the study model
  (~55 GiB bf16) as reference coder and a second local judge (~24 GiB) codes
  judge-column-outer — coder A finishes all 1,200 records, then B starts.
  When B came to load, A's container was still resident (the registry does
  not evict while a slot is free, and there were two), and the loader's
  capacity gate refused on headroom: ~22.7 GiB needed against 23.3 GiB free
  on an 80 GiB A100. A's container was dead weight; nothing in the run would
  ever touch it again.

  The guarantee now: at every model-boundary seam the engine computes the
  set of models the REMAINDER of the run still needs and releases every
  resident container outside it before loading the next one. The rule is
  `tasks.judge_models_still_needed` — the resolved model of every local
  judge from this column onward, plus the study model when a later stage
  still generates (`_pipeline_needs_model` over the stages after evaluate;
  analyze and rescore are CPU-side). Both roster loops are instrumented, the
  per-response-coding one and the paired one; candidates are the run's own
  models only, so an unrelated resident (chat, variant generate) is left to
  the cache policy, which is deliberately unchanged. A single-judge run
  releases nothing, and two consecutive same-model columns stay warm rather
  than reloading the weights they are about to use.

  The mechanics reuse the one eviction implementation rather than growing a
  second: `ModelRegistry.release_models` drops the named containers through
  `_evict` (skipping busy slots exactly as `unload`/`_make_room` do — the
  pipeline's chain-held model is locked for the whole chain and can never be
  taken away mid-chain), and `model_loader.free_device_memory` — factored
  out of `_evict` — is what actually returns blocks to the driver, because
  a dropped reference alone leaves them in torch's caching allocator, which
  is what `cuda.mem_get_info` and therefore the capacity gate read. The
  CLI/bundle path has no registry, so the column's private copy is dropped
  by an `ExitStack` callback (previously it stayed pinned by the judge
  closure until the NEXT column's callable replaced it — after that model
  had already loaded) and the same trim runs at the boundary. Every release
  is loud in the run log: `released 'X' (~55.0 GiB) from cuda:0 — column 'A'
  complete, next judge 'B' needs 'Y'`.

  What this restores: a two-local-judge panel in ONE run on a single 80 GiB
  device, which is what the engine's own `fieldAgreement`/`confusion` blocks
  (multi-judge `codings.jsonl`) need to exist at all.

  The two engines answer this problem differently ON PURPOSE, and both are
  right for their memory model: the Mac REFUSES up front
  (`SweepObjectives.localJudgeSlotProblem` declines a two-model sweep before
  any work starts, because an MLX unified-memory container is not cheaply
  reclaimable mid-run), while CUDA can hand the weights back and so releases
  between columns. No Swift changed.

- **The cross-platform client gained `experiment set-parser` and `experiment
  set-instrument-scope`.** Both were Mac-only, on the reading that authoring
  is "Mac-authority". The maintainer's ruling replaced that reading: *it is
  not the Mac that matters, it is the client machine — the separation is
  between the client and the running hardware.* An engine on compute
  hardware never authors (its workspace is a cache, which is why the engine
  still redirects both verbs); a client authoring a LOCAL workspace is as
  legitimate on Linux or Windows as on a Mac, exactly as `attach` already
  was, deriving `stimulusSetHash` from workspace bytes on any platform. So
  these two joined it, spelled and refusing identically:
  `experiment_store.set_numeric_parser` and
  `declare_outcome_instrument_scope` mirror `ExperimentStore.setNumericParser`
  and `declareOutcomeInstrumentScope` sentence for sentence — the registry's
  own undefined-parser and malformed-entry refusals, the twin
  unknown-`responseFormat` and zero-selection literals, `""` clearing both
  (and, for the scope, clearing *before* the prompts-file guard, so a stale
  declaration is removable in the dropped-pin, moved-file and drifted-bytes
  states that make clearing necessary), and an out-of-vocabulary value
  malformed at `64` rather than refused at `65`.

  What the carve-out was actually protecting is untouched: **the pin is
  computed from workspace bytes, never typed by a caller.** There is no
  `--registry-hash` and no `--item-ids-hash` on either engine, the keys stay
  out of `PROTOCOL_FIELDS` so `--set parserRegistryHash=…` still refuses, and
  the scope's row set is read by a torch-free reader
  (`experiment_store.scope_items`) held by test to the same items the run
  path's loader selects. The engine's redirect now names the client's
  spelling alongside the Mac's, read from the client's own verb table — a
  Linux caller cannot run `steerlab-cli`, and a repair they cannot run is not
  one. `test_client_cli.py` now compares the two surfaces exhaustively from
  the real tables, with every deliberate exclusion named and its
  `set-protocol` route asserted, so the next redirected verb cannot silently
  regress the promise.

- **The last two measurement declarations gained headless writers.** The
  manifest's `numericParser` + `parserRegistryHash` and its
  `outcomeInstrumentScope` were writable only from the app's pickers, which
  blocked headless authoring of three replication studies. `experiment
  set-parser <name> <parser>` resolves a name against
  `prompts/parsers/parser-registry.json`, shape-checks the entry, and pins
  the registry's current SHA-256; the hash is never an argument, because the
  registry file is the authority on which parser VERSION a study
  preregistered. Without a declaration a numeric study fell back to the
  deprecated implicit selection (`caseFamily: "sentencing"` → the built-in
  duration parser), and clearing the declaration now says so as a
  `deprecatedImplicitSelection` advisory. `experiment set-instrument-scope
  <name> <responseFormat>[,…]` declares which formats the option-consuming
  instruments read and pins the row set they select — the NON-LOSSY repair
  the run-start `responseFormat` refusal names, where the only other repair
  (`set-instruments … sampledText`) drops the instrument. Both refuse an
  out-of-vocabulary value at 64, and a scope selecting zero rows is refused
  at the declaration rather than producing zero records at the run. Neither
  is a field assignment (each derives its pin from a workspace file), and
  both pins are preregistration facts — the reason `set-sweep-selection` is
  not a protocol field either, and the reason no surface accepts a pin as
  input. The engine redirects both; the client implements both (see above).

- **`remote submit-bundle --parallel <n>`** surfaces the multi-GPU fan-out
  the client and server have supported since 2026-07-22 and only the app's
  stepper could reach. The value is encoded by the existing rule (sent only
  when `n > 1`, the executor is `slurm`, and the verb shards), and the
  envelope echoes `parallelJobsRequested`, `parallelJobsEncoded` and
  `parallelJobsSuppressedBecause` so a request the rule suppressed never
  looks honored. The flag's help carries the field caveat: a fan-out can
  partially fail while the submit still exits 0, so verify the shard jobs
  landed.

- **A cross-substrate judge panel is authorable headlessly.** A local judge
  naming a model other than the study model must pin `judges[].revision` and
  `judges[].dtype` or freeze refuses under `judgeValidity` — and the
  `--judges` grammar (`<name>:<kind>[:<model>[:<provider>]]`) had no room for
  either, so the panel could only be built in the app. `pin-rubric
  --judge-pin <judge-name>=<revision>[:<dtype>]` declares them, repeated per
  judge and keyed by name (the `panel compile --seat` shape, chosen over a
  fifth colon field because position 4 is OpenRouter's provider and the two
  new fields are local-only). A symbolic revision and an out-of-vocabulary
  dtype are refused at the declaration, in the loader's own words.

- **The generation protocol and the exclusion rules gained headless
  writers, on both engines.** Six manifest protocol fields — `temperature`,
  `maxTokens`, `promptMode`, `samplesPerItem`, `seedPolicy`,
  `exclusionRules` — had no writer on either CLI (field-discovered: a
  stochastic replication arm of 25 samples × T=0.7 × 1024 tokens could not
  be authored headlessly and was cut from a study design). The Mac grows two
  verbs on the `set-sweep-grid` ownership pattern: `experiment set-sampling`
  owns the top-level sampling fields with merge semantics (only the flags
  given move; the joint stochastic rules stay `verify()` violations so the
  fields can be declared one flag at a time), and `experiment
  set-exclusions` owns the declared record-exclusion rules, refusing with
  the exclusion engine's own violation sentences. The Python client's
  `set-protocol` vocabulary gains `samplesPerItem` and `seedPolicy`, and all
  six fields now carry declaration-time value gates with cross-engine twin
  sentences — an out-of-vocabulary `promptMode`/`seedPolicy` is read by
  equality tests downstream and silently behaves as the default, and a
  non-numeric `temperature`/`maxTokens`/`samplesPerItem` bricks the manifest
  at the next decode, so both engines refuse at the write. The Mac's
  `POST /api/experiment/protocol` body accepts the three keys it was
  missing (`samplesPerItem`, `seedPolicy`, `exclusionRules`) with the same
  gates. **Behaviour break, deliberate:** a `set-protocol` call that used to
  write a malformed value for one of these six fields verbatim now refuses
  at `65` with nothing written.

- **Agreement rows carry their confusion counts, on both engines.** Each
  categorical `fieldAgreement` entry now emits `confusion` — `confusion[a][b]`
  is how many shared cells judgeA coded `a` while judgeB coded `b`, computed
  over the very label pairs Cohen's kappa was computed over, so the counts
  always sum to the entry's `n`. An analysis layer no longer re-derives the
  cell key, the intersection, or the label normalization to see WHERE two
  coders part ways — a kappa of 0.55 from one systematically-confused label
  pair is a rubric-anchor finding; the same kappa spread evenly is a
  noisy-field finding, and until now the report could not tell them apart.
  Numeric fields (which carry no kappa) carry no confusion block.

### Changed

- **The evaluate subsample's flags-only spelling is superseded by a
  declaration: `experiment set-evaluation-sampling <name> <n> <seed>`, on both
  authoring surfaces.** External review round 12, finding 4, maintainer-ruled.
  The seeded subsample shipped hours earlier as CLI flags plus run stamps, and
  the review's point is accepted: **a stamp records what HAPPENED, and
  "preregistered" is a claim about what was decided BEFORE anything ran.** A
  claim like that has to be substantiated in the artifact chain or it is not
  evidence — a `sampling` block that appears only because someone typed two
  flags proves the draw was seeded, not that it was planned.

  The reviewer's remedy was a frozen, hashed design document. That does not fit
  this house's flow, because judged re-measurement deliberately runs on
  **never-frozen duplicates**. The adapted remedy gets the substance instead:
  the sampling design becomes a DRAFT MANIFEST DECLARATION —
  `evaluationSampling: {samplePerCondition, sampleSeed, rule}` — and every run
  stamps the manifest snapshot into its own `experiment.json`. **A plan
  document is pre-registration; the snapshot is provenance.** The design now
  travels with the evidence rather than with the command line that produced it,
  and a reader holding the run holds the design.

  **The rule is derived, never typed.** The block's third field is
  `EvaluateSubsample.rule` / `evaluate_subsample.RULE` verbatim, taken at the
  write — the same guarantee `parserRegistryHash` carries, for the same reason:
  a caller-supplied rule would let a study claim a derivation nothing
  performed. There is no `--rule` on any surface and there will not be one.
  Both-or-neither applies inside the declaration exactly as at the flags
  (`n` with no seed, a seed with no `n`: 64, nothing written), and `<name> ""`
  clears it. The writer exists on **both** authoring surfaces per the
  authoring-client doctrine (`docs/PORTABILITY-CONTRACTS.md` §7) — twin store
  setters, twin refusal sentences, the same flat `result` keys — and the engine
  redirects it like its two siblings, because it executes and does not author.

  **The flags become a cross-check, never an override.** With a design
  declared, `evaluate` draws it with no flags at all. `--sample-per-condition`
  / `--sample-seed` may still be given, and any inequality with the declaration
  refuses at 64 naming both values; the repair is to drop the flag or to
  declare the design you actually want, never to force. A flag that won would
  code one design while the run's snapshot recorded another — the exact silent
  substitution the refusal vocabulary exists to prevent. Reconciliation lives
  in the evaluate TASK on both engines, the first point that holds the
  manifest, so the local CLI, `bundle execute`, a submitted argv and any
  library caller are all checked against the same bytes; submit-time paths run
  the check early against the bundle's own manifest, so a contradiction never
  costs a queue wait, and the walltime preflight prices a declared design with
  no wire fields at all.

  **Undeclared studies are untouched.** The flags-only path behaves exactly as
  it did and its stamps still say SUBSAMPLE on every line — the ad-hoc route
  stays honest, it simply cannot claim the declared route's provenance. The
  declared route's stamps carry one additional key, `declared: true`; its
  absence is the older spelling, not a finding.

  **Validation splits where knowledge does**, and the split is documented
  (§7 of the contracts, §3.5 of the reference). Declare time and `verify()`
  check what a desk can check — a whole `n` of at least 1, a seed that parses
  as 64-bit unsigned, and a `rule` this build actually derives (an older rule
  version would not redraw the same records, which is what the version marker
  is for). The POPULATION check cannot run at either: the source run the design
  will be drawn from need not exist yet, and usually does not, since declaring
  before running is the point. It stays at `evaluate`, and still refuses rather
  than clamping. `evaluationSampling` also joins the epoch guard's
  `MEASUREMENT_FIELDS` on both engines — it chooses which of a completed run's
  records get judged, so it cannot have moved a byte of that run's
  generations, and the duplicate-and-declare flow depends on that.

  Recorded, not built (`docs/PORTABILITY-CONTRACTS.md` §10.9): the client's
  `runner submit` and composite `run` still do not parameterize measurement
  verbs at all — no sample flags and no `--source` — so an *undeclared*,
  unnamed-source subsample still needs another surface. The reviewer's
  observation stands; it is one flag-pair away, and the phase's rule is that
  the client invents no surface the runner protocol does not already expose.

- **"Mac-authority" is retired as a principle: the rule is CLIENT-authority.**
  External review round 12, finding 8, maintainer-ruled verbatim —
  *"Mac-source-of-truth was always my sloppy way of saying client (not
  cluster) is the source of truth."* The principle, stated once and now
  reflected wherever the topic appears: **the authoring client's workspace is
  the source of truth; the engine on compute hardware never authors, and its
  workspace is a cache.** The boundary is the client versus the running
  hardware — never macOS versus everything else. Round 11 had already moved
  the *behaviour* (the cross-platform client authors, and the engine's
  redirects name its spelling); this closes the gap between that behaviour and
  the words around it.

  Swept: the workspace contract (`AgentContract.swift` and its byte-identical
  mirror `docs/AGENTS-WORKSPACE-DRAFT.md`), `README.md`,
  `docs/CLI-REFERENCE.md`, `docs/PORTABILITY-CONTRACTS.md`,
  `docs/CONDUCTING-A-STUDY.md`, the engine's own principle docstrings
  (`cli_envelope.py`, `client_cli.py`), and the four twinned refusal/comment
  sentences that said "the Mac workspace is the source of truth" where they
  meant the client's.

  **`macAuthorityVerb` keeps its name and its meaning, as a legacy MACHINE
  CODE only.** It is a stable identifier agents and the Swift CLI already
  switch on, so it does not move; every place it is documented now carries a
  one-line note that **the name is historical** and that what it reports is
  "this engine executes, it does not author", never "author on a Mac". No
  behaviour, exit code, or envelope field changed.

- **Windows is stated as out of scope rather than promised as supported.**
  The maintainer's ruling, verbatim: *"I am not interested in supporting
  windows - as I have no way to test it. Maybe someone else who clones the
  codebase could add it on their own. But we shouldn't expend efforts in that
  direction and shouldn't promise it."* `AGENTS.md` path 4 had said Windows
  is "client-only: authoring, freezing, packaging and remote submission all
  work there" — a promise nothing in this project tests. Every mention
  (`AGENTS.md`, `README.md`, `docs/CLI-REFERENCE.md` §1.4 and §1.5,
  `docs/ONBOARDING.md`, `docs/PORTABILITY-CONTRACTS.md` §9.2) now says the
  same smaller true thing: **untested, unsupported, out of scope**, with the
  honest remainder kept — the client is pure Python and imports nothing
  platform-specific on its authoring path, so authoring is the half one would
  *expect* to work, and a downstream user who wants Windows is welcome to
  pursue it on their own clone. Documentation only: **`runner serve`'s typed
  Windows refusal (`runnerPlatformUnsupported`) is unchanged**, because
  promises change and behaviour does not.

- **The loader's co-residency refusal says who can still reach it.** With the
  judge-column release seam in place, a sequential panel never arrives at
  `_assert_gpu_capacity`'s "another model is already resident" refusal, so
  advice that pointed only at manual unloading would misdescribe who is
  standing there. The message now names the callers that genuinely need two
  models AT ONCE — a judgeScore sweep panel (every judge's model is held for
  the whole grid, because judging is interleaved with the selection), an
  interactive/API load beside a resident model, or another process on the
  device — and keeps the unload/use-the-study-model/pin-an-external-judge
  remedies for exactly those. The refusal's typed shape, its
  `advice_complete` marking, and the margin (`_GPU_LOAD_HEADROOM_BYTES`,
  reviewed and left alone) are unchanged.

- **The residual-norm denominator's two averaging rules stopped sharing one
  stamp.** `residualNormConvention: "wholeCorpusMean-v1"` was defined by the
  shared convention module as the **per-position** mean over every measured
  corpus position — and was also written by every vector-sidecar writer, which
  measures something else: `extract`, `extract_grand_mean` and `vectors
  backfill-norms` (both engines) pool through the activations path, where each
  capture already holds the mean norm over *its own* reading window and those
  per-text numbers are then averaged with equal weight per text. Two rules,
  one string, in direct violation of that string's own "bump the version when
  the averaging RULE changes" contract. The Mac's `extractGrandMean` emitted
  both from one function — the token bank's per-position tally for a
  `neutral-token-bank` denominator, the per-text average otherwise — under the
  single stamp. The second rule now has its own: **`perTextMean-v1`**, defined
  beside `wholeCorpusMean-v1` with the same rigor, and every writer stamps the
  rule it applied (extraction, backfill and the pooled grand-mean branches →
  `perTextMean-v1`; the tally → `wholeCorpusMean-v1`). The rules coincide at
  any single-position reading (`last token` and friends) or where every window
  is the same length, and diverge at a pooled reading (`mean from token k`,
  `mean content from token n`) over variable-length texts — the case no test
  discriminated, now pinned on both engines by a fixture whose two texts are
  read over 2 and 6 positions and whose two rules give 6.0 and 4.0.
  **Nothing on disk is rewritten and nothing refuses.** A `wholeCorpusMean-v1`
  stamp on an existing sidecar was written by a per-text writer (no tally
  number has ever reached a sidecar on either engine), so it is grandfathered
  as exactly that, documented in the convention module and in METHODS; and
  because the string is read only by display and provenance surfaces —
  `display_label`, the α-default convention note, the OptVec packaging
  advisory — never by a gate, an old-stamp and a new-stamp artifact cannot
  refuse against each other. What changed is that a reader of a
  pooled-reading denominator can now tell which weighting produced it.

- **The neutral token-bank draw no longer leans on `random.sample`.** The
  server chose which token positions to bank with `random.sample` seeded from
  `int(corpusHash[:16], 16) % 2**63`. CPython guarantees reproducibility
  across versions only for `Random.random()` — `sample`'s algorithm is
  explicitly allowed to change — so an interpreter upgrade could have silently
  rebuilt a neutral-PC basis from different positions while every stamp said
  the recipe was identical, and a basis is not the kind of artifact whose
  bytes anyone notices drifting. The draw is now the Mac's, exactly:
  SHA-256-derived seed (first 8 bytes, big-endian), SplitMix64, seeded partial
  Fisher–Yates, in a new `steering/token_bank_downsampling.py` that is the
  line-for-line twin of `TokenBankDownsampling.swift` — **so the two engines
  select byte-identical rows for the same corpus and cap**, where before the
  seed, the generator and the cap all differed. Twin literals pin the seed,
  the RNG stream and the selected indices on both sides, so no future runtime
  can move the draw undetected, and the contract is written down in
  PORTABILITY-CONTRACTS §12, which said nothing about the bank before. The
  default per-layer CAP deliberately did not converge (4096 on the Mac behind
  a memory preflight, 2048 on the server, which has none): a cap is a memory
  bound rather than a rule, and doubling an unguarded transient on the engine
  that runs on shared cluster GPUs buys nothing. Pass the same `maxTokenRows`
  on both engines for a bit-identical bank. **No pinned artifact moved** — a
  basis travels by `neutralPCBasisHash`, the SHA-256 of its own bytes, so
  every pinned basis keeps verifying; the draw only decides what a *new* basis
  is built from, and a rebuild of the same corpus now banks different
  positions than it did before this release. One edge case converged with the
  algorithm: a cap of `0` or less now selects nothing, where the server read
  it as "uncapped" and would have banked the whole corpus.

- **Swift's element-wise mean accumulates in `Double`.**
  `SteeringVectorMath.mean` — and with it `meanDifference`,
  `grandMeanDifference` and the PCA centring that calls through it — summed
  float32 rows sequentially, an error of order N·ε against numpy's pairwise
  ~log₂(N)·ε. That difference, not any recipe divergence, was the ceiling on
  cross-engine agreement for a re-derived grand mean (~1e-4..1e-3 relative in
  unlucky cases). Rows stay float32 (the deliberate cross-engine storage
  dtype) and the result stays `[Float]`; only the accumulator is `Double`,
  cast once at the end, which moves this engine's value *toward* the exact
  mean and therefore toward numpy's. `ConceptExtractor.neutralMeanPerLayer`
  has always accumulated this way. Values may move in the last float32 ulp.

- **Concept screening splits are drawn from the stimulus CONTENT, and the
  reported numbers move.** *Read this before comparing a concept's held-out
  accuracy or split-half cosine against a number recorded before this
  release: they are not the same statistic.* The two screening diagnostics
  used to be split positionally, and the two engines did not even split the
  same way — the server held out the last ~20% of each class **in file order**
  and halved on even/odd rows, while the Mac held out `index % 5 == 4`. So the
  number depended on how the stimulus file happened to be ordered (a file
  authored in topic runs handed its last topic block over whole as the
  "held-out" set — pessimistic; a parity split put adjacent near-duplicates on
  both sides of the halves — optimistic), it showed no variance because the
  split was deterministic, and the same data scored differently on the two
  engines. Both now sort each class's rows ascending by the lowercase SHA-256
  hex of the row's UTF-8 text and take every 5th of that order as the test set
  (halves on its parity) — the rule the reading-probe validation split has
  used since 2026-07-13, extended to these. Content-derived means shuffling
  the file changes nothing, both engines select the same rows byte for byte,
  and no RNG is involved to diverge. Sorted-order rather than `hash % 5` keeps
  the exact ~20% / 50% proportions the positional rules had, so `testCount`
  does not wander between concepts. The floor is now one rule as well — six
  stimuli per class for held-out, four for split-half — where the Mac
  previously reported a held-out "accuracy" over a one-row test set. Scope is
  screening only: `scenario_accuracy` over `validation.jsonl`, the actual
  circularity firewall, is untouched, no promote gate reads these numbers, and
  nothing frozen embeds them. Pinned by a committed cross-engine fixture whose
  topic-blocked case appears twice, in two different row orders, selecting the
  same rows both times (2026-08-28 audit, F3).

- **A renamed duplicate can be measured against its source run.** The
  measurement-drift tolerance compared whole manifests minus the tolerated
  fields — and `name` is inside the content hash, so the sanctioned
  duplicate-never-edit path (duplicate a study, pin a new rubric and panel
  onto the duplicate, evaluate against the ORIGINAL run) refused on the one
  field duplication itself must change, and the only working path was
  mutating the source study in place. The epoch comparison now blanks `name`
  on both sides, by the tolerance's own rule: a rename cannot have affected
  a byte of the source run's generations. The rename is named in the
  tolerated-drift stamp like any other tolerated field, and `promote` —
  which never tolerates — still refuses a renamed manifest. Both engines.

- **`judgeValidity` accepts a single-judge panel, on both engines.** The gate
  required ≥ 2 distinct judges so the report could carry inter-rater
  agreement; the maintainer's ruling is that a researcher may declare any
  number of judges including exactly one. A single-coder design now freezes
  cleanly and carries a `judgePanelTooSmall` advisory — loud, never blocking —
  saying that no agreement statistics will exist for its codings, and the
  coding report records `fieldAgreement` as **absent with that reason**
  (`fieldAgreementAbsentReason`) rather than as an empty list, which would
  read as "agreement was measured and there was none". Zero judges is the
  state the gate now refuses: a judged instrument with no judge codes
  nothing. Multi-judge behaviour, including the distinctness rule, is
  unchanged. `pin-rubric`'s advisory was reworded off the old gate
  requirement, which it would otherwise still be asserting.

### Fixed

- **A declared evaluation-sampling design can no longer be frozen into a
  study that could never execute it.** The `evaluationSampling` declaration
  applies to the per-response coding instrument only — the paired-rubric
  evaluation path refuses every sampling request unconditionally, because a
  per-condition record count does not name a set of (baseline, variant)
  pairs. Verification, however, checked only the declaration's own shape and
  never the pinned rubric's MODE, so a study carrying both a declaration and
  a paired rubric verified, froze — permanently, and a frozen declaration can
  never be cleared — and then refused at evaluate every single time it ran.
  Both engines now report a typed violation at verify/freeze naming both
  facts and both repairs, and `experiment set-evaluation-sampling` refuses
  with the same sentence when the study ALREADY pins an incompatible rubric.
  The mode is read by the evaluate path's own predicate (`parse_rubric` /
  `ResponseCoding.parseRubric`), never by a second reading that could drift
  from it. Legacy tolerance is deliberate: a declaration with no rubric
  pinned yet stays clean (the declaration may precede the rubric), a
  per-response rubric plus a declaration stays clean, and a manifest with no
  declaration — every frozen study written before this — gains nothing.
  Pair-level sampling is explicitly NOT implemented: defining a seeded draw
  over pairs is a design decision nobody has taken, and the gate is the fix.

- **The Local Engine Details pane's `site qualify` no longer reports a
  profile nobody is running.** The qualify subprocess inherited the app's
  working directory (`/` when launched from Finder) and no `STEERLAB_ROOT`,
  so its serverProfile check derived the artifact root from `getcwd()` and
  failed on `metadataRoot: /.steerlab does not exist`. The argv now pins
  `--root` to the same workspace root the serve step passes. Engine-side,
  env-supplied profile paths (`STEERLAB_ROOT`, `STEERLAB_METADATA_ROOT`, and
  the optional asset/run/archive/node-cache roots) expand `~` and `$VAR` at
  the one place they become profile fields — launchers that never ran a
  shell (managed processes, launchd, cron) pass them verbatim, and the
  literal spelling was probed, reported, and created as-is.

- **The MPS cache trim could kill the process — a crash, not a warning.**
  `free_device_memory` guarded its `torch.mps.empty_cache()` on the MODULE
  existing (`hasattr(torch, "mps")`) and wrapped the call in a `try`. Neither
  guard is the right question. On a torch build whose `torch.mps` module is
  present while `torch.backends.mps.is_available()` is False, the call reaches
  a backend that was never initialized and takes the whole process down with
  SIGSEGV (exit 139) — there is no Python exception, so the `except` never
  runs and every model release, every registry eviction, and every judge
  column boundary is a place the server can simply die. Reproduced by an
  external reviewer on a Mac sandbox with MPS unavailable; this project's own
  suites never saw it because the machines they run on have MPS available.
  Availability is now asked FIRST (itself `hasattr`-guarded for a torch old
  enough to predate the backend) and gates the call, so on an unavailable
  backend the trim does not HAPPEN rather than being caught. The CUDA trim and
  the `gc.collect()` are unchanged.

- **A judged evaluate on a one-slot server can finally judge sequentially.**
  The column release seam landed so a panel needing its models one at a time
  would pay the MAX of their weights instead of the sum — but `evaluate`'s
  capacity guard still refused any foreign local judge whenever
  `STEERLAB_MAX_LOADED_MODELS < 2`, decided per judge inside the resolution
  loop, BEFORE the seam it was supposed to make room for could ever run. The
  capability was unreachable on exactly the registry it was built for, and the
  integration test missed it by passing `max_loaded=2` into `evaluate` while
  its fake residency held one slot. The guard now runs ONCE over the whole
  panel and asks `judge_slots_required` for the run's largest single moment —
  columns loaded so far intersected with columns still needed, plus the study
  model when a later stage still generates — so a five-judge panel of five
  distinct models runs in one slot, while a panel that genuinely wants a model
  back after a second one has loaded still refuses, saying which moment costs
  two. A caller with no release seam is priced at the whole panel and the
  refusal says so. The sweep's rule is deliberately untouched:
  `_judge_preflight` requires SIMULTANEOUS residency because a judgeScore
  sweep interleaves judging with selection and holds every judge's model for
  the whole grid. Two instruments, two honest arithmetics. The integration
  tests now drive the production guard with one capacity number.

- **An evicted model is released by every owner, not just the registry.**
  `ModelRegistry._evict` dropped the slot's reference and trimmed the
  allocator, but `ServiceState.model` — the model `/api/load` put there —
  still pointed at the same container, so the weights stayed alive and the
  trim reclaimed nothing. A release that reports GiB freed and frees none is
  worse than no release. The registry now carries an eviction listener called
  after the slot is unregistered and BEFORE the trim; the service clears its
  own reference by identity, so only the exact container that was released is
  forgotten and an unrelated eviction never blanks the active model. Explicit
  clearing, matching how the registry hands its own reference back — not a
  weakref.

- **Model release speaks identities, not slugs.** `judge_models_still_needed`
  and `ModelRegistry.release_models` named bare `modelID`s while judges pin
  `(model, revision, dtype)` — and `--judge-pin` makes a same-slug,
  two-revision panel expressible. Slug vocabulary read those two containers as
  one model: the finished OLD-revision container matched the next column's
  still-needed name, nothing was released, and it survived as dead weight
  beside the one that had just loaded — recreating the co-residency OOM the
  seam exists to prevent. `(modelID, revision, canonical dtype)` triples now
  flow through the still-needed computation, the release call, and the release
  log line, which prints the revision prefix it released. The registry keys
  containers by `(modelID, revision, requested dtype, device)`, so dtype is
  genuinely part of the container key and belongs in the identity; `device` is
  the registry's own choice, not something a judge pins, and rides only in the
  release record. A bare slug is refused rather than silently widened into
  "every revision of this model".

- **`set-system-prompt` stops naming a delivery route the run does not
  take.** Both engines derived the echoed `delivery` from the model family
  alone, so a `rawCompletion` study on a system-role family reported
  `systemTurn` — while the renderer, correctly, prepends the frame to the raw
  prompt, because rawCompletion renders no chat template and no family has a
  system turn to offer there. Execution was always right; only the echo lied.
  `promptMode` is now asked first and a rawCompletion study reports the third
  honest value, `promptPrepend`, spelled identically on both engines, with the
  human line and `docs/CLI-REFERENCE.md`'s enumeration saying the same thing.
  `chatAssistant` keeps the family split unchanged.

- **A Gemma Scope report row must NAME the feature it is matched against.**
  The requested feature id got the exact-integer predicate in the previous
  round, but the row side of the match still ran through `int()` — so a report
  row whose `feature` is `7.5` truncated to 7 and satisfied a request for
  feature 7, and `true` became 1. The decoder values of a different dictionary
  entry would then have been imported under the requested feature's name.
  A row whose feature fails the same predicate is no longer a match; it is
  skipped, and when no valid row matches, the existing not-found refusal fires
  and nothing is written. `7.0` still names seven — the predicate refuses
  fractions and booleans, not JSON's habit of writing whole numbers as floats.

- **A sharded submission's walltime prices the largest shard AND its startup.**
  `_check_walltime` divided the record estimate by K exactly and stopped
  there. Two things were missing, both under-prices. The largest shard runs
  `ceil(records ÷ K)` — an uneven split hands someone the extra record and the
  wall has to fit THAT job — and every child pays a fixed startup, the model
  load above all, whatever slice of the matrix it draws: exact division priced
  a 1-record shard of a `--parallel 4` submission at essentially nothing, when
  it is a model load with one record after it. The per-shard estimate is now
  `ceil(records ÷ K) ÷ rate × margin + PREFLIGHT_JOB_STARTUP_HOURS`, and the
  basis string shows both terms. The startup constant is 15 minutes, rounded
  UP from this repository's own recorded cold-load observations (the live 10+
  minute load off `/work` that made `/api/load/stream` an SSE route, and the
  ~12 MB/s mmap-fault measurement behind node-local staging, both 2026-07-17)
  — a preflight that under-states startup approves a wall the job cannot
  finish in, and a warm cache simply comes in under the estimate. Unsharded
  jobs pay it too: one job is still a job, and it loads the model before its
  first record.

- **A judge-load failure names its real cause.** The local-judge load wrapper
  replaced every loader error with "install the model on the server" — good
  advice for the raw hub dump it was written against ("check your internet
  connection" is misleading on an air-gapped node), and precisely wrong for
  the engine's own capacity refusal, whose text already named the right
  remedies. The observed cost: a co-residency refusal (another model
  resident, headroom short) surfaced as an install instruction for a model
  that was already installed. The loader's typed refusals now carry an
  `advice_complete` marker and the wrapper carries their prose through
  verbatim, adding only the judge's name; raw hub dumps stay summarized.
  The Swift twin is deliberately unchanged: it decides on a presence check
  before the loader is asked, so "not installed" is the one possible cause
  there.

- **PCA deflation stops at the data's EFFECTIVE rank, not its theoretical
  one.** The rank cap added earlier in this cycle bounded the component count
  by `rows − 1`, which is what the SHAPE could hold, not what the cloud
  contains — so mathematically rank-one, non-axis-aligned rows asked for three
  components returned three, with explained-variance shares `[1.0, 1.9e-15,
  1.5e-16]`: normalized float32 residue handed back as if it were a direction,
  the exact failure the cap was written to prevent, arriving through the other
  door. `extract()` then projected the concept vector's component along those
  arbitrary directions OUT of the science vector. The `min_variance` path had
  its own version — a target of 1.0 against a first share of 0.9999999 kept
  deflating in pursuit of a gap that is itself round-off. Both engines now cap
  at `min(count, rows − 1, columns)` (the column count is a real bound the old
  cap omitted) and stop deflating once the residual trace falls below a
  scale-relative floor of the ORIGINAL total variance:
  `deflationResidualTraceFloorEpsFactor · (rows + columns) · eps²`, a named
  twin constant whose factor of 8 was calibrated against 120 measured clouds —
  round-off residues topped out at 0.0093 of that unit, genuine ones bottomed
  at 2.2e+03, and 8 sits between. Components computed before the stop are
  bit-identical: the cross-engine parity fixture passes unmodified, and 60
  random full-rank clouds compare exactly against the old loop (review round
  11, F2).

- **`ComputeChoiceAccessory` states its main-actor isolation.** The type
  builds `NSTextField`/`NSSegmentedControl`/Auto Layout constraints and took
  the segmented control's callback through a `nonisolated` relay, which under
  the strict toolchain produced a 29-warning isolation cascade in one 83-line
  file. `@MainActor` on the type and on the relay records a fact rather than
  imposing a rule — the panel is assembled on the main thread and AppKit
  delivers control actions there — and the single caller (`WorkspaceSelector`,
  a SwiftUI `View`) was already isolated, so no hop was needed anywhere.
  Twenty-nine warnings gone, none added (review round 11, F6).

- **`sweep: null` clears like every other protocol field.** `sweep` was the
  one key in the vocabulary whose shape gate spelled `"sweep" in fields`
  instead of `fields.get("sweep") is not None`, so an explicit null was
  refused — *sweep must be an object, got NoneType* — before it could reach
  the null-clears loop below it, whose whole promise is that every field in
  this vocabulary clears that way. A declared grid was therefore removable
  only by hand-editing the manifest, which is the one repair this store
  exists to make unnecessary. The non-dict, non-null refusal is unchanged: a
  string still cannot be a sweep block, and a refusal still writes nothing
  (review round 11, F4).

- **A Gemma Scope layer must be a real integer.** Both the route
  (`POST /api/gemmascope/run`, and its `import-id` sibling next door) and the
  importer took `int(body["layer"])`, so `2.5` truncated to `2` and `true`
  became `1` — and a truncated layer can then PASS the SAE-agreement check
  against the WRONG layer, which is a silent scientific error, not a typing
  nit. One predicate now guards every entry point (`gemma_scope.coerce_layer`):
  a JSON integer, or a finite integral float (`2.0` is layer 2 — JSON has one
  number type), with `bool` excluded explicitly; anything else refuses under
  the existing *layer must be an integer* contract, at the route's own 400 and
  in the importer's own `ValueError` style, before anything is written. This
  is also cross-engine parity: the Swift decoder (`GemmaScopeReportVector`)
  has always refused fractionals, and the Python engine was the one out of
  step (review round 11, F5). The **feature** field had the identical shape
  one column over — `2.5` truncated to *feature 2* and imported the wrong
  dictionary entry outright, and the report importer's row match coerced both
  sides so even a string `"7"` selected a row — so the same predicate now
  guards every feature entry point too: both import routes, the report
  importer, and both by-id importers (found by the F5 fix's own agent while
  in the code, verified and closed in the same landing).

- **A `layerCount` that no integer can hold refuses instead of crashing.**
  Both engines had a representability hole in the pole-mirror sidecar read.
  Swift's gate was `value <= Double(Int.max)`, and `Double(Int.max)` rounds
  UP to 2^63 — so exactly 2^63 was admitted and the following `Int(_:)`
  TRAPPED, a crash rather than a refusal on a hostile or corrupt sidecar; the
  gate is now `Int(exactly:)` and the trapping conversion is gone, not merely
  unreachable. Python's guard called `float()` on the raw value, so a
  400-digit integer raised a bare `OverflowError` past every typed refusal;
  integers are now range-checked as integers against a named bound and floats
  are handled on their own branch, so nothing converts before it is
  validated. The twin refusal sentence and its repair are unchanged on both
  engines, and every shape that refused before still refuses (review round 11,
  F3).

- **An explicit JSON null CLEARS a protocol field instead of bricking the
  manifest.** The client's `set-protocol` gates every sampling field with
  `is not None`, so a null passed them all ungated — and the persistence loop
  then WROTE it. `Manifest.from_dict` raises `TypeError` on a null
  `temperature`, so every later verb died before it could name the problem,
  `verify` included: one client call left a draft that no verb could read.
  The loop now pops the key, which is what the site's own comment always
  claimed ("a JSON null clears like an absent key on decode") and what makes
  the gates above it sound. It is also the symmetric affordance — the Swift
  writers clear with `""`, the client clears with `--set temperature=null`,
  and both land on a key that is simply absent (review round 10, F1).

- **A local sweep judge cannot pin a dtype the study never loads.** `--judge-pin
  <name>=<revision>[:<dtype>]` made a judge's precision declarable, but the
  one-model-slot rule compared only model and revision. A same-model judge
  pinned to a different dtype judged through the container the sweep already
  held — at the STUDY's precision — while `resolvedJudges` carried its own
  dtype into the provenance: the stamp-says-what-never-ran shape the revision
  check was added to close, one field over. The rule now refuses at sweep
  start, names both dtypes, and offers the two repairs (drop the judge's dtype,
  or use a claude judge). Comparison is canonical, so `bf16` and `bfloat16` are
  one dtype; a judge that declares NO dtype inherits the study's and never
  trips it (review round 10, F2).

- **The Mac's HTTP protocol route gates `temperature` and `maxTokens`.** The
  route checked `samplesPerItem` and `seedPolicy` and assigned their two
  neighbours unchecked, so a negative temperature or a zero `maxTokens`
  reached the panel fields while the note `saveProtocol` would have raised
  went nowhere — the route answering ok over a declaration the store refuses.
  All four now share one decision, in the store setter's own sentences, so the
  route and `experiment set-sampling` say the same thing to the same body
  (review round 10, F3).

- **The submit-time engine-lag advisory can see a development checkout.** The
  advisory read the payload's identity from `deployment-manifest.json` alone
  — and in developer mode the payload root IS the checkout, which has no
  manifest. The identity came back nil and the advisory never fired: it was
  structurally silent for exactly the payload shape of the 2026-08-27
  stale-engine incident it was written for. It now falls back to the dev
  checkout's git stamp through the same `devPayloadStamp` the status path
  uses — no second mechanism — and unknown still stays nil, because an
  advisory is never invented (review round 10, F4).

- **A value flag with no value is a malformed invocation, not a silent
  default.** The shared preprocessor kept a declared value flag that arrived
  without one, on the assumption that the verb would refuse it. The verbs
  that read flags through the strict reader do; the ones that read through
  the tolerant helper see nil and fall back to a DEFAULT — `experiment
  set-sampling <name> --temperature` wrote the sampling protocol at defaults
  and reported success. Both shapes now refuse at 64 before any verb runs:
  a value flag at end-of-args, and one whose next token is another of this
  verb's declared flags (`--temperature --json`, which ate the `--json`). The
  refusal names the metavar and carries the verb's synopsis as the repair.
  An explicit empty token is still a VALUE and still reaches the verb, because
  several verbs use `""` as their clear affordance; so is a flag-shaped token
  that is not one of this verb's flags (review round 10, F5).

- **Clearing the matched-norm control and describing it in one breath is
  refused.** `--control-margin ""` REMOVES the control block, and the clear
  fired before anything else was looked at — so `--control-margin ""
  --control-top-k 3` removed the control and discarded the width without a
  word, the flag-that-exits-0-having-done-nothing class this verb refuses
  everywhere else. Naming a sibling control flag alongside the clear now
  refuses, in the style of the winner-scope-plus-width contradiction beside
  it, and for the same reason: either half could be the one meant. A clear
  alone still clears (review round 10, F6).

- **Already-relative artifact references are normalized instead of passed
  through.** `workspaceRelative` relativized absolute paths and returned
  anything else verbatim, so `prompts/x`, `./prompts/x` and `prompts/a/../x`
  named one file and compared as three — and a re-declaration that spelled the
  path the other way read as a different file, which can drop the hash pin
  standing beside it. Relative references are now normalized LEXICALLY:
  leading `./` stripped, empty segments collapsed, `..` resolved against the
  components to its left, and no filesystem touched. A reference that escapes
  the root (`../outside`) is returned verbatim, for the same reason an
  outside-the-workspace absolute path is (review round 10, F7).

- **A commit that cannot finish takes its destination back out.**
  `_commit_no_replace` lands the destination and THEN drops the staging name;
  a failure in that last step propagated with the destination in place, and
  the callers' cleanup owns the temporaries, not the destination — a
  half-final artifact wearing the final name, which is the state
  `destinationOccupied` then refuses to repair. In `experiment.bundles` it was
  sharper still: the failure happens inside `_commit_one`, before the member
  reaches `landed`, so `_rollback` never knew the file was there. The
  staged-removal is now guarded in all three mirrors of the primitive
  (`steering.pole_mirror`, `experiment.bundles`, `client.runner` — the
  docstrings' own rule that a change to any belongs in all), and the pole
  mirror's caller keeps its both-or-neither: a promotion whose sidecar commit
  fails takes back the vectors file it already landed. The Swift twin commits
  with `moveItem`, an atomic rename with no separate cleanup step, so it has
  no such window (review round 10, F8).

- **A sidecar's `layerCount` must be a whole number of layers.** Both engines
  checked that the value was a NUMBER and then converted it: `2.5` truncated
  and stamped a mirror claiming a depth its source never had, `0` and `-3`
  stamped an impossible one, and a non-finite value reached the conversion —
  a bare `ValueError`/`OverflowError` past every typed refusal on the server,
  and a TRAP on the Mac. Finiteness, integrality and `≥ 1` are now checked
  before any conversion, on both engines, with the offending value named in
  the refusal. No upper bound was invented: no other sidecar reader on either
  engine bounds this key above (review round 10, F9).

- **`set-instrument-scope ""` clears a stale scope even when the prompts pin
  is broken.** The task-prompts guard and the file read ran before the
  empty-formats branch, so clearing refused in exactly the states that make
  clearing necessary: no pin at all, a pin whose file has moved, a pin that
  drifted. A stale scope was then unremovable except by hand-editing the
  manifest — the one repair this store exists to make unnecessary. Clearing
  derives nothing from the prompts and now runs first; DECLARING a non-empty
  scope still requires the pin and still reads it, because a scope is a
  selection over those rows (review round 10, F10).

- **A template-pair reader's score is a relative endpoint, and the docstring
  no longer claims otherwise.** `score_texts` / `scoreTexts` documented T+ as
  "the rendering the probe's center and scale were calibrated on". For an
  `unsupervisedTemplatePair` reader that is affirmatively wrong: the probe is
  fitted over BOTH renderings of the same stimuli, so its `projectionCenter`
  is the MIDPOINT of the T+ and T− train projections, while inference renders
  new text under T+ alone. Every such score therefore carries a systematic
  positive offset of about `|posMean − negMean| / (2·projectionScale)`, and
  `score > 0` is not concept presence — neutral T+-rendered text scores
  positive by construction. The prose now says so on both engines, at
  `classifiesPositive` / `classifies_positive` (valid only where the scored
  activation comes from the distribution the center was fitted on), in the
  RepE brief §1, and in the instrument table in CONDUCTING-A-STUDY. **No
  number changed**: the `repeReaderScore` instrument already reports a
  continuous endpoint compared across conditions, where the constant offset
  cancels, and the artifact's own train/held-out accuracies are computed over
  both renderings where the midpoint IS the right threshold. Supervised-content
  readers are unaffected in every respect. A new test pins the arithmetic — a
  T+ class-mean activation scores at exactly the documented offset — so the
  corrected prose cannot quietly drift back (2026-08-28 audit, F4).

- **The PC1 power iteration stamps whether it converged.** ≤200 float32
  iterations against a max-abs-delta tolerance, with no residual check and no
  convergence flag, meant a near-degenerate spectrum returned a wrong PC1
  silently: the audit reproduced |cos| = 0.148 against the TRUE second
  eigenvector at an eigenvalue ratio of 0.9945, deterministically and with no
  warning, and nothing in the artifact could say the direction was
  ill-defined (the explained variance looks perfectly normal — a wrong
  direction inside a near-tied 2-plane explains almost as much as the right
  one). Both engines now compute the relative Rayleigh residual
  ‖Gw − λw‖/λ after the iteration, return it beside the component, warn once
  above 1e-4, and stamp it into the reader artifact as `pc1PowerIteration`
  (`{converged, illConditioned, iterations, maxIterations, relativeResidual}`)
  next to the `pc1ExplainedVariance*` fields. The threshold is calibrated
  against the audit's own geometry and documented with its table at the
  constant: a 5% sample eigengap sits at ~2e-6 and does not warn — even though
  it legitimately uses all 200 iterations without meeting a 1e-7 float32 delta,
  which is why the residual and not `converged` is what gets thresholded —
  while the audit's failure sits at ~6e-3. **Warn and stamp, never refuse**:
  the result is deterministic and mirrored across engines, so a near-tied
  spectrum is a fact about the data to record, not malformed input to reject.
  Additive throughout — **the component is bit-identical** (the committed
  cross-engine PCA fixture passes unmodified), the stamp is absent on every
  reader written earlier, and no `recipeIdentityHash` can move, since recipe
  identity reads a closed list of sidecar keys and no reader field is in it
  (2026-08-28 audit, F5).

- **A materialized default is not manifest drift.** `experiment duplicate`
  decodes and re-encodes, so every non-optional defaulted field appears in
  the copy even when the donor's bytes never carried it — and the epoch
  comparison, over raw JSON where absent ≠ false, refused a duplicate's
  `recordTokenIDs: false` against its donor's absent key as generation-side
  drift: a refusal over a difference with no meaning. The comparison now
  canonicalizes default-valued keys to absent on both sides
  (`DEFAULT_VALUED_KEYS`, extensible); any non-default value still refuses,
  pinned in both directions. Python-only — the Swift comparison decodes both
  sides through the same struct and materializes symmetrically. And the
  stamped-mismatch epoch refusal stops offering `allowUnverifiedEpoch`, a
  flag consulted only in the unstamped branch — the offer sent an agent back
  to spend a queue slot learning it does nothing; it now names the real
  alternative (a measurement verb tolerates measurement-side drift and
  stamps what it tolerated).

- **`remote submit-bundle` can name the measurement verb's source run.** The
  duplicate re-measurement path (duplicate → pin rubric+panel → evaluate
  against the ORIGINAL run) worked locally (`experiment evaluate --run`) and
  in the node child (`bundle execute --source`), but the remote submission
  verb had no way to hand the child the flag its own help documents — and
  run discovery is scoped by experiment name, so a renamed duplicate's
  submission died at discovery ("no prior run with generations found") one
  statement before the epoch tolerance built to accept it. `remote
  submit-bundle --source <run-dir>` passes the override through (`sourcePath`
  on the wire, encoded only when given so older servers never see it), the
  envelope echoes `sourceRunRequested`, and the server keeps refusing an
  unreadable directory at submit time rather than on the allocation. Spelled
  `--source` — the one spelling every surface already uses.

- **`pin-rubric --judges` no longer wipes the judge pins it cannot see.**
  Re-declaring the panel replaced every row with nil `revision`/`dtype`, so a
  headless re-declaration silently destroyed pins written in the app and the
  study then refused at freeze for want of pins it used to have — the
  silent-drop class the sweep-selection merge exists to kill, one level down.
  The roster still replaces, but the pins merge field by field beneath it: a
  judge whose name, kind and model all survive keeps them, a judge whose
  model changed drops them (they identify the old bytes), and either way the
  echo says which under `result.inheritedFromExistingDeclaration` — the same
  key the selection merge uses. A `--judge-pin` naming no declared judge, or
  aimed at a judge kind that carries no pins, is refused at 64 rather than
  written and silently normalized away.

- **One artifact, one dose: the residual-norm denominator table now answers
  the same way in every verb, on both engines.** A `residualNormPerLayer`
  shorter than the artifact's depth used to produce four different outcomes
  from the same bytes — the server's condition path substituted 0.0 and
  refused as `degenerateData`, its sweep and variant paths clamped to the
  last entry and dosed the deepest layers with a shallower layer's number,
  the Mac condition path clamped too, and an EMPTY table indexed `[-1]` on
  the Mac and crashed outright. Three of the four were silent, which meant a
  sweep comparing layers could be comparing a denominator it shared. Two
  gates close it. At LOAD, both engines tie the table's length to the
  artifact's layer count and refuse a short one by name, with both numbers in
  the sentence: no writer produces a short table (extraction measures one
  norm per layer, `backfill-norms` writes exactly `layerCount`, the SAE
  by-id import slices the donor), so a short one is malformed rather than
  legacy. Absent stays legal and untouched — OptVec, J-lens and Gemma Scope
  report imports are BORN with no norms and acquire them through the
  backfill, and refusing them would strand three whole families. At USE, the
  four injection-building sites read the table through one accessor that
  refuses an uncovered layer in a sentence byte-identical across the engines.

- **A condition slot naming a concept that was never extracted refuses on the
  server, and is caught at verify.** The Mac has always thrown here; the
  server's `_condition_injections` did `continue`, so the slot vanished and
  the condition executed weaker — or, with one slot, as an unlabelled
  baseline — under a steered arm's name, with nothing in the run record
  saying so. The refusal is now the Mac's sentence verbatim, and
  `Manifest.verify` gained the condition-slot check the Mac's `verify()`
  already had, so the state is caught before a run is scheduled instead of
  after a model has loaded. SAE latent arms keep their carve-out: they live
  in their own collection, name features rather than attached concepts, and
  have their own declaration check.

- **SAE latent arms refuse to run on the Mac instead of quietly not
  happening.** This engine carries latent conditions faithfully and executes
  none of them — no local run path reads them — while their presence
  suppresses the baseline-only refusal, because on the engine that DOES run
  them they are perfectly good arms. A latent-only study therefore ran
  BASELINE ALONE and looked complete: the 2026-08-11 declared-`studyType`
  incident through a different door. `experiment run` now refuses before the
  model loads, naming latent execution as server-only and carrying the
  package-and-submit repair. Mixed manifests refuse too, deliberately — a
  partial run whose record says nothing about the arms it skipped is the
  failure this whole family of refusals exists to stop. `verify` and `freeze`
  stay open: a latent study authored on a Mac and submitted to a server is
  entirely legal.

- **Ad-hoc generate cells bound their injection layer instead of silently
  doing nothing.** `/api/generate` and `/api/generate/stream` clamped the
  layer they looked the vector row up with and then built the cell with the
  RAW request value, and nothing downstream revalidated: a layer past the
  model's depth dispatched to no hook at all and returned UNSTEERED output
  with HTTP 200, while a layer between the artifact's depth and the model's
  injected the artifact's LAST row where the artifact describes nothing. Both
  now refuse with a 400 naming the valid range and the depth it came from.
  Refusal rather than a shared clamp: the frozen-run paths resolve the layer
  once and use that value for both purposes, but this is the open playground,
  and a cell that quietly moves to a layer nobody asked for is a wrong number
  wearing a 200.

- **PCA in count mode stops at the data's rank.** `n` centred rows span at
  most `n − 1` dimensions, and the residual after that many deflations is
  float round-off — whose Gram trace is tiny but positive, which is exactly
  what the power iteration's relative degenerate-start floor accepts. Asking
  for more components than the data has therefore returned rounding noise
  normalised into unit "components", indistinguishable in the result from
  real directions: four rows at `count: 6` returned six, the last three
  carrying explained variances around 1e-15 — and the neutral-PC projection
  then removed the concept vector's component along those three arbitrary
  directions. Both engines now cap at `min(count, rows − 1)`, the bound the
  variance-target branch and the neutral-bank path always applied. Clamped,
  not refused, with an advisory when the request is trimmed: the PC count is
  a study-level knob applied to whatever neutral corpus each concept has, so
  over-asking is an honest declaration rather than an error.

## [0.9.3] — 2026-08-27

Everything new since the internal `v0.9.2` cut, which was never
published. The section below it stays the cumulative description of what
a first source release contains; 0.9.3 is the tag that description will be
published under, and the two are read together.

The theme is fidelity. The axes an extraction is read along became declarable,
transmissible, and provable rather than implied; four verbs the headless study
path had been missing arrived; and four rounds of external review were spent
turning quiet paths loud.

### Added

- **Four verbs the headless study path was missing.** `experiment detach` is
  attach's inverse — all-or-nothing, refused (`conceptInUse`) while any
  condition, sweep-selection instrument, variant condition, or perturbation
  policy still names the concept, because a detach that orphaned a declaration
  would be exactly the silent drop this instrument exists to prevent; the
  grand-mean corpus follows its targets out. `experiment set-sweep-grid` owns
  the sweep's layer × alpha axes, its instrument files, and its per-cell token
  budget, which until now were reachable only from the app's Optimizations
  panel — so the only headless way to obtain a grid was `duplicate`, which
  brings the donor study's concepts along as passengers that get swept but
  cannot be cited. Both axes must ascend with no repeats (`sweepGridRule`), the
  layer axis is stored as depth fractions and echoed both ways, and one rule
  answers the CLI, the HTTP route, and the panel. `authoring prompt <kind>`
  renders the generation prompt for each of five kinds of missing study data
  from a hashed template registry in `prompts/authoring-prompts/`: a
  workspace's own copy wins, each emission stamps both the wording's hash and
  the emission's, counts and shapes default while nothing that describes the
  study ever does, and the emitter is never the acceptor of what it asks for.
  `vectors mirror-poles` mints the opposite pole of a contrastive direction as
  an artifact with provenance instead of a hand-flipped mystery — a bit-exact
  IEEE sign-bit flip under a required new concept name, with `negatedFrom` and
  `polesSwappedFromSource` stamps, the sign-invariant statistics (norms and the
  whole residual-norm denominator family) preserved so α means the same dose,
  the neutral-mean tensors left alone, and the recipe identity hash dropped so
  promotion can never mistake a mirror for its source.
- **Representation Engineering, implemented in full.** The template-mediated
  RepE reader described in the block below reached that description in this cut:
  sign fixed by held-out classification per the paper
  (train-majority survives only as a stamped, reasoned fallback), the best
  layer stamped as a recommendation and never a silent selection, T+/T−
  instruction-pair templates for the paper's unsupervised construction with a
  seeded orientation draw the reference implementation lacks, and a declarable
  chat-template rendering that puts the LAT token where `rep_token=-1`
  actually reads on an instruct model. Reader-derived directions apply the
  probe's orientation, carry full provenance, and can attach — refusing α
  until their norm denominator is backfilled. Explained variance is now of the
  difference cloud, the power iteration's degenerate-start guard is real, the
  PCA path gained a cross-engine numeric fixture, and the normalization
  previously credited to RepE Appendix C.1 is attributed as ours at all four
  sites. `docs/REPE-IMPLEMENTATION-BRIEF.md` exists for those citations to
  land on.
- **The designated-reference recipe, on every surface that had promised it.**
  `ExtractionMethod.designatedReference` and `experiment attach --method
  designatedReference --reference <concept>` had existed since July, but the
  SwiftUI concept builder could not author it, the recipe enum could not name
  it, and the server's extract route would have accepted the method string and
  silently extracted from the *paired* files with no reference pinned. All
  three are closed: a builder family that routes the dataset pane to story
  rows, refuses a self-reference with repair text, gates the save on both
  corpora existing, and restores both its recipe and its reference pin when an
  existing story concept is selected; a local build that mirrors the CLI
  lifecycle exactly; a server build that pushes both corpora and verifies the
  pin through a response echo, with its own typed refusal
  (`ReferenceNotApplied`) for a server too old to honour it; and the browser
  workbench's own reference picker. The Python route refuses a missing or
  unknown reference at declaration time, in attach's words.
- **Reading position and extraction rendering as declared axes.**
  `experiment attach --reading-position '<label>'` on both command lines and
  the authoring route: eight positions, strict-parsed — writers never fall
  back — mutually exclusive with the legacy `--pool-from`, and refusing an
  unknown label or a template role under raw rendering at declaration time,
  hours before a GPU would have found out. Two of the eight are new:
  `contentOffset(k)` counts back into what the stimulus itself said rather
  than into the template's trailing scaffolding, and `meanContentFromToken(n)`
  pools content tokens only. `--extraction-rendering` gains a `voice` of
  `user` or `assistant`, where the assistant render is obtained by subtracting
  two template renders rather than by hand-written markers, and the
  combinations that mean nothing under it refuse by type. Absent stays
  byte-identical everywhere, but an explicit position moves the recipe
  identity, because position *is* identity. Both axes travel: `attach` copies
  a pinned artifact's rendering as it copies its position, `verify` gained the
  rendering-contradiction twin of the position check, and server-side
  extraction accepts the whole declaration with a response echo the client
  verifies, so an older server can no longer drop a declared axis in silence.
  Extraction diagnostics also gained per-direction logit-lens vocabulary — the
  top promoted and suppressed tokens at the declared validation depths — as an
  instrument, never a gate.
- **The app grows the surfaces the engine already had.** A Reader Lab that
  shows the faithful RepE pipeline and renders the engine's refusals verbatim:
  a template picker that marks T+/T− pairs rather than hiding mismatches,
  single-stimulus dataset authoring, a held-out split control that says when
  the sign rule will stand down, and per-layer results carrying sign
  convention, fallback reason, and variance basis. Reading position and
  extraction rendering get one shared control pair in the study-attach row and
  the concept builder, leading with a "method default" that declares nothing.
  Selecting in Data › Inventory now renders in the display pane, and a
  selected study shows its manifest there. The judge picker asks whether a
  candidate repository can answer a question at all — a text-generation
  architecture in `config.json` and a chat template — instead of offering
  every snapshot in the Hugging Face cache; OpenRouter judges, a complete
  backend the robustness path had never wired, route through one dispatch
  shared with the local and server paths, offered only when a key is present.
  The Prompts row gained a numeric field beside its stepper and states the
  coherence file's actual supply instead of truncating silently.
- **A workspace contract that can prove it is the machine's.** The generated
  `AGENTS.md` header now declares a SHA-256 of the body it wrote. A hash that
  matches the body is proof of machine ownership, so an app update refreshes
  such a file to the shipped contract — atomic replace, one info notice — at
  every workspace open and every CLI verb, while a hash that no longer matches
  is an edit and the file is the researcher's, untouched. Legacy hashless
  headers keep the advisory-only behaviour until one manual regeneration
  graduates them. The contract itself gained §4.3's `--reading-position` and
  `--extraction-rendering`, §4.15's sweep workflow (the concept-swap chain
  with `detach` last, the grid dialog, and the missing-data rule ending at
  independent review), and §8's `cluster auth open` — the documented move for
  an expired SSH master, and one only a human can answer.

### Changed

- **`repeLAT` is now `pairedDifferencePCA`.** What that family computes was
  never LAT, and the label now says so: **paired-difference PCA
  (RepE-inspired)** in prose, `pairedDifferencePCA` in code. No artifact
  moves — the sidecar `recipeMethod` value stays `"repeLAT"` and the manifest
  method stays `"lat"`, permanently, because they are written bytes.
- **`set-protocol` refuses an unknown key instead of dropping it.** On all
  three surfaces — the Python store, the HTTP authoring route, and the Mac's
  `POST /api/experiment/protocol`, where a default `JSONDecoder` had been
  discarding out-of-vocabulary keys with no warning at all — an unknown key
  now refuses before anything is written, naming the key and listing the
  closed vocabulary; valid keys in the same invocation do not land either.
  `outcomeInstruments` and `sweep` join that vocabulary, which
  `docs/PORTABILITY-CONTRACTS.md` had claimed for them while neither was
  actually accepted. **Behaviour break, deliberate:** a script relying on the
  client's old tolerate-and-warn (exit `0` plus an `ignored` list) now stops
  at `64`.
- **A judging run never downloads weights on your behalf.** Selecting an
  uninstalled curated judge tier used to reach the hub loader and pull up to
  35 GB outside the named, cancellable Install flow. Uninstalled tiers are now
  listed flagged and refused before a single generation — at the picker, at
  study evaluate, and in the coding loops alike — and local judges a server
  workspace would skip are flagged up front, quoting the route's own sentence.
  One `JudgeReadiness` rule (provider pin, key presence, installation,
  capability, in execution's order) answers the picker, the Run gate, and
  execution.
- **Panels stop paying for their data before they may draw.** Switching to the
  Agents tab used to run two full `runs/` walks, a config decode per run
  directory, and a SHA-256 of every saved agent artifact — synchronously, on
  the main actor, inside `onAppear`. A summary-index layer loads row-ready
  entries off the main actor and defers hashing and robustness-report reads to
  a background phase after the list is visible, latest-wins, with the previous
  rows on screen while a rescan runs; the dashboard, the Studies panel, and the
  optimization-runs view moved onto the same pattern. No split-view geometry
  changed.
- **The Optimizations panel saves through the sweep-grid gate.** It validated
  with its own copy of the checks, minus the two ascent rules, so the app could
  save a grid the CLI refuses. It now writes through the same fully-gated store
  verbs the CLI and the route use, with the selection validated before the grid
  write so a refusal on either half leaves the manifest untouched, and a live
  caption resolving typed fractions to absolute layers at the pinned model's
  depth.

### Fixed

Four rounds of external review — the fourth through the seventh — account for
most of what follows. Their findings are grouped by class rather than listed.

- **Cleanup that proves ownership.** Every unlink in the runner goes through
  one primitive that proves the name still refers to the reserved inode before
  removing it, so a foreign file moved onto a staging path survives cleanup and
  the refusal says so. Evidence staging lives on one file descriptor from
  reservation to commit, with the published inode proven to be the verified one
  (`stagingPathHijacked`, `stagedBytesChanged`), and the portable ledger rides
  the same transactional no-replace commit.
- **Reading-position and rendering fidelity.** Python artifact-attach carries
  all eight reading positions in the Swift twin's codable shape instead of
  collapsing six of them to `lastToken`. Unknown keys under a `chatTemplate`
  rendering are typed refusals on both engines, at declaration and on sidecar
  reads alike, so a misspelled `addGenerationPrompt` can no longer quietly
  become the default. Swift's recorded-raw decode refuses parameters exactly as
  declaring does.
- **Held-out sign provenance.** Derivation is convention-aware: under held-out
  pair agreement the fitted direction ships unflipped, and a train/held-out
  disagreement is stamped rather than silently resolved. The companion claim
  that the same interaction distorts `heldOutAccuracy` was audited and refuted
  — the probe is sign-invariant by construction, now pinned by test.
- **Depth witnesses.** Cached model depth is collected only from artifacts that
  state they cover it (a new `coversModelDepth` stamp), requires revision
  agreement, and refuses on conflict rather than choosing a network; a pinned
  copy of a partial source can no longer launder itself full. Reader-derived
  artifacts are partial by construction, and the depth-display paths pass the
  pinned revision the resolver already accepted.
- **Emission and packaging.** The authoring-prompt registry ships inside the
  wheel, so a `pip install` with no checkout beside it renders prompts instead
  of refusing with a prerequisite no repair could satisfy; a byte-identity gate
  keeps the packaged copies equal to `WorkspaceSeed/`. Custom reader templates
  dry-run the job's own render before any canonical byte moves,
  `promptInstanceHash` identifies the emission beside the wording's hash, and
  authoring counts are typed, ceilinged, and cross-checked.
- **Smaller corrections.** J-lens fp32 promotion unwinds itself on a mid-loop
  exception; a whitespace-only composition level stamps null instead of
  claiming a contribution, and two of them compose to nothing whichever side
  the blank is on; chat-template sidecars must be non-empty regular files whose
  JSON parses; evidence refreshes carry their own generation counter and
  snapshot verification; and client evidence downloads are gitignored, because
  study data never belongs in this checkout.

## [Unreleased] — first source release

The first public form of SteerLab: a buildable source tree for a
concept-steering workbench, complete enough for an outside researcher, or
their coding agent, to run a defensible study end to end.

### Added

- **The steering core.** Concept-agnostic extraction (contrastive activation
  addition, PCA over difference vectors, grand-mean contrast against a
  reference corpus, linear reading probes, and import of sparse-autoencoder
  features for cross-checking), residual-stream injection that fires on every
  decode step rather than only during prefill, and activation capture — all
  through vendored, hook-capable model implementations, since upstream model
  code exposes no residual-stream hooks. Steering strength is reported in
  units of the residual-stream norm at the layer, measured on a pinned
  reference corpus.
- **The experiment lifecycle and its firewall.** An experiment is a recipe:
  every input is pinned by SHA-256 alongside the options used to derive
  vectors from it, and runs re-derive rather than reuse stored bytes. Freeze
  is one-way and gated on a pinned model revision, scope-matched validation
  evidence, judge and variant validity, and a clean data repository; forcing
  it is loud and stamps which gates were skipped. Runs are immutable
  directories carrying a manifest snapshot, content hash, generations,
  metrics, and substrate metadata; an epoch guard refuses to analyze a run
  against a manifest it was not produced under.
- **The measurement layer.** Layer × alpha sweeps that select by a declared,
  manifest-level criterion; promotion of a sweep-selected cell into a variant
  artifact carrying its birth certificate; a screen → promote → confirm funnel
  with disjoint prompt pools; paired judging against a pinned rubric and judge
  panel; answer-token log-probability instruments for categorical outcomes;
  per-condition capability batteries; matched-norm random controls; and
  headless statistics with paired bootstrap confidence intervals, Wilcoxon
  tests, and multiplicity correction.
- **Two engines.** A Swift/MLX engine for Apple silicon and an independent
  Python/PyTorch engine for CUDA, sharing one artifact model and checked
  against each other by committed golden fixtures and a `vectors compare`
  parity verb. The Python engine adds durable jobs, seeded multi-sample
  stochastic runs with per-record RNG isolation, and a Slurm and SSH
  deployment path driven by versioned site profiles.
- **An agent-driveable command surface.** A `steerlab` binary installed by
  `scripts/install-cli.sh` that runs with no environment and no checkout on
  its PATH; `--json` across the study path emitting exactly one versioned
  envelope on stdout with all diagnostics on stderr; typed refusals carrying
  a stable gate id and a concrete repair; distinct exit codes for malformed
  invocation, gate refusal, not-found, and failure; and an `AGENTS.md`
  written into every workspace as the contract to hand a coding agent.
- **Workspaces.** Study data lives in a plain folder — its own git repository
  with `prompts/`, `experiments/`, and `runs/` — created by
  `steerlab workspace init`, never inside the code checkout. Freeze commits
  the workspace and snapshots every pinned input beside the manifest.
- **Representation Engineering, implemented and labelled as such.** The
  template-mediated RepE reader (Zou et al., arXiv:2310.01405): a hashed task
  template registry, the LAT token at the rendered scaffold's final position,
  mean-centred PCA over paired differences, both of the paper's contrast
  constructions (a supervised content contrast and the unsupervised T+/T−
  instruction pair), held-out selection of sign and layer, persisted fit
  parameters reused at inference, and either rendering — a raw scaffold or the
  family chat template. Its reading direction converts to a steering vector
  through an explicit, provenance-stamped conversion that is never described
  as reproducing the paper's control experiments. The separate
  PCA-over-difference-vectors family is called **paired-difference PCA
  (RepE-inspired)**, because it borrows the paper's arithmetic and none of its
  pipeline; the per-pair normalization and norm-matching it adds are ours and
  are attributed as ours. `docs/REPE-IMPLEMENTATION-BRIEF.md` carries the
  schemas and the itemised faithful-vs-departure table, including what is not
  implemented (LoRRA control training, strided control bands, prompt-span
  steering).
- **Documentation and legal files.** A generated CLI reference, a methods
  note, a RepE implementation brief, an end-to-end study guide, a
  results-architecture note, this changelog, plus `LICENSE` (Apache-2.0),
  `NOTICE`, `SECURITY.md`, and `CITATION.cff`.

### Known limitations

- No signed or notarized macOS application, and no packaged Python engine:
  the app runs from a developer launcher and the engine is an editable
  install from this checkout.
- Python dependencies declare version floors rather than a lockfile, so two
  sites can resolve different `torch` and `transformers` versions.
- Outside token mode, several mutating routes on the Python server remain
  reachable on loopback without authentication. See `SECURITY.md`; hardening
  is in progress.
- Local Swift runs are greedy-only — the run loop requires `temperature == 0`
  and a single seed, and stamps every generation record accordingly. Studies
  that need sampling run on the Python engine.
- Cluster site profiles do not yet represent every field a site may need, and
  parts of the remote environment are still generated from bootstrap
  constants rather than from the profile.
