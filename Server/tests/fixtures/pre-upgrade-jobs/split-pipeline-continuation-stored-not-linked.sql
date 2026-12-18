-- A split pipeline's job store, as the controller of release 0.9.26 left it
-- when it stopped after it had stored the continuation's record and before
-- it linked that record on the split run's own.
--
-- Written by that controller (the two continuation methods are unchanged
-- between the 0.9.26 tag and the commit before the 2026-12-18 review
-- repairs), over the two-part run -> analyze pipeline of the sharding
-- tests, with a scheduler that took the one submission as job 9001. Dumped
-- with sqlite3's own dump, and changed in three ways only: the workspace
-- root is @ROOT@, the four run directories are @SHARD0@, @SHARD1@,
-- @MERGED@, and @PIPELINE@, and the owner rows name no machine.
--
-- What it shows: the continuation b7ae93b8d0c7 names its split run
-- (parentJob), and the split run ae83455d7327 is still "merging", with no
-- result, no continuationJob, and no continuationAttempt.
BEGIN TRANSACTION;
CREATE TABLE job_logs (
                    job_id TEXT NOT NULL,
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    message TEXT NOT NULL
                );
INSERT INTO "job_logs" VALUES('ae83455d7327',1,1797636787.956285,'all 2 shard(s) succeeded — merging partials');
INSERT INTO "job_logs" VALUES('ae83455d7327',2,1797636787.9587112,'shard merge: assembling 14 records from 2 shard(s) → @ROOT@/runs/@MERGED@');
INSERT INTO "job_logs" VALUES('ae83455d7327',3,1797636787.9654131,'shard merge complete → @ROOT@/runs/@MERGED@ (shard partials kept: @SHARD0@, @SHARD1@)');
INSERT INTO "job_logs" VALUES('ae83455d7327',4,1797636788.100445,'pipeline continuation seeded → @ROOT@/runs/@PIPELINE@ (run stage adopted from @ROOT@/runs/@MERGED@; remaining: analyze)');
INSERT INTO "job_logs" VALUES('b7ae93b8d0c7',5,1797636788.1020641,'pipeline continuation of sharded run ae83455d7327: remaining stage(s) analyze over the merged run, as Slurm job 9001');
CREATE TABLE job_owners (
        job_id TEXT PRIMARY KEY, host TEXT NOT NULL, pid INTEGER NOT NULL,
        allocation_json TEXT, instance TEXT);
INSERT INTO "job_owners" VALUES('4577cb8791fc','controller.invalid',1,NULL,'00000000-0000-0000-0000-000000000000');
INSERT INTO "job_owners" VALUES('072d846df158','controller.invalid',1,NULL,'00000000-0000-0000-0000-000000000000');
INSERT INTO "job_owners" VALUES('ae83455d7327','controller.invalid',1,NULL,'00000000-0000-0000-0000-000000000000');
INSERT INTO "job_owners" VALUES('b7ae93b8d0c7','controller.invalid',1,NULL,'00000000-0000-0000-0000-000000000000');
CREATE TABLE job_recoveries (
        seq INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL,
        timestamp REAL NOT NULL, actor_host TEXT NOT NULL, actor_pid INTEGER NOT NULL,
        previous_owner_json TEXT NOT NULL, evidence TEXT NOT NULL,
        reason TEXT NOT NULL, review_token TEXT NOT NULL);
CREATE TABLE jobs (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    started_at REAL,
                    finished_at REAL,
                    result_json TEXT,
                    error TEXT,
                    requested_resources_json TEXT,
                    output_artifacts_json TEXT,
                    executor TEXT,
                    executor_job_id TEXT,
                    cancellation_requested INTEGER NOT NULL DEFAULT 0,
                    capability_snapshot_json TEXT
                );
INSERT INTO "jobs" VALUES('4577cb8791fc','study-submit-bundle-shard','succeeded',1797636787.9540548,NULL,1797636787.9540548,'{"runDirectory": "@ROOT@/runs/@SHARD0@"}',NULL,'{}','[]','slurm','0',0,'{}');
INSERT INTO "jobs" VALUES('072d846df158','study-submit-bundle-shard','succeeded',1797636787.954519,NULL,1797636787.954519,'{"runDirectory": "@ROOT@/runs/@SHARD1@"}',NULL,'{}','[]','slurm','1',0,'{}');
INSERT INTO "jobs" VALUES('ae83455d7327','study-submit-bundle','merging',1797636787.9550359,1797636787.9550359,NULL,NULL,NULL,'{"recordsDirectory": "@ROOT@/records", "shardChildren": ["4577cb8791fc", "072d846df158"], "shardMerge": {"bundlePath": "@ROOT@/bundle.tar.gz", "dtype": "auto", "experiment": "upgraded", "packageEvidence": false, "submissionDirectory": "@ROOT@/sub", "targetRoot": "@ROOT@", "verb": "pipeline"}, "walltime": "00:30:00"}','[]','slurm',NULL,0,'{}');
INSERT INTO "jobs" VALUES('b7ae93b8d0c7','study-submit-bundle-continuation','submitted',1797636788.101553,NULL,NULL,'{"parentJob": "ae83455d7327", "recordsDirectory": "@ROOT@/records"}',NULL,'{"parentJob": "ae83455d7327", "recordsDirectory": "@ROOT@/records", "scriptPath": "@ROOT@/sub/slurm-continuation/run.sbatch", "walltime": "00:30:00"}','[]','slurm','9001',0,'{}');
CREATE TABLE merge_acceptance_requests (
                    job_id TEXT PRIMARY KEY,
                    requested_at REAL NOT NULL,
                    review TEXT
                );
CREATE INDEX idx_job_logs_job_seq
                ON job_logs(job_id, seq)
            ;
DELETE FROM "sqlite_sequence";
INSERT INTO "sqlite_sequence" VALUES('job_logs',5);
COMMIT;
