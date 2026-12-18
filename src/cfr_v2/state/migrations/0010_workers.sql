-- 0010 Workers and what each did (LDR-0054): for the workers dashboard.
--
-- Like workflow_job, both are scheduling bookkeeping, updated in place, and never say what a case
-- concluded. Ids, times, counts and error class names only: no case text, no error messages.

-- Each worker process: written when it starts, every heartbeat while it runs (idle too), and when it
-- stops. A RUNNING row whose last_seen_at is older than three heartbeats belongs to a lost worker.
CREATE TABLE worker (
    worker_id TEXT NOT NULL,
    state TEXT NOT NULL,
    lanes TEXT NOT NULL,
    batch_slots INTEGER NOT NULL,
    realtime_slots INTEGER NOT NULL,
    busy INTEGER NOT NULL DEFAULT 0,
    heartbeat_sec REAL NOT NULL,
    code_version TEXT,
    started_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    last_seen_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    stopped_at TIMESTAMP WITH TIME ZONE,
    CONSTRAINT pk_worker PRIMARY KEY (worker_id),
    CONSTRAINT ck_worker_state CHECK (state IN ('RUNNING', 'STOPPING', 'STOPPED')),
    CONSTRAINT ck_worker_stopped CHECK ((state = 'STOPPED') = (stopped_at IS NOT NULL))
);

-- Each claim of a job: which worker, when, and how it ended. Open (no outcome) while it runs.
-- RETRY: requeued after an infrastructure error; RELEASED: handed back at shutdown; LOST: its worker
-- stopped renewing the lease and another claimed the job.
CREATE TABLE job_attempt (
    case_run_id TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    worker_id TEXT NOT NULL,
    lane TEXT NOT NULL,
    reclaimed BOOLEAN NOT NULL,
    queue_wait_sec REAL NOT NULL,
    started_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    finished_at TIMESTAMP WITH TIME ZONE,
    outcome TEXT,
    error_type TEXT,
    CONSTRAINT pk_job_attempt PRIMARY KEY (case_run_id, attempt),
    CONSTRAINT fk_job_attempt_case_run_id_case_run FOREIGN KEY (case_run_id) REFERENCES case_run (case_run_id),
    CONSTRAINT ck_job_attempt_outcome CHECK (outcome IN ('SUCCEEDED', 'FAILED', 'RETRY', 'RELEASED', 'LOST')),
    CONSTRAINT ck_job_attempt_finished CHECK ((outcome IS NULL) = (finished_at IS NULL)),
    CONSTRAINT ck_job_attempt_error_type CHECK (error_type IS NULL OR error_type ~ '^[A-Za-z_][A-Za-z0-9_.]{0,99}$')
);
CREATE INDEX ix_job_attempt_worker ON job_attempt (worker_id, started_at);
CREATE INDEX ix_job_attempt_finished ON job_attempt (finished_at) WHERE finished_at IS NOT NULL;

-- A purge deletes a run's attempts too.
CREATE OR REPLACE FUNCTION cfr_purge_case_runs(ids TEXT[], why TEXT) RETURNS INTEGER LANGUAGE plpgsql AS $$
DECLARE
    runs TEXT[];
    bad TEXT;
    purged INTEGER;
BEGIN
    SELECT array_agg(DISTINCT id) INTO runs FROM unnest(ids) AS id;
    IF runs IS NULL THEN
        RETURN 0;
    END IF;
    PERFORM 1 FROM case_run WHERE case_run_id = ANY(runs) FOR UPDATE;

    SELECT string_agg(id, ', ' ORDER BY id) INTO bad FROM unnest(runs) AS id
        WHERE NOT EXISTS (SELECT 1 FROM case_run_retired x WHERE x.case_run_id = id);
    IF bad IS NOT NULL THEN
        RAISE EXCEPTION 'only retired runs can be purged; not retired: %', bad USING ERRCODE = 'check_violation';
    END IF;
    SELECT string_agg(case_run_id, ', ' ORDER BY case_run_id) INTO bad FROM workflow_job
        WHERE case_run_id = ANY(runs) AND status IN ('QUEUED', 'RUNNING');
    IF bad IS NOT NULL THEN
        RAISE EXCEPTION 'queued or running: %', bad USING ERRCODE = 'check_violation';
    END IF;
    SELECT string_agg(DISTINCT r.rerun_of, ', ') INTO bad FROM case_run r
        WHERE r.rerun_of = ANY(runs) AND NOT (r.case_run_id = ANY(runs));
    IF bad IS NOT NULL THEN
        RAISE EXCEPTION 'these have re-runs not purged with them: %', bad USING ERRCODE = 'check_violation';
    END IF;

    INSERT INTO case_run_purge (case_run_id, case_id, source_case_id, release_manifest_ref, rerun_of, retired_at, reason)
    SELECT r.case_run_id, r.case_id, c.source_case_id, r.release_manifest_ref, r.rerun_of, x.retired_at, why
    FROM case_run r JOIN "case" c ON c.case_id = r.case_id JOIN case_run_retired x ON x.case_run_id = r.case_run_id
    WHERE r.case_run_id = ANY(runs);

    PERFORM set_config('cfr.purging', 'on', true);
    DELETE FROM task_attempt WHERE case_run_id = ANY(runs);
    DELETE FROM task_execution WHERE case_run_id = ANY(runs);
    DELETE FROM step_checkpoint WHERE case_run_id = ANY(runs);
    DELETE FROM case_run_event WHERE case_run_id = ANY(runs);
    DELETE FROM job_attempt WHERE case_run_id = ANY(runs);
    DELETE FROM workflow_job WHERE case_run_id = ANY(runs);
    DELETE FROM case_run_retirement WHERE case_run_id = ANY(runs);
    DELETE FROM admission WHERE case_run_id = ANY(runs);
    DELETE FROM case_run WHERE case_run_id = ANY(runs);  -- re-runs and their sources together: checked at its end
    GET DIAGNOSTICS purged = ROW_COUNT;
    PERFORM set_config('cfr.purging', 'off', true);
    RETURN purged;
END;
$$;
