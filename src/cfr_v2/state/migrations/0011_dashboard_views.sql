-- 0011 What Grafana's workers dashboard may read (LDR-0054): views in their own schema, and a role that
-- can read those views and nothing else.
--
-- The local Grafana has no login and makes every visitor an admin, so it never gets the cfr login. Its
-- login (python -m cfr_v2.state.dashboard_login) is a member of cfr_dashboard, which may only select
-- from these views. They show ids, states, times, counts and error class names: no case text.
CREATE SCHEMA dashboard;

-- Each worker, with its status worked out: a worker not seen for three heartbeats is LOST.
CREATE VIEW dashboard.workers AS
SELECT worker_id,
       CASE WHEN state <> 'STOPPED' AND last_seen_at < now() - make_interval(secs => 3 * heartbeat_sec)
            THEN 'LOST' ELSE state END AS status,
       lanes, batch_slots + realtime_slots AS slots, busy, code_version, heartbeat_sec,
       started_at, last_seen_at, stopped_at,
       EXTRACT(EPOCH FROM now() - last_seen_at)::float8 AS seen_sec_ago,
       EXTRACT(EPOCH FROM COALESCE(stopped_at, now()) - started_at)::float8 AS up_sec
FROM worker;

-- Each case running now: its worker, its attempt, the stage it is in and for how long.
CREATE VIEW dashboard.running AS
SELECT a.case_run_id, a.worker_id, a.lane, a.attempt, a.reclaimed, a.started_at,
       e.state AS stage, e.created_at AS stage_since,
       EXTRACT(EPOCH FROM now() - e.created_at)::float8 AS in_stage_sec,
       EXTRACT(EPOCH FROM now() - a.started_at)::float8 AS running_sec
FROM job_attempt a
JOIN workflow_job j ON j.case_run_id = a.case_run_id AND j.status = 'RUNNING' AND j.lease_owner = a.worker_id
LEFT JOIN LATERAL (
    SELECT state, created_at FROM case_run_event x WHERE x.case_run_id = a.case_run_id
    ORDER BY event_id DESC LIMIT 1
) e ON true
WHERE a.outcome IS NULL;

-- Every claim, and how it ended.
CREATE VIEW dashboard.attempts AS
SELECT case_run_id, attempt, worker_id, lane, reclaimed, queue_wait_sec, started_at, finished_at, outcome,
       error_type, EXTRACT(EPOCH FROM finished_at - started_at)::float8 AS duration_sec
FROM job_attempt;

-- The queue now, by lane.
CREATE VIEW dashboard.queue AS
SELECT lane, status, count(*)::int AS jobs, min(run_after) AS oldest_due
FROM workflow_job WHERE status IN ('QUEUED', 'RUNNING') GROUP BY lane, status;

-- Roles belong to the server, not one database: made once, granted in each database migrated.
DO $$
BEGIN
    CREATE ROLE cfr_dashboard NOLOGIN;
EXCEPTION WHEN duplicate_object THEN
    NULL;
END;
$$;
GRANT USAGE ON SCHEMA dashboard TO cfr_dashboard;
GRANT SELECT ON ALL TABLES IN SCHEMA dashboard TO cfr_dashboard;
