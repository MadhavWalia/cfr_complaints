-- 0009 The run states after planning (LDR-0053): RETRIEVING while the plan's retrievals run, then
-- EVIDENCE_READY. A run whose release has no retrieval still ends at PLAN_READY.
ALTER TABLE case_run_event DROP CONSTRAINT ck_case_run_event_state;
ALTER TABLE case_run_event ADD CONSTRAINT ck_case_run_event_state CHECK (state IN (
    'ADMITTED', 'UNDERSTANDING', 'SELECTING', 'ROUTING', 'PLANNING', 'PLAN_READY', 'RETRIEVING', 'EVIDENCE_READY',
    'FAILED', 'CANCELLED'));
