-- 0012 The run states after retrieval (LDR-0062): COVERING while C08 judges the evidence, then COVERAGE_READY.
-- A run whose release has no coverage still ends at EVIDENCE_READY.
ALTER TABLE case_run_event DROP CONSTRAINT ck_case_run_event_state;
ALTER TABLE case_run_event ADD CONSTRAINT ck_case_run_event_state CHECK (state IN (
    'ADMITTED', 'UNDERSTANDING', 'SELECTING', 'ROUTING', 'PLANNING', 'PLAN_READY', 'RETRIEVING', 'EVIDENCE_READY',
    'COVERING', 'COVERAGE_READY', 'FAILED', 'CANCELLED'));
