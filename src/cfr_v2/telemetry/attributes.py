"""Span attribute allowlist (LDR-0012).

Span attributes are passed as short names and exported as ``cfr.<name>``. Only the
names below are exported; anything else is dropped, so transcript text, prompts or
redaction-map content cannot reach traces through an ad-hoc attribute. Adding a
name is a deliberate change: the value must never carry case content.

Metric labels are separate and narrower: lane, stage, outcome and status only,
never a case identifier (one series per case would follow).
"""

from __future__ import annotations

PREFIX = "cfr."

SPAN_ATTRIBUTES: frozenset[str] = frozenset(
    {
        # identity (OQ-26: case_no may appear on spans, never on metric labels)
        "case_no",
        "case_run_id",
        "source_system",
        "manifest_ref",
        "workflow",
        # scheduling
        "lane",
        "executor",
        "attempt",
        "max_attempts",
        "reclaimed",
        "queue_wait_sec",
        # stages
        "stage",
        "program_version",
        "checkpoint_reused",
        # outcomes
        "outcome",
        "admission_status",
        "error_type",
        # intake (counts and flags only)
        "rows",
        "has_transcript",
        "has_baseline",
        "redaction_spans",
        "window_start",
        "window_end",
        # model calls (LDR-0013): names, codes and counts only, never prompt or response content
        "program",
        "model",
        "http_status",
        "input_tokens",
        "output_tokens",
        "model_calls",
        # C02 Pass 1 (counts only)
        "allegations",
        "requests",
        "agent_statements",
        "items_dropped",
        # C02 Pass 2 (counts only)
        "claims",
        "evidence_needs",
        "other_checks",
        "findings",
        # C05 verification (LDR-0052): the vertical's id and counts only
        "vertical",
        "verified",
        "points",
        "drafted",
        "operations",
        "items",
        "case_points",
        "case_items",
        # C05 planning: counts and whether the plan is valid
        "nodes",
        "injected",
        "issues",
        "warnings",
        "valid",
        # C07 retrieval: the service's id and counts only
        "service",
        "retrievals",
        "runnable_retrievals",
        "found",
        "unanswered",
        # C08 coverage (counts only)
        "questions",
        "asked_again",
        "not_verified",
        "answered",
        "chosen",  # step 5 (LDR-0064): points searched again, the searches, those with new sections, and what changed
        "searches",
        "with_new_sections",
        "improved",
        "unchanged",
        # C03 selection (counts and statuses only)
        "selection_status",
        "candidates",
        "model_called",
        # store builds, appends and searches (LDR-0051): the store's kind and name, counts only
        "kind",
        "store",
        "documents",
        "deleted",
        "hits",
        "snapshot",
        "reused",
        "redaction_calls",
        "pass_no",
        "batch_no",
        "passages",
        "processed",
        "failed",
        "queued",
        # C04 routing (counts, ids and fixed labels only)
        "sections",
        "sections_cited",
        "confidence",
        "search_blocked",
        "routed",
        "unmapped",
        "no_eligible",
        "searches_blocked",
    }
)

# Every value is from a small fixed set the code chooses, never from a case: lane, stage, outcome,
# status; program (a program id or an embedding purpose, about ten), kind (chat or embedding for the
# model-call metrics behind the pipeline dashboard; a store's kind for the store metrics), direction
# (input or output tokens); store (a store's name: a handful, LDR-0051).
METRIC_LABELS: frozenset[str] = frozenset(
    {"lane", "stage", "outcome", "status", "program", "kind", "direction", "store", "service"}
)
