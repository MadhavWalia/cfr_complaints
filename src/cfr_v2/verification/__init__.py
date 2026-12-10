"""C05 verification: the verification points for each routed claim and for the case (LDR-0046).

See lld/components/c05-planner/verification-stage.md. ``python -m cfr_v2.verification`` is the trial.
"""

from __future__ import annotations

from .build import Checked, ClaimOutcome, build_set, check_points
from .inputs import Links, MissingSectionError, case_call, case_level_items, claim_call, section_texts, services_input
from .program import VERIFY_PROGRAM_ID, VERIFY_VERSION, Verifier
from .run import VerificationContext, verify_case

__all__ = [
    "VERIFY_PROGRAM_ID",
    "VERIFY_VERSION",
    "Checked",
    "ClaimOutcome",
    "Links",
    "MissingSectionError",
    "VerificationContext",
    "Verifier",
    "build_set",
    "case_call",
    "case_level_items",
    "check_points",
    "claim_call",
    "section_texts",
    "services_input",
    "verify_case",
]
