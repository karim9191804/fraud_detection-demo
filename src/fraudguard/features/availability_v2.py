"""Explicit candidate input eligibility; unavailable context is never fabricated."""

from dataclasses import dataclass
from enum import StrEnum


class InputProfile(StrEnum):
    TRANSACTION_ONLY = "TRANSACTION_ONLY"
    HISTORY_ENRICHED = "HISTORY_ENRICHED"
    GRAPH_ENRICHED = "GRAPH_ENRICHED"


@dataclass(frozen=True)
class ProfileEligibility:
    profile: InputProfile
    eligible: bool
    unavailable_reasons: tuple[str, ...]


def candidate_input_profiles(
    *, known_account: bool, known_customer: bool,
    history_coverage: str, known_counterparty: bool,
    kyc_available: bool, payment_context_available: bool,
    graph_snapshot_available: bool,
) -> tuple[ProfileEligibility, ...]:
    """Report context eligibility without implying a trained model or approved manifest."""
    if history_coverage not in {"CERTIFIED_COMPLETE", "CERTIFIED_EMPTY", "PARTIAL",
                                "MISSING", "CONFLICTING", "UNCERTIFIED"}:
        raise ValueError("Unknown coverage state")
    context_reasons = tuple(
        code for missing, code in (
            (not known_account, "UNSEEN_ACCOUNT"),
            (not known_customer, "UNSEEN_CUSTOMER"),
            (not known_counterparty, "UNSEEN_COUNTERPARTY"),
            (not kyc_available, "KYC_UNAVAILABLE"),
            (not payment_context_available, "PAYMENT_CONTEXT_UNAVAILABLE"),
        ) if missing
    )
    history_reasons = (() if history_coverage in {"CERTIFIED_COMPLETE", "CERTIFIED_EMPTY"}
                       else (f"HISTORY_{history_coverage}",))
    graph_reasons = (() if graph_snapshot_available else ("GRAPH_UNAVAILABLE",))
    return (
        ProfileEligibility(InputProfile.TRANSACTION_ONLY, True, context_reasons),
        ProfileEligibility(InputProfile.HISTORY_ENRICHED, not history_reasons,
                           context_reasons + history_reasons),
        ProfileEligibility(InputProfile.GRAPH_ENRICHED,
                           not history_reasons and not graph_reasons,
                           context_reasons + history_reasons + graph_reasons),
    )
