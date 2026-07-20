"""Deterministic validation of four-labeler votes and judge output."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from harness_demo.errors import InputValidationError, validation_error_summary
from harness_demo.models import (
    JudgeAnalysis,
    JudgeDecision,
    LabelAssessment,
    LabelerRecord,
    LabelingPolicy,
    RevisionCode,
)


def load_policy(path: Path) -> LabelingPolicy:
    try:
        return LabelingPolicy.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        detail = validation_error_summary(exc) if isinstance(exc, ValidationError) else str(exc)
        raise InputValidationError(f"invalid labeling policy {path}: {detail}") from exc


def label_support(records: list[LabelerRecord], policy: LabelingPolicy) -> dict[str, int]:
    support = {
        label: sum(label in record.analysis.labels for record in records)
        for label in policy.label_names
    }
    return {label: count for label, count in support.items() if count}


def assess_judgment(
    *, text: str, records: list[LabelerRecord], analysis: JudgeAnalysis, policy: LabelingPolicy
) -> LabelAssessment:
    """Apply deterministic taxonomy, vote, confidence, and evidence gates."""

    support = label_support(records, policy)
    consensus_available = any(count >= policy.min_labeler_support for count in support.values())
    verified_evidence = [evidence for evidence in analysis.evidence if evidence in text]
    codes: list[RevisionCode] = []

    if any(label not in policy.label_names for label in analysis.labels):
        codes.append(RevisionCode.UNKNOWN_LABEL)
    if len(analysis.labels) > policy.max_labels_per_item:
        codes.append(RevisionCode.TOO_MANY_LABELS)
    if any(
        label in policy.label_names and support.get(label, 0) < policy.min_labeler_support
        for label in analysis.labels
    ):
        codes.append(RevisionCode.UNSUPPORTED_LABEL)
    if (
        analysis.decision is JudgeDecision.LABELED
        and policy.require_grounded_evidence
        and not verified_evidence
    ):
        codes.append(RevisionCode.UNVERIFIED_EVIDENCE)

    accepted = (
        analysis.decision is JudgeDecision.LABELED
        and analysis.confidence >= policy.judge_confidence_threshold
        and consensus_available
        and not codes
    )
    if accepted:
        reason = "judge output passed taxonomy, vote, confidence, and evidence gates"
    elif not consensus_available:
        reason = "the four labelers produced no label with sufficient support"
    elif analysis.decision is JudgeDecision.REVIEW:
        reason = "judge declared semantic uncertainty"
    elif analysis.confidence < policy.judge_confidence_threshold:
        reason = "judge confidence is below the automatic-label threshold"
    elif codes:
        reason = "judge output contains deterministic structural defects"
    else:
        reason = "judge output requires human review"

    return LabelAssessment(
        accepted=accepted,
        codes=list(dict.fromkeys(codes)),
        reason=reason,
        verified_evidence=verified_evidence,
        label_support=support,
        consensus_available=consensus_available,
    )
