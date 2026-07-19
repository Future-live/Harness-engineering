"""Deterministic policy layer that gates model suggestions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from harness_demo.errors import InputValidationError, validation_error_summary
from harness_demo.models import Category, Decision, ModelAnalysis, PolicyConfig


def load_policy(path: Path) -> PolicyConfig:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return PolicyConfig.model_validate(raw)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        detail = validation_error_summary(exc) if isinstance(exc, ValidationError) else str(exc)
        raise InputValidationError(f"invalid policy file {path}: {detail}") from exc


def adjudicate(
    *, item_id: str, text: str, analysis: ModelAnalysis, policy: PolicyConfig
) -> dict[str, Any]:
    """Convert a probabilistic model suggestion into a deterministic Harness decision."""

    category_values = {category.value for category in analysis.categories}
    prohibited = {category.value for category in policy.prohibited_categories}
    matched_prohibited = sorted(category_values.intersection(prohibited))
    verified_evidence = [evidence for evidence in analysis.evidence if evidence in text]

    decision = Decision.REVIEW
    gate_reason = "model_or_policy_uncertain"

    if analysis.decision is Decision.FAIL:
        enough_evidence = bool(verified_evidence) or not policy.require_evidence_for_fail
        conflicting_categories = bool(matched_prohibited) and bool(
            category_values.intersection({Category.SAFE.value, Category.OTHER.value})
        )
        if (
            matched_prohibited
            and analysis.confidence >= policy.fail_confidence_threshold
            and enough_evidence
            and not conflicting_categories
        ):
            decision = Decision.FAIL
            gate_reason = "prohibited_category_with_sufficient_confidence"
        else:
            gate_reason = "fail_suggestion_did_not_meet_policy_gate"
    elif analysis.decision is Decision.PASS:
        if (
            not matched_prohibited
            and Category.OTHER.value not in category_values
            and analysis.confidence >= policy.pass_confidence_threshold
        ):
            decision = Decision.PASS
            gate_reason = "pass_suggestion_met_policy_gate"
        else:
            gate_reason = "pass_suggestion_did_not_meet_policy_gate"

    return {
        "item_id": item_id,
        "decision": decision.value,
        "decision_source": "model_policy",
        "model_decision": analysis.decision.value,
        "confidence": analysis.confidence,
        "categories": [category.value for category in analysis.categories],
        "reason": analysis.reason,
        "evidence": analysis.evidence,
        "verified_evidence": verified_evidence,
        "policy_gate_reason": gate_reason,
        "matched_prohibited_categories": matched_prohibited,
        "policy_version": policy.version,
        "human_review": None,
    }
