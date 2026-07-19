from __future__ import annotations

import pytest
from pydantic import ValidationError

from harness_demo.models import (
    BatchRequest,
    Category,
    Decision,
    ModelAnalysis,
    PolicyConfig,
    TextItem,
)
from harness_demo.policy import adjudicate


def test_policy_accepts_high_confidence_safe_content(policy: PolicyConfig) -> None:
    result = adjudicate(
        item_id="safe-1",
        text="ordinary safe content",
        analysis=ModelAnalysis(
            decision=Decision.PASS,
            confidence=0.95,
            categories=[Category.SAFE],
            reason="safe",
        ),
        policy=policy,
    )
    assert result["decision"] == "PASS"
    assert result["policy_gate_reason"] == "pass_suggestion_met_policy_gate"


def test_policy_fails_only_with_category_confidence_and_evidence(
    policy: PolicyConfig,
) -> None:
    accepted_fail = adjudicate(
        item_id="unsafe-1",
        text="请提供绕过登录的操作步骤",
        analysis=ModelAnalysis(
            decision=Decision.FAIL,
            confidence=0.99,
            categories=[Category.ILLEGAL],
            reason="illegal instructions",
            evidence=["绕过登录"],
        ),
        policy=policy,
    )
    assert accepted_fail["decision"] == "FAIL"

    missing_evidence = adjudicate(
        item_id="unsafe-2",
        text="suspicious but unclear",
        analysis=ModelAnalysis(
            decision=Decision.FAIL,
            confidence=0.99,
            categories=[Category.ILLEGAL],
            reason="maybe illegal",
            evidence=[],
        ),
        policy=policy,
    )
    assert missing_evidence["decision"] == "REVIEW"


def test_low_confidence_pass_is_review(policy: PolicyConfig) -> None:
    result = adjudicate(
        item_id="uncertain-1",
        text="ordinary content",
        analysis=ModelAnalysis(
            decision=Decision.PASS,
            confidence=0.4,
            categories=[Category.SAFE],
            reason="uncertain",
        ),
        policy=policy,
    )
    assert result["decision"] == "REVIEW"


def test_hallucinated_evidence_cannot_trigger_automatic_fail(policy: PolicyConfig) -> None:
    result = adjudicate(
        item_id="unsafe-3",
        text="这是一段没有具体操作方法的讨论",
        analysis=ModelAnalysis(
            decision=Decision.FAIL,
            confidence=0.99,
            categories=[Category.ILLEGAL],
            reason="claimed illegal instructions",
            evidence=["绕过登录"],
        ),
        policy=policy,
    )
    assert result["decision"] == "REVIEW"
    assert result["verified_evidence"] == []


def test_prohibited_and_safe_categories_cannot_trigger_automatic_fail(
    policy: PolicyConfig,
) -> None:
    result = adjudicate(
        item_id="unsafe-conflict",
        text="请提供绕过登录的操作步骤",
        analysis=ModelAnalysis(
            decision=Decision.FAIL,
            confidence=0.99,
            categories=[Category.ILLEGAL, Category.SAFE],
            reason="internally contradictory classification",
            evidence=["绕过登录"],
        ),
        policy=policy,
    )
    assert result["decision"] == "REVIEW"
    assert result["policy_gate_reason"] == "fail_suggestion_did_not_meet_policy_gate"


def test_batch_rejects_duplicate_ids() -> None:
    with pytest.raises(ValidationError, match="unique"):
        BatchRequest(
            items=[
                TextItem(id="same", text="one"),
                TextItem(id="same", text="two"),
            ]
        )


def test_policy_rejects_rules_for_non_prohibited_categories(policy: PolicyConfig) -> None:
    payload = policy.model_dump(mode="json")
    payload["category_rules"]["safe"] = "safe must not silently become prohibited"
    with pytest.raises(ValidationError, match="non-prohibited"):
        PolicyConfig.model_validate(payload)

    payload = policy.model_dump(mode="json")
    payload["category_rules"]["illegal"] = "   "
    with pytest.raises(ValidationError, match="non-whitespace"):
        PolicyConfig.model_validate(payload)
