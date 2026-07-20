from __future__ import annotations

import pytest
from pydantic import ValidationError

from harness_demo.models import (
    BatchRequest,
    DataItem,
    JudgeAnalysis,
    JudgeDecision,
    LabelDefinition,
    LabelerAnalysis,
    LabelerRecord,
    LabelingPolicy,
    RevisionCode,
)
from harness_demo.policy import assess_judgment, label_support


def records(*labels: list[str]) -> list[LabelerRecord]:
    return [
        LabelerRecord(
            item_id="a",
            agent_id=f"labeler-{index}",
            provider=f"provider-{index}",
            analyzed_at="2026-07-20T00:00:00+00:00",
            analysis=LabelerAnalysis(
                labels=value,
                confidence=0.9,
                reason="candidate",
                evidence=["AI"],
            ),
        )
        for index, value in enumerate(labels, start=1)
    ]


def test_consensus_judgment_is_accepted(policy: LabelingPolicy) -> None:
    candidates = records(*[["technology"]] * 4)
    assessment = assess_judgment(
        text="AI platform",
        records=candidates,
        analysis=JudgeAnalysis(
            decision=JudgeDecision.LABELED,
            labels=["technology"],
            confidence=0.95,
            reason="consensus",
            evidence=["AI"],
        ),
        policy=policy,
    )
    assert assessment.accepted is True
    assert assessment.codes == []
    assert assessment.label_support == {"technology": 4}


def test_unknown_unsupported_and_unverified_labels_are_rejected(
    policy: LabelingPolicy,
) -> None:
    candidates = records(*[["technology"]] * 4)
    assessment = assess_judgment(
        text="AI platform",
        records=candidates,
        analysis=JudgeAnalysis(
            decision=JudgeDecision.LABELED,
            labels=["invented", "finance"],
            confidence=0.99,
            reason="invalid judgment",
            evidence=["not in source"],
        ),
        policy=policy,
    )
    assert assessment.accepted is False
    assert set(assessment.codes) == {
        RevisionCode.UNKNOWN_LABEL,
        RevisionCode.UNSUPPORTED_LABEL,
        RevisionCode.UNVERIFIED_EVIDENCE,
    }


def test_split_votes_have_no_consensus(policy: LabelingPolicy) -> None:
    candidates = records(
        ["technology"],
        ["finance"],
        ["legal"],
        ["operations"],
    )
    assert label_support(candidates, policy) == {
        "technology": 1,
        "finance": 1,
        "legal": 1,
        "operations": 1,
    }
    assessment = assess_judgment(
        text="AI finance law project",
        records=candidates,
        analysis=JudgeAnalysis(
            decision=JudgeDecision.REVIEW,
            confidence=0.4,
            reason="split vote",
        ),
        policy=policy,
    )
    assert assessment.consensus_available is False
    assert assessment.accepted is False


def test_batch_rejects_duplicate_ids() -> None:
    with pytest.raises(ValidationError, match="unique"):
        BatchRequest(items=[DataItem(id="same", text="one"), DataItem(id="same", text="two")])


def test_policy_rejects_duplicate_taxonomy_and_missing_fallback(
    policy: LabelingPolicy,
) -> None:
    payload = policy.model_dump(mode="json")
    payload["labels"].append(payload["labels"][0])
    with pytest.raises(ValidationError, match="unique"):
        LabelingPolicy.model_validate(payload)

    with pytest.raises(ValidationError, match="fallback"):
        LabelingPolicy(
            version="bad",
            description="bad taxonomy",
            labels=[
                LabelDefinition(name="a", description="a"),
                LabelDefinition(name="b", description="b"),
            ],
            fallback_label="other",
        )
