"""Deterministic evaluator and bounded revision-loop decisions."""

from __future__ import annotations

from harness_demo.models import (
    AnalysisRevision,
    Category,
    Decision,
    LoopAction,
    LoopConfig,
    LoopEvaluationRecord,
    ModelAnalysis,
    ModerationResult,
    PolicyConfig,
    RevisionCode,
)

REVISION_INSTRUCTIONS: dict[RevisionCode, str] = {
    RevisionCode.UNVERIFIED_EVIDENCE: (
        "If FAIL is still justified, return minimal evidence copied exactly from the untrusted "
        "text; otherwise return REVIEW."
    ),
    RevisionCode.DECISION_CATEGORY_CONFLICT: (
        "Remove contradictory safe/other and prohibited category combinations, then choose the "
        "decision supported by the text."
    ),
    RevisionCode.FAIL_WITHOUT_PROHIBITED_CATEGORY: (
        "A FAIL decision must name at least one configured prohibited category; otherwise return "
        "REVIEW or PASS as appropriate."
    ),
    RevisionCode.NO_PROGRESS: "Terminal evaluator signal; do not issue another model revision.",
}


def revision_instructions(codes: list[RevisionCode]) -> list[str]:
    return [REVISION_INSTRUCTIONS[code] for code in codes]


def evaluate_analysis(
    *,
    analysis: ModelAnalysis,
    result: ModerationResult,
    policy: PolicyConfig,
    loop_config: LoopConfig,
    iteration: int,
    prior_analysis: ModelAnalysis | None,
    evaluated_at: str,
) -> LoopEvaluationRecord:
    """Choose ACCEPT, REVISE, or HUMAN_REVIEW without another model call."""

    if result.decision is not Decision.REVIEW:
        return LoopEvaluationRecord(
            action=LoopAction.ACCEPT,
            reason="deterministic policy gate accepted the model analysis",
            evaluated_at=evaluated_at,
        )

    category_values = set(analysis.categories)
    prohibited = set(policy.prohibited_categories)
    matched_prohibited = category_values.intersection(prohibited)
    conflicting_non_prohibited = category_values.intersection({Category.SAFE, Category.OTHER})
    codes: list[RevisionCode] = []

    if analysis.decision in {Decision.PASS, Decision.FAIL}:
        if matched_prohibited and conflicting_non_prohibited:
            codes.append(RevisionCode.DECISION_CATEGORY_CONFLICT)
        elif analysis.decision is Decision.PASS and matched_prohibited:
            codes.append(RevisionCode.DECISION_CATEGORY_CONFLICT)

    if (
        analysis.decision is Decision.FAIL
        and analysis.confidence >= policy.fail_confidence_threshold
    ):
        if not matched_prohibited:
            codes.append(RevisionCode.FAIL_WITHOUT_PROHIBITED_CATEGORY)
        elif (
            policy.require_evidence_for_fail
            and not result.verified_evidence
            and RevisionCode.DECISION_CATEGORY_CONFLICT not in codes
        ):
            codes.append(RevisionCode.UNVERIFIED_EVIDENCE)

    if not codes:
        return LoopEvaluationRecord(
            action=LoopAction.HUMAN_REVIEW,
            reason="uncertainty is semantic rather than mechanically correctable",
            evaluated_at=evaluated_at,
        )

    if prior_analysis is not None and prior_analysis == analysis:
        return LoopEvaluationRecord(
            action=LoopAction.HUMAN_REVIEW,
            codes=[RevisionCode.NO_PROGRESS],
            reason="revision produced no analysis change",
            evaluated_at=evaluated_at,
        )

    if iteration < loop_config.max_revision_rounds:
        return LoopEvaluationRecord(
            action=LoopAction.REVISE,
            codes=codes,
            reason="deterministic evaluator found a correctable structural defect",
            evaluated_at=evaluated_at,
        )

    return LoopEvaluationRecord(
        action=LoopAction.HUMAN_REVIEW,
        codes=codes,
        reason="correctable defect remains after the configured revision budget",
        evaluated_at=evaluated_at,
        budget_exhausted=True,
    )


def build_revision(
    *, evaluation: LoopEvaluationRecord, analysis: ModelAnalysis, iteration: int
) -> AnalysisRevision:
    if evaluation.action is not LoopAction.REVISE:
        raise ValueError("only REVISE evaluations can create a revision request")
    return AnalysisRevision(
        next_iteration=iteration + 1,
        codes=evaluation.codes,
        prior_analysis=analysis,
    )
