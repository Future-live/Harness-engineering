"""Deterministic bounded-loop control for the ensemble judge."""

from __future__ import annotations

from harness_demo.models import (
    JudgeAnalysis,
    JudgeRevision,
    LabelAssessment,
    LoopAction,
    LoopConfig,
    LoopEvaluationRecord,
    RevisionCode,
)

REVISION_INSTRUCTIONS: dict[RevisionCode, str] = {
    RevisionCode.UNKNOWN_LABEL: "Use only labels defined in the frozen taxonomy.",
    RevisionCode.UNSUPPORTED_LABEL: (
        "Select only labels supported by at least the configured number of independent labelers."
    ),
    RevisionCode.UNVERIFIED_EVIDENCE: (
        "If automatic labeling is justified, copy minimal evidence exactly from the input text; "
        "otherwise return REVIEW."
    ),
    RevisionCode.TOO_MANY_LABELS: "Do not exceed the configured maximum labels per item.",
    RevisionCode.NO_PROGRESS: "Terminal evaluator signal; never send it back to the model.",
}


def revision_instructions(codes: list[RevisionCode]) -> list[str]:
    return [REVISION_INSTRUCTIONS[code] for code in codes]


def evaluate_judgment(
    *,
    analysis: JudgeAnalysis,
    assessment: LabelAssessment,
    loop_config: LoopConfig,
    iteration: int,
    prior_analysis: JudgeAnalysis | None,
    evaluated_at: str,
) -> LoopEvaluationRecord:
    if assessment.accepted:
        return LoopEvaluationRecord(
            action=LoopAction.ACCEPT,
            reason="deterministic ensemble gate accepted the judge output",
            evaluated_at=evaluated_at,
        )

    if not assessment.consensus_available or not assessment.codes:
        return LoopEvaluationRecord(
            action=LoopAction.HUMAN_REVIEW,
            reason=assessment.reason,
            evaluated_at=evaluated_at,
        )

    if prior_analysis is not None and prior_analysis == analysis:
        return LoopEvaluationRecord(
            action=LoopAction.HUMAN_REVIEW,
            codes=[RevisionCode.NO_PROGRESS],
            reason="judge revision produced no change",
            evaluated_at=evaluated_at,
        )

    if iteration < loop_config.max_revision_rounds:
        return LoopEvaluationRecord(
            action=LoopAction.REVISE,
            codes=assessment.codes,
            reason="deterministic evaluator found a correctable judge defect",
            evaluated_at=evaluated_at,
        )

    return LoopEvaluationRecord(
        action=LoopAction.HUMAN_REVIEW,
        codes=assessment.codes,
        reason="judge defect remains after the frozen revision budget",
        evaluated_at=evaluated_at,
        budget_exhausted=True,
    )


def build_revision(
    *, evaluation: LoopEvaluationRecord, analysis: JudgeAnalysis, iteration: int
) -> JudgeRevision:
    if evaluation.action is not LoopAction.REVISE:
        raise ValueError("only REVISE evaluations can create judge revision")
    return JudgeRevision(
        next_iteration=iteration + 1,
        codes=evaluation.codes,
        prior_analysis=analysis,
    )
