"""Deterministic five-provider ensemble for offline verification."""

from __future__ import annotations

from harness_demo.models import (
    DataItem,
    JudgeAnalysis,
    JudgeDecision,
    JudgeRevision,
    LabelerAnalysis,
    LabelerRecord,
    LabelingPolicy,
    ProviderSnapshot,
)
from harness_demo.policy import label_support
from harness_demo.providers.base import (
    NamedLabeler,
    ProviderEnsemble,
    endpoint_digest,
)


def _first_exact_match(text: str, keywords: list[str]) -> str | None:
    folded = text.casefold()
    for keyword in keywords:
        start = folded.find(keyword.casefold())
        if start >= 0:
            return text[start : start + len(keyword)]
    return None


class MockLabelerProvider:
    def __init__(self, index: int) -> None:
        self.index = index
        self.name = f"mock-labeler-{index}"

    def snapshot(self) -> ProviderSnapshot:
        return ProviderSnapshot(
            name=self.name,
            adapter="harness-demo-mock-labeler",
            model=f"keyword-labeler-v1-{self.index}",
            endpoint_digest=endpoint_digest("local-no-endpoint"),
            structured_output_method="deterministic",
            prompt_version="data-labeler-v1",
        )

    async def label(
        self, item: DataItem, policy: LabelingPolicy, *, agent_id: str
    ) -> LabelerAnalysis:
        del agent_id
        matches: list[tuple[str, str]] = []
        for definition in policy.labels:
            if definition.name == policy.fallback_label:
                continue
            evidence = _first_exact_match(item.text, definition.keywords)
            if evidence:
                matches.append((definition.name, evidence))
        matches = matches[: policy.max_labels_per_item]
        if not matches:
            matches = [(policy.fallback_label, item.text[: min(len(item.text), 30)])]
        return LabelerAnalysis(
            labels=[label for label, _ in matches],
            confidence=0.91 + self.index * 0.01,
            reason="offline deterministic labeler matched frozen taxonomy keywords",
            evidence=[evidence for _, evidence in matches],
        )


class MockJudgeProvider:
    name = "mock-ensemble-judge"

    def snapshot(self) -> ProviderSnapshot:
        return ProviderSnapshot(
            name=self.name,
            adapter="harness-demo-mock-judge",
            model="vote-judge-v1",
            endpoint_digest=endpoint_digest("local-no-endpoint"),
            structured_output_method="deterministic",
            prompt_version="data-labeling-judge-v1",
        )

    async def judge(
        self,
        item: DataItem,
        policy: LabelingPolicy,
        candidates: list[LabelerRecord],
        *,
        revision: JudgeRevision | None = None,
    ) -> JudgeAnalysis:
        del revision
        if any(marker in item.text.casefold() for marker in ("不确定", "缺少上下文", "ambiguous")):
            return JudgeAnalysis(
                decision=JudgeDecision.REVIEW,
                labels=[],
                confidence=0.45,
                reason="offline judge detected explicit semantic uncertainty",
            )
        support = label_support(candidates, policy)
        taxonomy_order = {label.name: index for index, label in enumerate(policy.labels)}
        labels = sorted(
            (label for label, count in support.items() if count >= policy.min_labeler_support),
            key=lambda label: (-support[label], taxonomy_order[label]),
        )[: policy.max_labels_per_item]
        if not labels:
            return JudgeAnalysis(
                decision=JudgeDecision.REVIEW,
                labels=[],
                confidence=0.4,
                reason="no label reached the frozen support threshold",
            )
        evidence = [
            excerpt
            for record in candidates
            for excerpt in record.analysis.evidence
            if excerpt in item.text
        ]
        evidence = list(dict.fromkeys(evidence))[:5]
        return JudgeAnalysis(
            decision=JudgeDecision.LABELED,
            labels=labels,
            confidence=0.97,
            reason="four-labeler vote met the frozen consensus threshold",
            evidence=evidence or [item.text[: min(len(item.text), 30)]],
        )


def create_mock_ensemble() -> ProviderEnsemble:
    return ProviderEnsemble(
        labelers=tuple(
            NamedLabeler(agent_id=f"labeler-{index}", provider=MockLabelerProvider(index))
            for index in range(1, 5)
        ),
        judge_agent_id="judge",
        judge=MockJudgeProvider(),
    )
