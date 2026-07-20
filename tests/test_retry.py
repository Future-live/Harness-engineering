from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from harness_demo.config import Settings
from harness_demo.errors import TransientModelError
from harness_demo.models import (
    BatchRequest,
    DataItem,
    JudgeAnalysis,
    JudgeDecision,
    JudgeRevision,
    LabelerAnalysis,
    LabelerRecord,
    LabelingPolicy,
    RunState,
)
from harness_demo.providers.base import NamedLabeler, ProviderEnsemble
from harness_demo.service import HarnessService


class StaticLabeler:
    def __init__(self, index: int) -> None:
        self.name = f"retry-labeler-{index}"
        self.calls = 0

    async def label(
        self, item: DataItem, policy: LabelingPolicy, *, agent_id: str
    ) -> LabelerAnalysis:
        del item, policy, agent_id
        self.calls += 1
        return LabelerAnalysis(
            labels=["technology"],
            confidence=0.95,
            reason="static label",
            evidence=["AI"],
        )


class FlakyLabeler(StaticLabeler):
    async def label(
        self, item: DataItem, policy: LabelingPolicy, *, agent_id: str
    ) -> LabelerAnalysis:
        self.calls += 1
        if self.calls < 3:
            raise TransientModelError("temporary labeler outage")
        return LabelerAnalysis(
            labels=["technology"],
            confidence=0.95,
            reason="recovered labeler",
            evidence=["AI"],
        )


class StaticJudge:
    name = "retry-judge"

    def __init__(self, *, timeout_once: bool = False) -> None:
        self.timeout_once = timeout_once
        self.calls = 0

    async def judge(
        self,
        item: DataItem,
        policy: LabelingPolicy,
        candidates: list[LabelerRecord],
        *,
        revision: JudgeRevision | None = None,
    ) -> JudgeAnalysis:
        del item, policy, candidates, revision
        self.calls += 1
        if self.timeout_once and self.calls == 1:
            await asyncio.sleep(0.2)
        return JudgeAnalysis(
            decision=JudgeDecision.LABELED,
            labels=["technology"],
            confidence=0.99,
            reason="consensus",
            evidence=["AI"],
        )


def ensemble(labelers: list[StaticLabeler], judge: StaticJudge) -> ProviderEnsemble:
    return ProviderEnsemble(
        labelers=tuple(
            NamedLabeler(agent_id=f"labeler-{index}", provider=provider)
            for index, provider in enumerate(labelers, start=1)
        ),
        judge_agent_id="judge",
        judge=judge,
    )


def settings(tmp_path: Path, **updates: object) -> Settings:
    values: dict[str, object] = {
        "provider": "mock",
        "database_url": f"sqlite:///{tmp_path / 'retry.sqlite'}",
        "retry_initial_interval_seconds": 0,
        "model_max_attempts": 3,
        "node_timeout_seconds": 5,
    }
    values.update(updates)
    return Settings(**values)


@pytest.mark.asyncio
async def test_transient_labeler_failure_uses_langgraph_retry(
    tmp_path: Path, policy: LabelingPolicy
) -> None:
    flaky = FlakyLabeler(1)
    labelers = [flaky, StaticLabeler(2), StaticLabeler(3), StaticLabeler(4)]
    service = HarnessService(
        settings=settings(tmp_path),
        ensemble=ensemble(labelers, StaticJudge()),
        policy=policy,
    )
    outcome = await service.start(
        BatchRequest(items=[DataItem(id="a", text="AI platform")]),
        run_id="labeler-retry-run",
    )
    assert outcome.state is RunState.COMPLETED
    assert flaky.calls == 3
    assert outcome.output["loop_summary"]["total_labeler_calls"] == 4


@pytest.mark.asyncio
async def test_judge_node_timeout_is_retried(tmp_path: Path, policy: LabelingPolicy) -> None:
    judge = StaticJudge(timeout_once=True)
    labelers = [StaticLabeler(index) for index in range(1, 5)]
    service = HarnessService(
        settings=settings(tmp_path, model_max_attempts=2, node_timeout_seconds=0.05),
        ensemble=ensemble(labelers, judge),
        policy=policy,
    )
    outcome = await service.start(
        BatchRequest(items=[DataItem(id="a", text="AI platform")]),
        run_id="judge-timeout-run",
    )
    assert outcome.state is RunState.COMPLETED
    assert judge.calls == 2
    assert all(labeler.calls == 1 for labeler in labelers)
