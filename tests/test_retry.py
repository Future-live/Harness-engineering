from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from harness_demo.config import Settings
from harness_demo.errors import TransientModelError
from harness_demo.models import (
    BatchRequest,
    Category,
    Decision,
    ModelAnalysis,
    PolicyConfig,
    RunState,
    TextItem,
)
from harness_demo.service import HarnessService


class FlakyProvider:
    name = "test-flaky"

    def __init__(self) -> None:
        self.calls = 0

    async def analyze(self, item: TextItem, policy: PolicyConfig) -> ModelAnalysis:
        del item, policy
        self.calls += 1
        if self.calls < 3:
            raise TransientModelError("temporary upstream outage")
        return ModelAnalysis(
            decision=Decision.PASS,
            confidence=0.99,
            categories=[Category.SAFE],
            reason="safe",
        )


class TimeoutThenSuccessProvider:
    name = "test-timeout"

    def __init__(self) -> None:
        self.calls = 0

    async def analyze(self, item: TextItem, policy: PolicyConfig) -> ModelAnalysis:
        del item, policy
        self.calls += 1
        if self.calls == 1:
            await asyncio.sleep(0.2)
        return ModelAnalysis(
            decision=Decision.PASS,
            confidence=0.99,
            categories=[Category.SAFE],
            reason="safe",
        )


@pytest.mark.asyncio
async def test_transient_model_failure_uses_langgraph_retry(
    tmp_path: Path, policy: PolicyConfig
) -> None:
    provider = FlakyProvider()
    settings = Settings(
        provider="mock",
        database_url=f"sqlite:///{tmp_path / 'retry.sqlite'}",
        retry_initial_interval_seconds=0,
        model_max_attempts=3,
        node_timeout_seconds=5,
    )
    service = HarnessService(settings=settings, provider=provider, policy=policy)
    outcome = await service.start(
        BatchRequest(items=[TextItem(id="a", text="safe")]),
        run_id="retry-run",
    )
    assert outcome.state is RunState.COMPLETED
    assert provider.calls == 3


@pytest.mark.asyncio
async def test_langgraph_node_timeout_is_retried(tmp_path: Path, policy: PolicyConfig) -> None:
    provider = TimeoutThenSuccessProvider()
    settings = Settings(
        provider="mock",
        database_url=f"sqlite:///{tmp_path / 'timeout.sqlite'}",
        retry_initial_interval_seconds=0,
        model_max_attempts=2,
        node_timeout_seconds=0.05,
    )
    service = HarnessService(settings=settings, provider=provider, policy=policy)
    outcome = await service.start(
        BatchRequest(items=[TextItem(id="a", text="safe")]),
        run_id="timeout-retry-run",
    )
    assert outcome.state is RunState.COMPLETED
    assert provider.calls == 2
