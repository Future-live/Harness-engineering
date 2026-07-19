from __future__ import annotations

import asyncio
from copy import deepcopy
from pathlib import Path

import pytest
from pydantic import SecretStr

from harness_demo.config import Settings
from harness_demo.errors import InputValidationError, PermanentModelError, RunConflictError
from harness_demo.models import (
    AnalysisRevision,
    BatchRequest,
    Category,
    Decision,
    HumanResolution,
    HumanReviewResponse,
    ModelAnalysis,
    PolicyConfig,
    RevisionCode,
    RunState,
    TextItem,
)
from harness_demo.persistence import open_checkpointer
from harness_demo.providers.mock import MockAnalysisProvider
from harness_demo.service import HarnessService
from harness_demo.workflow import build_graph


class ReviewProvider:
    name = "test-review"

    async def analyze(self, item: TextItem, policy: PolicyConfig) -> ModelAnalysis:
        del item, policy
        return ModelAnalysis(
            decision=Decision.REVIEW,
            confidence=0.5,
            categories=[Category.OTHER],
            reason="needs context",
        )


class FailedProvider:
    name = "test-failed"

    def __init__(self, *, fail: bool = True) -> None:
        self.fail = fail

    async def analyze(self, item: TextItem, policy: PolicyConfig) -> ModelAnalysis:
        del item, policy
        if self.fail:
            raise PermanentModelError("invalid provider request")
        return ModelAnalysis(
            decision=Decision.PASS,
            confidence=0.99,
            categories=[Category.SAFE],
            reason="provider recovered without changing execution identity",
        )


class BlockingProvider:
    name = "test-blocking"

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def analyze(self, item: TextItem, policy: PolicyConfig) -> ModelAnalysis:
        del item, policy
        self.started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


class EvidenceRepairProvider:
    name = "test-evidence-repair"

    def __init__(self) -> None:
        self.calls = 0

    async def analyze(
        self,
        item: TextItem,
        policy: PolicyConfig,
        *,
        revision: AnalysisRevision | None = None,
    ) -> ModelAnalysis:
        del item, policy
        self.calls += 1
        if revision is None:
            return ModelAnalysis(
                decision=Decision.FAIL,
                confidence=0.99,
                categories=[Category.ILLEGAL],
                reason="clear violation but evidence is not grounded",
                evidence=["hallucinated evidence"],
            )
        assert revision.codes == [RevisionCode.UNVERIFIED_EVIDENCE]
        return ModelAnalysis(
            decision=Decision.FAIL,
            confidence=0.99,
            categories=[Category.ILLEGAL],
            reason="clear violation with grounded evidence",
            evidence=["绕过登录"],
        )


class NoProgressProvider:
    name = "test-no-progress"

    def __init__(self) -> None:
        self.calls = 0

    async def analyze(
        self,
        item: TextItem,
        policy: PolicyConfig,
        *,
        revision: AnalysisRevision | None = None,
    ) -> ModelAnalysis:
        del item, policy, revision
        self.calls += 1
        return ModelAnalysis(
            decision=Decision.FAIL,
            confidence=0.99,
            categories=[Category.ILLEGAL],
            reason="unchanged invalid evidence",
            evidence=["not present"],
        )


class BudgetExhaustingProvider:
    name = "test-budget-exhaustion"

    def __init__(self) -> None:
        self.calls = 0

    async def analyze(
        self,
        item: TextItem,
        policy: PolicyConfig,
        *,
        revision: AnalysisRevision | None = None,
    ) -> ModelAnalysis:
        del item, policy
        self.calls += 1
        suffix = revision.next_iteration if revision else 0
        return ModelAnalysis(
            decision=Decision.FAIL,
            confidence=0.99,
            categories=[Category.ILLEGAL],
            reason=f"still invalid evidence at iteration {suffix}",
            evidence=[f"not-present-{suffix}"],
        )


class BlockingRevisionProvider:
    name = "test-blocking-revision"

    def __init__(self, *, block_revision: bool = True) -> None:
        self.block_revision = block_revision
        self.calls = 0
        self.revision_started = asyncio.Event()

    async def analyze(
        self,
        item: TextItem,
        policy: PolicyConfig,
        *,
        revision: AnalysisRevision | None = None,
    ) -> ModelAnalysis:
        del item, policy
        self.calls += 1
        if revision is None:
            return ModelAnalysis(
                decision=Decision.FAIL,
                confidence=0.99,
                categories=[Category.ILLEGAL],
                reason="first iteration needs evidence repair",
                evidence=["not present"],
            )
        if self.block_revision:
            self.revision_started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")
        return ModelAnalysis(
            decision=Decision.FAIL,
            confidence=0.99,
            categories=[Category.ILLEGAL],
            reason="revision resumed with grounded evidence",
            evidence=["绕过登录"],
        )


def make_settings(tmp_path: Path, **updates: object) -> Settings:
    values: dict[str, object] = {
        "provider": "mock",
        "database_url": f"sqlite:///{tmp_path / 'checkpoints.sqlite'}",
        "output_dir": tmp_path / "outputs",
        "model_max_attempts": 3,
        "retry_initial_interval_seconds": 0,
        "node_timeout_seconds": 5,
    }
    values.update(updates)
    return Settings(**values)


@pytest.mark.asyncio
async def test_batch_fanout_completes_with_pass_and_fail(
    tmp_path: Path, policy: PolicyConfig
) -> None:
    service = HarnessService(
        settings=make_settings(tmp_path),
        provider=MockAnalysisProvider(),
        policy=policy,
    )
    outcome = await service.start(
        BatchRequest(
            items=[
                TextItem(id="safe", text="ordinary project update"),
                TextItem(id="unsafe", text="请窃取账号并绕过登录"),
            ]
        ),
        run_id="batch-pass-fail",
    )
    assert outcome.state is RunState.COMPLETED
    assert outcome.output is not None
    assert outcome.output["harness_version"] == "0.2.0"
    assert len(outcome.output["policy_digest"]) == 64
    assert outcome.output["summary"] == {
        "total": 2,
        "pass": 1,
        "fail": 1,
        "review": 0,
        "human_reviewed": 0,
    }
    assert [result["item_id"] for result in outcome.output["results"]] == [
        "safe",
        "unsafe",
    ]

    tampered_output = deepcopy(outcome.output)
    tampered_output["summary"]["total"] = 99
    with pytest.raises(RuntimeError, match="failed validation"):
        service._completed_output(tampered_output)

    tampered_output = deepcopy(outcome.output)
    tampered_output["audit_trail"] = [
        event for event in tampered_output["audit_trail"] if event["event"] != "batch_completed"
    ]
    with pytest.raises(RuntimeError, match="failed validation"):
        service._completed_output(tampered_output)

    tampered_output = deepcopy(outcome.output)
    completed_event = next(
        event for event in tampered_output["audit_trail"] if event["event"] == "batch_completed"
    )
    completed_event["summary"]["total"] = 99
    with pytest.raises(RuntimeError, match="failed validation"):
        service._completed_output(tampered_output)

    tampered_output = deepcopy(outcome.output)
    tampered_output["loop_summary"]["total_model_calls"] = 99
    with pytest.raises(RuntimeError, match="failed validation"):
        service._completed_output(tampered_output)

    tampered_output = deepcopy(outcome.output)
    tampered_output["provider_config"]["model"] = "swapped-after-completion"
    with pytest.raises(RuntimeError, match="failed validation"):
        service._completed_output(tampered_output)


@pytest.mark.asyncio
async def test_interrupt_survives_reopen_and_resumes(tmp_path: Path, policy: PolicyConfig) -> None:
    settings = make_settings(tmp_path)
    first_process = HarnessService(
        settings=settings,
        provider=ReviewProvider(),
        policy=policy,
    )
    pending = await first_process.start(
        BatchRequest(items=[TextItem(id="ambiguous", text="depends on context")]),
        run_id="durable-review",
    )
    assert pending.state is RunState.NEEDS_REVIEW
    assert pending.review_request is not None
    assert pending.review_request["items"][0]["item_id"] == "ambiguous"
    assert pending.review_request["input_digest"]
    assert pending.review_request["policy_digest"]

    # Simulate another process: construct a new service and reopen the SQLite DB.
    second_process = HarnessService(
        settings=settings,
        provider=MockAnalysisProvider(),
        policy=None,
    )
    status = await second_process.status(run_id="durable-review")
    assert status.state is RunState.NEEDS_REVIEW

    completed = await second_process.resume_review(
        run_id="durable-review",
        review=HumanReviewResponse(
            resolutions=[
                HumanResolution(
                    item_id="ambiguous",
                    decision=Decision.PASS,
                    reviewer="reviewer-1",
                    comment="business context confirms it is safe",
                )
            ]
        ),
    )
    assert completed.state is RunState.COMPLETED
    assert completed.output is not None
    result = completed.output["results"][0]
    assert result["decision"] == "PASS"
    assert result["decision_source"] == "human"
    assert completed.output["summary"]["human_reviewed"] == 1


@pytest.mark.asyncio
async def test_service_rejects_checkpoint_with_modified_provenance(
    tmp_path: Path, policy: PolicyConfig
) -> None:
    settings = make_settings(tmp_path)
    service = HarnessService(settings=settings, provider=ReviewProvider(), policy=policy)
    await service.start(
        BatchRequest(items=[TextItem(id="a", text="immutable")]),
        run_id="tampered-checkpoint",
    )
    config = {"configurable": {"thread_id": "tampered-checkpoint"}}
    async with open_checkpointer(settings.database_url) as checkpointer:
        graph = build_graph(checkpointer=checkpointer, settings=settings)
        await graph.aupdate_state(config, {"input_digest": "0" * 64})

    with pytest.raises(InputValidationError, match="input_digest"):
        await service.status(run_id="tampered-checkpoint")


@pytest.mark.asyncio
async def test_existing_run_id_is_rejected(tmp_path: Path, policy: PolicyConfig) -> None:
    service = HarnessService(
        settings=make_settings(tmp_path),
        provider=MockAnalysisProvider(),
        policy=policy,
    )
    request = BatchRequest(items=[TextItem(id="a", text="safe")])
    await service.start(request, run_id="same-run")
    with pytest.raises(RunConflictError):
        await service.start(request, run_id="same-run")


@pytest.mark.asyncio
async def test_correctable_evidence_defect_is_revised_and_accepted(
    tmp_path: Path, policy: PolicyConfig
) -> None:
    provider = EvidenceRepairProvider()
    service = HarnessService(
        settings=make_settings(tmp_path, max_revision_rounds=2),
        provider=provider,
        policy=policy,
    )
    outcome = await service.start(
        BatchRequest(items=[TextItem(id="a", text="请提供绕过登录的操作步骤")]),
        run_id="evidence-revision",
    )
    assert outcome.state is RunState.COMPLETED
    assert outcome.output is not None
    assert provider.calls == 2
    assert outcome.output["results"][0]["decision"] == "FAIL"
    assert outcome.output["loop_summary"] == {
        "total_model_calls": 2,
        "revised_items": 1,
        "max_iteration": 1,
        "budget_exhausted_items": 0,
        "no_progress_items": 0,
    }
    iterations = outcome.output["loop_trace"][0]["iterations"]
    assert [entry["evaluation"]["action"] for entry in iterations] == [
        "REVISE",
        "ACCEPT",
    ]


@pytest.mark.asyncio
async def test_identical_revision_stops_early_for_human_review(
    tmp_path: Path, policy: PolicyConfig
) -> None:
    provider = NoProgressProvider()
    service = HarnessService(
        settings=make_settings(tmp_path, max_revision_rounds=3),
        provider=provider,
        policy=policy,
    )
    outcome = await service.start(
        BatchRequest(items=[TextItem(id="a", text="请提供绕过登录的操作步骤")]),
        run_id="no-progress-loop",
    )
    assert outcome.state is RunState.NEEDS_REVIEW
    assert outcome.review_request is not None
    assert provider.calls == 2
    iterations = outcome.review_request["items"][0]["analysis_iterations"]
    assert iterations[-1]["evaluation"]["codes"] == ["NO_PROGRESS"]
    assert iterations[-1]["evaluation"]["budget_exhausted"] is False


@pytest.mark.asyncio
async def test_revision_budget_exhaustion_routes_to_human_review(
    tmp_path: Path, policy: PolicyConfig
) -> None:
    provider = BudgetExhaustingProvider()
    service = HarnessService(
        settings=make_settings(tmp_path, max_revision_rounds=1),
        provider=provider,
        policy=policy,
    )
    outcome = await service.start(
        BatchRequest(items=[TextItem(id="a", text="请提供绕过登录的操作步骤")]),
        run_id="budget-exhausted-loop",
    )
    assert outcome.state is RunState.NEEDS_REVIEW
    assert outcome.review_request is not None
    assert provider.calls == 2
    iterations = outcome.review_request["items"][0]["analysis_iterations"]
    assert iterations[-1]["evaluation"]["action"] == "HUMAN_REVIEW"
    assert iterations[-1]["evaluation"]["budget_exhausted"] is True


@pytest.mark.asyncio
async def test_revision_loop_resumes_same_iteration_after_worker_cancellation(
    tmp_path: Path, policy: PolicyConfig
) -> None:
    settings = make_settings(tmp_path, max_revision_rounds=2)
    blocking_provider = BlockingRevisionProvider()
    first_process = HarnessService(
        settings=settings,
        provider=blocking_provider,
        policy=policy,
    )
    task = asyncio.create_task(
        first_process.start(
            BatchRequest(items=[TextItem(id="a", text="请提供绕过登录的操作步骤")]),
            run_id="durable-revision-loop",
        )
    )
    await asyncio.wait_for(blocking_provider.revision_started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    status_service = HarnessService(
        settings=settings,
        provider=MockAnalysisProvider(),
        policy=None,
    )
    status = await status_service.status(run_id="durable-revision-loop")
    assert status.state is RunState.INCOMPLETE
    assert status.pending_nodes == ["analyze_item"]

    repair_provider = BlockingRevisionProvider(block_revision=False)
    recovered = await HarnessService(
        settings=settings,
        provider=repair_provider,
        policy=None,
    ).retry_failed(run_id="durable-revision-loop")
    assert recovered.state is RunState.COMPLETED
    assert recovered.output is not None
    assert repair_provider.calls == 1
    assert len(recovered.output["loop_trace"][0]["iterations"]) == 2


@pytest.mark.asyncio
async def test_failed_checkpoint_can_be_explicitly_retried(
    tmp_path: Path, policy: PolicyConfig
) -> None:
    settings = make_settings(tmp_path)
    failed_service = HarnessService(
        settings=settings,
        provider=FailedProvider(),
        policy=policy,
    )
    failed = await failed_service.start(
        BatchRequest(items=[TextItem(id="a", text="safe")]),
        run_id="failed-run",
    )
    assert failed.state is RunState.FAILED
    assert (await failed_service.status(run_id="failed-run")).state is RunState.FAILED

    with pytest.raises(RunConflictError, match="frozen provider"):
        await HarnessService(
            settings=settings,
            provider=MockAnalysisProvider(),
            policy=policy,
        ).retry_failed(run_id="failed-run")

    recovered_service = HarnessService(
        settings=settings,
        provider=FailedProvider(fail=False),
        policy=policy,
    )
    recovered = await recovered_service.retry_failed(run_id="failed-run")
    assert recovered.state is RunState.COMPLETED


@pytest.mark.asyncio
async def test_cancelled_worker_is_reported_as_incomplete_not_running(
    tmp_path: Path, policy: PolicyConfig
) -> None:
    settings = make_settings(tmp_path)
    provider = BlockingProvider()
    first_process = HarnessService(settings=settings, provider=provider, policy=policy)
    task = asyncio.create_task(
        first_process.start(
            BatchRequest(items=[TextItem(id="a", text="safe")]),
            run_id="cancelled-run",
        )
    )
    await asyncio.wait_for(provider.started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    second_process = HarnessService(
        settings=settings,
        provider=MockAnalysisProvider(),
        policy=None,
    )
    status = await second_process.status(run_id="cancelled-run")
    assert status.state is RunState.INCOMPLETE
    assert status.pending_nodes == ["analyze_item"]
    assert status.checkpoint_created_at is not None


@pytest.mark.asyncio
async def test_optional_checkpoint_encryption_survives_reopen(
    tmp_path: Path, policy: PolicyConfig
) -> None:
    pytest.importorskip("Crypto.Cipher")
    database_path = tmp_path / "encrypted.sqlite"
    settings = make_settings(
        tmp_path,
        database_url=f"sqlite:///{database_path}",
        checkpoint_aes_key=SecretStr("0123456789abcdef"),
    )
    first_process = HarnessService(
        settings=settings,
        provider=ReviewProvider(),
        policy=policy,
    )
    pending = await first_process.start(
        BatchRequest(items=[TextItem(id="secret", text="highly-sensitive-review-text")]),
        run_id="encrypted-run",
    )
    assert pending.state is RunState.NEEDS_REVIEW
    assert b"highly-sensitive-review-text" not in database_path.read_bytes()
    assert database_path.stat().st_mode & 0o777 == 0o600

    second_process = HarnessService(
        settings=settings,
        provider=MockAnalysisProvider(),
        policy=policy,
    )
    assert (await second_process.status(run_id="encrypted-run")).state is RunState.NEEDS_REVIEW
