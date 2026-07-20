from __future__ import annotations

import asyncio
from copy import deepcopy
from pathlib import Path

import pytest
from pydantic import SecretStr

from harness_demo.config import Settings
from harness_demo.errors import InputValidationError, PermanentModelError, RunConflictError
from harness_demo.models import (
    BatchRequest,
    DataItem,
    HumanResolution,
    HumanReviewResponse,
    JudgeAnalysis,
    JudgeDecision,
    JudgeRevision,
    LabelerAnalysis,
    LabelerRecord,
    LabelingPolicy,
    RevisionCode,
    RunState,
)
from harness_demo.persistence import open_checkpointer
from harness_demo.providers.base import NamedLabeler, ProviderEnsemble
from harness_demo.providers.mock import create_mock_ensemble
from harness_demo.service import HarnessService
from harness_demo.workflow import build_graph


class CountingLabeler:
    def __init__(self, index: int) -> None:
        self.name = f"counting-labeler-{index}"
        self.calls = 0

    async def label(
        self, item: DataItem, policy: LabelingPolicy, *, agent_id: str
    ) -> LabelerAnalysis:
        del item, policy, agent_id
        self.calls += 1
        return LabelerAnalysis(
            labels=["technology"],
            confidence=0.95,
            reason="independent technology label",
            evidence=["AI"],
        )


class ConfigurableJudge:
    name = "configurable-test-judge"

    def __init__(self, mode: str = "valid") -> None:
        self.mode = mode
        self.calls = 0
        self.started = asyncio.Event()

    async def judge(
        self,
        item: DataItem,
        policy: LabelingPolicy,
        candidates: list[LabelerRecord],
        *,
        revision: JudgeRevision | None = None,
    ) -> JudgeAnalysis:
        del item, policy, candidates
        self.calls += 1
        if self.mode == "fail":
            raise PermanentModelError("invalid judge request")
        if self.mode == "block":
            self.started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")
        if self.mode == "review":
            return JudgeAnalysis(
                decision=JudgeDecision.REVIEW,
                confidence=0.4,
                reason="semantic uncertainty",
            )
        if self.mode == "repair" and revision is None:
            return self._invalid("hallucinated evidence")
        if self.mode == "no-progress":
            return self._invalid("unchanged invalid evidence")
        if self.mode == "budget":
            return self._invalid(f"missing-evidence-{self.calls}")
        return JudgeAnalysis(
            decision=JudgeDecision.LABELED,
            labels=["technology"],
            confidence=0.99,
            reason="four-labeler consensus",
            evidence=["AI"],
        )

    @staticmethod
    def _invalid(evidence: str) -> JudgeAnalysis:
        return JudgeAnalysis(
            decision=JudgeDecision.LABELED,
            labels=["technology"],
            confidence=0.99,
            reason="structurally invalid judge output",
            evidence=[evidence],
        )


def make_ensemble(
    judge: ConfigurableJudge,
    labelers: list[CountingLabeler] | None = None,
) -> tuple[ProviderEnsemble, list[CountingLabeler]]:
    labelers = labelers or [CountingLabeler(index) for index in range(1, 5)]
    return (
        ProviderEnsemble(
            labelers=tuple(
                NamedLabeler(agent_id=f"labeler-{index}", provider=provider)
                for index, provider in enumerate(labelers, start=1)
            ),
            judge_agent_id="judge",
            judge=judge,
        ),
        labelers,
    )


def make_settings(tmp_path: Path, **updates: object) -> Settings:
    values: dict[str, object] = {
        "provider": "mock",
        "database_url": f"sqlite:///{tmp_path / 'checkpoints.sqlite'}",
        "output_dir": tmp_path / "outputs",
        "model_max_attempts": 2,
        "retry_initial_interval_seconds": 0,
        "node_timeout_seconds": 5,
    }
    values.update(updates)
    return Settings(**values)


@pytest.mark.asyncio
async def test_four_labelers_then_judge_complete(tmp_path: Path, policy: LabelingPolicy) -> None:
    judge = ConfigurableJudge()
    ensemble, labelers = make_ensemble(judge)
    service = HarnessService(settings=make_settings(tmp_path), ensemble=ensemble, policy=policy)
    outcome = await service.start(
        BatchRequest(items=[DataItem(id="a", text="AI platform")]),
        run_id="five-model-run",
    )
    assert outcome.state is RunState.COMPLETED
    assert outcome.output is not None
    assert outcome.output["schema_version"] == "3.0"
    assert outcome.output["harness_version"] == "0.3.0"
    assert [labeler.calls for labeler in labelers] == [1, 1, 1, 1]
    assert judge.calls == 1
    assert outcome.output["loop_summary"] == {
        "total_labeler_calls": 4,
        "total_judge_calls": 1,
        "revised_items": 0,
        "max_iteration": 0,
        "budget_exhausted_items": 0,
        "no_progress_items": 0,
    }
    result = outcome.output["results"][0]
    assert result["labels"] == ["technology"]
    assert result["label_support"] == {"technology": 4}
    assert len(result["labeler_analyses"]) == 4

    tampered = deepcopy(outcome.output)
    tampered["loop_summary"]["total_labeler_calls"] = 99
    with pytest.raises(RuntimeError, match="failed validation"):
        service._completed_output(tampered)

    tampered = deepcopy(outcome.output)
    tampered["ensemble_config"]["judge"]["provider"]["model"] = "swapped"
    with pytest.raises(RuntimeError, match="failed validation"):
        service._completed_output(tampered)


@pytest.mark.asyncio
async def test_human_review_survives_reopen_and_resumes(
    tmp_path: Path, policy: LabelingPolicy
) -> None:
    settings = make_settings(tmp_path)
    pending = await HarnessService(
        settings=settings,
        ensemble=create_mock_ensemble(),
        policy=policy,
    ).start(
        BatchRequest(items=[DataItem(id="ambiguous", text="内容缺少上下文，我不确定")]),
        run_id="durable-label-review",
    )
    assert pending.state is RunState.NEEDS_REVIEW
    assert len(pending.review_request["items"][0]["labeler_analyses"]) == 4

    reopened = HarnessService(
        settings=settings,
        ensemble=create_mock_ensemble(),
        policy=None,
    )
    assert (await reopened.status(run_id="durable-label-review")).state is RunState.NEEDS_REVIEW
    completed = await reopened.resume_review(
        run_id="durable-label-review",
        review=HumanReviewResponse(
            resolutions=[
                HumanResolution(
                    item_id="ambiguous",
                    labels=["other"],
                    reviewer="reviewer-1",
                    comment="manual taxonomy resolution",
                )
            ]
        ),
    )
    assert completed.state is RunState.COMPLETED
    assert completed.output["results"][0]["decision_source"] == "human"
    assert completed.output["results"][0]["labels"] == ["other"]


@pytest.mark.asyncio
async def test_human_review_rejects_unknown_label(tmp_path: Path, policy: LabelingPolicy) -> None:
    settings = make_settings(tmp_path)
    service = HarnessService(
        settings=settings,
        ensemble=create_mock_ensemble(),
        policy=policy,
    )
    await service.start(
        BatchRequest(items=[DataItem(id="a", text="内容不确定")]),
        run_id="invalid-human-label",
    )
    outcome = await service.resume_review(
        run_id="invalid-human-label",
        review=HumanReviewResponse(
            resolutions=[
                HumanResolution(
                    item_id="a",
                    labels=["invented"],
                    reviewer="reviewer",
                    comment="invalid",
                )
            ]
        ),
    )
    assert outcome.state is RunState.FAILED
    assert "InputValidationError" in outcome.error


@pytest.mark.asyncio
async def test_checkpoint_tamper_and_run_id_conflict_are_rejected(
    tmp_path: Path, policy: LabelingPolicy
) -> None:
    settings = make_settings(tmp_path)
    service = HarnessService(
        settings=settings,
        ensemble=create_mock_ensemble(),
        policy=policy,
    )
    request = BatchRequest(items=[DataItem(id="a", text="AI")])
    await service.start(request, run_id="immutable-run")
    with pytest.raises(RunConflictError):
        await service.start(request, run_id="immutable-run")

    config = {"configurable": {"thread_id": "immutable-run"}}
    async with open_checkpointer(settings.database_url) as checkpointer:
        graph = build_graph(checkpointer=checkpointer, settings=settings)
        await graph.aupdate_state(config, {"input_digest": "0" * 64})
    with pytest.raises(InputValidationError, match="input_digest"):
        await service.status(run_id="immutable-run")


@pytest.mark.asyncio
async def test_correctable_judge_defect_is_revised_without_rerunning_labelers(
    tmp_path: Path, policy: LabelingPolicy
) -> None:
    judge = ConfigurableJudge("repair")
    ensemble, labelers = make_ensemble(judge)
    outcome = await HarnessService(
        settings=make_settings(tmp_path, max_revision_rounds=2),
        ensemble=ensemble,
        policy=policy,
    ).start(
        BatchRequest(items=[DataItem(id="a", text="AI platform")]),
        run_id="judge-repair",
    )
    assert outcome.state is RunState.COMPLETED
    assert judge.calls == 2
    assert [labeler.calls for labeler in labelers] == [1, 1, 1, 1]
    assert [
        iteration["evaluation"]["action"]
        for iteration in outcome.output["loop_trace"][0]["iterations"]
    ] == ["REVISE", "ACCEPT"]


@pytest.mark.asyncio
async def test_identical_judge_revision_stops_for_human(
    tmp_path: Path, policy: LabelingPolicy
) -> None:
    judge = ConfigurableJudge("no-progress")
    ensemble, _ = make_ensemble(judge)
    outcome = await HarnessService(
        settings=make_settings(tmp_path, max_revision_rounds=3),
        ensemble=ensemble,
        policy=policy,
    ).start(
        BatchRequest(items=[DataItem(id="a", text="AI platform")]),
        run_id="judge-no-progress",
    )
    assert outcome.state is RunState.NEEDS_REVIEW
    assert judge.calls == 2
    final = outcome.review_request["items"][0]["judge_iterations"][-1]
    assert final["evaluation"]["codes"] == [RevisionCode.NO_PROGRESS.value]


@pytest.mark.asyncio
async def test_judge_revision_budget_exhaustion_routes_to_human(
    tmp_path: Path, policy: LabelingPolicy
) -> None:
    judge = ConfigurableJudge("budget")
    ensemble, _ = make_ensemble(judge)
    outcome = await HarnessService(
        settings=make_settings(tmp_path, max_revision_rounds=1),
        ensemble=ensemble,
        policy=policy,
    ).start(
        BatchRequest(items=[DataItem(id="a", text="AI platform")]),
        run_id="judge-budget",
    )
    assert outcome.state is RunState.NEEDS_REVIEW
    assert judge.calls == 2
    final = outcome.review_request["items"][0]["judge_iterations"][-1]
    assert final["evaluation"]["budget_exhausted"] is True


@pytest.mark.asyncio
async def test_cancelled_judge_resumes_without_rerunning_four_labelers(
    tmp_path: Path, policy: LabelingPolicy
) -> None:
    settings = make_settings(tmp_path)
    blocking_judge = ConfigurableJudge("block")
    first_ensemble, first_labelers = make_ensemble(blocking_judge)
    task = asyncio.create_task(
        HarnessService(
            settings=settings,
            ensemble=first_ensemble,
            policy=policy,
        ).start(
            BatchRequest(items=[DataItem(id="a", text="AI platform")]),
            run_id="durable-judge",
        )
    )
    await asyncio.wait_for(blocking_judge.started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [labeler.calls for labeler in first_labelers] == [1, 1, 1, 1]

    status = await HarnessService(
        settings=settings,
        ensemble=create_mock_ensemble(),
        policy=None,
    ).status(run_id="durable-judge")
    assert status.state is RunState.INCOMPLETE
    assert status.pending_nodes == ["judge_item"]

    recovery_judge = ConfigurableJudge("valid")
    recovery_ensemble, recovery_labelers = make_ensemble(recovery_judge)
    recovered = await HarnessService(
        settings=settings,
        ensemble=recovery_ensemble,
        policy=None,
    ).retry_failed(run_id="durable-judge")
    assert recovered.state is RunState.COMPLETED
    assert recovery_judge.calls == 1
    assert [labeler.calls for labeler in recovery_labelers] == [0, 0, 0, 0]


@pytest.mark.asyncio
async def test_failed_judge_requires_same_frozen_ensemble_for_retry(
    tmp_path: Path, policy: LabelingPolicy
) -> None:
    settings = make_settings(tmp_path)
    failed_ensemble, _ = make_ensemble(ConfigurableJudge("fail"))
    failed = await HarnessService(
        settings=settings,
        ensemble=failed_ensemble,
        policy=policy,
    ).start(
        BatchRequest(items=[DataItem(id="a", text="AI platform")]),
        run_id="failed-judge",
    )
    assert failed.state is RunState.FAILED

    with pytest.raises(RunConflictError, match="frozen five-model ensemble"):
        await HarnessService(
            settings=settings,
            ensemble=create_mock_ensemble(),
            policy=None,
        ).retry_failed(run_id="failed-judge")

    recovery_ensemble, recovery_labelers = make_ensemble(ConfigurableJudge("valid"))
    recovered = await HarnessService(
        settings=settings,
        ensemble=recovery_ensemble,
        policy=None,
    ).retry_failed(run_id="failed-judge")
    assert recovered.state is RunState.COMPLETED
    assert [labeler.calls for labeler in recovery_labelers] == [0, 0, 0, 0]


@pytest.mark.asyncio
async def test_optional_checkpoint_encryption_survives_reopen(
    tmp_path: Path, policy: LabelingPolicy
) -> None:
    pytest.importorskip("Crypto")
    settings = make_settings(
        tmp_path,
        checkpoint_aes_key=SecretStr("0123456789abcdef0123456789abcdef"),
    )
    service = HarnessService(
        settings=settings,
        ensemble=create_mock_ensemble(),
        policy=policy,
    )
    outcome = await service.start(
        BatchRequest(items=[DataItem(id="a", text="AI platform")]),
        run_id="encrypted-labeling",
    )
    assert outcome.state is RunState.COMPLETED
    reopened = HarnessService(
        settings=settings,
        ensemble=create_mock_ensemble(),
        policy=None,
    )
    assert (await reopened.status(run_id="encrypted-labeling")).state is RunState.COMPLETED
