"""LangGraph workflow for four independent labelers and one ensemble judge."""

from __future__ import annotations

import hmac
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any

from langgraph.errors import NodeTimeoutError
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import RetryPolicy, Send, interrupt
from typing_extensions import TypedDict

from harness_demo.config import Settings
from harness_demo.errors import InputValidationError, TransientModelError
from harness_demo.integrity import ensemble_config_digest, validate_checkpoint_provenance
from harness_demo.loop import build_revision, evaluate_judgment
from harness_demo.models import (
    SCHEMA_VERSION,
    DataItem,
    EnsembleSnapshot,
    HarnessGraphOutput,
    HumanReviewResponse,
    ItemLoopTrace,
    JudgeAnalysis,
    JudgeIterationRecord,
    JudgeRevision,
    LabelerRecord,
    LabelingPolicy,
    LoopAction,
    LoopConfig,
    RevisionCode,
    TaggingResult,
)
from harness_demo.policy import assess_judgment
from harness_demo.providers.base import ProviderEnsemble


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def merge_dicts(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    return {**left, **right}


class HarnessInput(TypedDict):
    schema_version: str
    harness_version: str
    run_id: str
    input_digest: str
    policy: dict[str, Any]
    policy_digest: str
    ensemble_config: dict[str, Any]
    ensemble_config_digest: str
    loop_config: dict[str, Any]
    loop_config_digest: str
    started_at: str
    items: list[dict[str, Any]]
    labeler_records_by_key: dict[str, dict[str, Any]]
    judge_analyses_by_id: dict[str, dict[str, Any]]
    judge_history_by_id: dict[str, list[dict[str, Any]]]
    revision_directives_by_id: dict[str, dict[str, Any]]
    audit_events: dict[str, dict[str, Any]]


class HarnessState(TypedDict, total=False):
    schema_version: str
    harness_version: str
    run_id: str
    input_digest: str
    policy: dict[str, Any]
    policy_digest: str
    ensemble_config: dict[str, Any]
    ensemble_config_digest: str
    loop_config: dict[str, Any]
    loop_config_digest: str
    started_at: str
    completed_at: str
    status: str
    items: list[dict[str, Any]]
    labeler_records_by_key: Annotated[dict[str, dict[str, Any]], merge_dicts]
    judge_analyses_by_id: Annotated[dict[str, dict[str, Any]], merge_dicts]
    judge_history_by_id: Annotated[dict[str, list[dict[str, Any]]], merge_dicts]
    revision_directives_by_id: dict[str, dict[str, Any]]
    preliminary_results: list[dict[str, Any]]
    review_item_ids: list[str]
    final_results: list[dict[str, Any]]
    summary: dict[str, int]
    loop_summary: dict[str, int]
    labeler_records: list[dict[str, Any]]
    loop_trace: list[dict[str, Any]]
    results: list[dict[str, Any]]
    audit_events: Annotated[dict[str, dict[str, Any]], merge_dicts]
    audit_trail: list[dict[str, Any]]


class LabelerTask(TypedDict):
    item: dict[str, Any]
    policy: dict[str, Any]
    agent_id: str
    ensemble_config: dict[str, Any]
    ensemble_config_digest: str


class JudgeTask(TypedDict):
    item: dict[str, Any]
    policy: dict[str, Any]
    candidates: list[dict[str, Any]]
    iteration: int
    revision: dict[str, Any] | None
    history: list[dict[str, Any]]
    ensemble_config: dict[str, Any]
    ensemble_config_digest: str


@dataclass(frozen=True, slots=True)
class HarnessContext:
    ensemble: ProviderEnsemble


def _validate_runtime_ensemble(
    *, config: dict[str, Any], digest: str, runtime: Runtime[HarnessContext]
) -> EnsembleSnapshot:
    frozen = EnsembleSnapshot.model_validate(config)
    current = runtime.context.ensemble.snapshot()
    if not hmac.compare_digest(ensemble_config_digest(frozen), digest) or current != frozen:
        raise InputValidationError("runtime ensemble does not match frozen five-model ensemble")
    return frozen


def _validate_input(state: HarnessState) -> dict[str, Any]:
    request, _, _, _ = validate_checkpoint_provenance(state)
    return {
        "status": "RUNNING",
        "audit_events": {
            "batch:validated": {
                "event": "batch_validated",
                "at": utc_now(),
                "item_count": len(request.items),
                "input_digest": state["input_digest"],
                "policy_digest": state["policy_digest"],
                "ensemble_config_digest": state["ensemble_config_digest"],
                "loop_config_digest": state["loop_config_digest"],
            }
        },
    }


def _fan_out_labelers(state: HarnessState) -> list[Send]:
    agent_ids = [entry["agent_id"] for entry in state["ensemble_config"]["labelers"]]
    return [
        Send(
            "label_item",
            {
                "item": item,
                "policy": state["policy"],
                "agent_id": agent_id,
                "ensemble_config": state["ensemble_config"],
                "ensemble_config_digest": state["ensemble_config_digest"],
            },
        )
        for item in state["items"]
        for agent_id in agent_ids
    ]


async def _label_item(task: LabelerTask, runtime: Runtime[HarnessContext]) -> dict[str, Any]:
    _validate_runtime_ensemble(
        config=task["ensemble_config"],
        digest=task["ensemble_config_digest"],
        runtime=runtime,
    )
    item = DataItem.model_validate(task["item"])
    policy = LabelingPolicy.model_validate(task["policy"])
    agent_id = task["agent_id"]
    provider = runtime.context.ensemble.labeler(agent_id)
    analysis = await provider.label(item, policy, agent_id=agent_id)
    analyzed_at = utc_now()
    record = LabelerRecord(
        item_id=item.id,
        agent_id=agent_id,
        provider=provider.name,
        analyzed_at=analyzed_at,
        analysis=analysis,
    )
    key = f"{item.id}:{agent_id}"
    return {
        "labeler_records_by_key": {key: record.model_dump(mode="json")},
        "audit_events": {
            f"labeler:{key}": {
                "event": "labeler_analysis_completed",
                "at": analyzed_at,
                "item_id": item.id,
                "agent_id": agent_id,
                "provider": provider.name,
            }
        },
    }


def _validate_labeler_batch(state: HarnessState) -> dict[str, Any]:
    records = state.get("labeler_records_by_key", {})
    agent_ids = [entry["agent_id"] for entry in state["ensemble_config"]["labelers"]]
    expected = {f"{item['id']}:{agent_id}" for item in state["items"] for agent_id in agent_ids}
    if set(records) != expected:
        missing = sorted(expected.difference(records))
        extra = sorted(set(records).difference(expected))
        raise RuntimeError(f"labeler fan-out mismatch; missing={missing}, extra={extra}")
    return {}


def _candidates_for_item(state: HarnessState, item_id: str) -> list[dict[str, Any]]:
    return [
        state["labeler_records_by_key"][f"{item_id}:{entry['agent_id']}"]
        for entry in state["ensemble_config"]["labelers"]
    ]


def _fan_out_judges(state: HarnessState) -> list[Send]:
    return [
        Send(
            "judge_item",
            {
                "item": item,
                "policy": state["policy"],
                "candidates": _candidates_for_item(state, item["id"]),
                "iteration": 0,
                "revision": None,
                "history": [],
                "ensemble_config": state["ensemble_config"],
                "ensemble_config_digest": state["ensemble_config_digest"],
            },
        )
        for item in state["items"]
    ]


async def _judge_item(task: JudgeTask, runtime: Runtime[HarnessContext]) -> dict[str, Any]:
    ensemble = _validate_runtime_ensemble(
        config=task["ensemble_config"],
        digest=task["ensemble_config_digest"],
        runtime=runtime,
    )
    item = DataItem.model_validate(task["item"])
    policy = LabelingPolicy.model_validate(task["policy"])
    candidates = [LabelerRecord.model_validate(record) for record in task["candidates"]]
    history = [JudgeIterationRecord.model_validate(record) for record in task["history"]]
    iteration = task["iteration"]
    revision = (
        JudgeRevision.model_validate(task["revision"]) if task.get("revision") is not None else None
    )
    if iteration != len(history):
        raise InputValidationError("judge iteration does not match persisted history")
    if iteration == 0 and revision is not None:
        raise InputValidationError("initial judge call cannot contain revision")
    if iteration > 0:
        if revision is None or revision.next_iteration != iteration:
            raise InputValidationError("judge revision does not match iteration")
        if not history or history[-1].analysis != revision.prior_analysis:
            raise InputValidationError("judge revision does not match prior persisted analysis")

    analysis = await runtime.context.ensemble.judge.judge(
        item,
        policy,
        candidates,
        revision=revision,
    )
    analyzed_at = utc_now()
    record = JudgeIterationRecord(
        iteration=iteration,
        provider=runtime.context.ensemble.judge.name,
        analyzed_at=analyzed_at,
        analysis=analysis,
    )
    return {
        "judge_analyses_by_id": {
            item.id: {
                **analysis.model_dump(mode="json"),
                "provider": runtime.context.ensemble.judge.name,
                "iteration": iteration,
                "analyzed_at": analyzed_at,
            }
        },
        "judge_history_by_id": {
            item.id: [
                *[entry.model_dump(mode="json") for entry in history],
                record.model_dump(mode="json"),
            ]
        },
        "audit_events": {
            f"judge:{item.id}:{iteration}": {
                "event": "judge_analysis_completed",
                "at": analyzed_at,
                "item_id": item.id,
                "agent_id": ensemble.judge.agent_id,
                "iteration": iteration,
                "provider": runtime.context.ensemble.judge.name,
            }
        },
    }


def _evaluate_batch(state: HarnessState) -> dict[str, Any]:
    policy = LabelingPolicy.model_validate(state["policy"])
    loop_config = LoopConfig.model_validate(state["loop_config"])
    judge_agent_id = state["ensemble_config"]["judge"]["agent_id"]
    judge_analyses = state.get("judge_analyses_by_id", {})
    histories = state.get("judge_history_by_id", {})
    item_ids = [item["id"] for item in state["items"]]
    if set(judge_analyses) != set(item_ids) or set(histories) != set(item_ids):
        raise RuntimeError("judge fan-out did not produce exactly one current analysis per item")

    preliminaries: list[dict[str, Any]] = []
    review_ids: list[str] = []
    directives: dict[str, dict[str, Any]] = {}
    updated_histories: dict[str, list[dict[str, Any]]] = {}
    events: dict[str, dict[str, Any]] = {}
    items_by_id = {item["id"]: item for item in state["items"]}
    evaluated_at = utc_now()
    for item_id in item_ids:
        analysis = JudgeAnalysis.model_validate(
            {field: judge_analyses[item_id][field] for field in JudgeAnalysis.model_fields}
        )
        candidates = [
            LabelerRecord.model_validate(record) for record in _candidates_for_item(state, item_id)
        ]
        history = [JudgeIterationRecord.model_validate(record) for record in histories[item_id]]
        if not history or history[-1].analysis != analysis:
            raise RuntimeError(f"judge history does not match current analysis for {item_id}")
        current = history[-1]
        if current.evaluation is None:
            assessment = assess_judgment(
                text=items_by_id[item_id]["text"],
                records=candidates,
                analysis=analysis,
                policy=policy,
            )
            evaluation = evaluate_judgment(
                analysis=analysis,
                assessment=assessment,
                loop_config=loop_config,
                iteration=current.iteration,
                prior_analysis=history[-2].analysis if len(history) > 1 else None,
                evaluated_at=evaluated_at,
            )
            current = current.model_copy(
                update={"assessment": assessment, "evaluation": evaluation}
            )
            history[-1] = current
            events[f"evaluation:{item_id}:{current.iteration}"] = {
                "event": "judge_evaluation_completed",
                "at": evaluated_at,
                "item_id": item_id,
                "agent_id": judge_agent_id,
                "iteration": current.iteration,
                "loop_action": evaluation.action.value,
                "revision_codes": [code.value for code in evaluation.codes],
                "budget_exhausted": evaluation.budget_exhausted,
            }
        else:
            assessment = current.assessment
            evaluation = current.evaluation

        if evaluation.action is LoopAction.REVISE:
            directives[item_id] = build_revision(
                evaluation=evaluation,
                analysis=analysis,
                iteration=current.iteration,
            ).model_dump(mode="json")
        elif evaluation.action is LoopAction.HUMAN_REVIEW:
            review_ids.append(item_id)

        preliminaries.append(
            {
                "item_id": item_id,
                "suggested_labels": analysis.labels,
                "judge_decision": analysis.decision.value,
                "confidence": analysis.confidence,
                "reason": analysis.reason,
                "evidence": analysis.evidence,
                "verified_evidence": assessment.verified_evidence,
                "label_support": assessment.label_support,
                "loop_action": evaluation.action.value,
            }
        )
        updated_histories[item_id] = [entry.model_dump(mode="json") for entry in history]

    return {
        "preliminary_results": preliminaries,
        "review_item_ids": review_ids,
        "revision_directives_by_id": directives,
        "judge_history_by_id": updated_histories,
        "audit_events": events,
    }


def _after_evaluation(state: HarnessState) -> str | list[Send]:
    directives = state.get("revision_directives_by_id", {})
    if directives:
        items_by_id = {item["id"]: item for item in state["items"]}
        return [
            Send(
                "judge_item",
                {
                    "item": items_by_id[item_id],
                    "policy": state["policy"],
                    "candidates": _candidates_for_item(state, item_id),
                    "iteration": directive["next_iteration"],
                    "revision": directive,
                    "history": state["judge_history_by_id"][item_id],
                    "ensemble_config": state["ensemble_config"],
                    "ensemble_config_digest": state["ensemble_config_digest"],
                },
            )
            for item_id, directive in sorted(directives.items())
        ]
    return "human_review" if state.get("review_item_ids") else "finalize"


def _build_result(
    *,
    preliminary: dict[str, Any],
    records: list[LabelerRecord],
    policy: LabelingPolicy,
    human: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if human is None:
        if preliminary["loop_action"] != LoopAction.ACCEPT.value:
            raise RuntimeError("non-accepted preliminary result requires human resolution")
        labels = preliminary["suggested_labels"]
        decision_source = "judge"
        human_review = None
    else:
        labels = human["labels"]
        decision_source = "human"
        human_review = {
            "reviewer": human["reviewer"],
            "comment": human["comment"],
            "reviewed_at": human["reviewed_at"],
        }
    return TaggingResult(
        item_id=preliminary["item_id"],
        labels=labels,
        decision_source=decision_source,
        judge_decision=preliminary["judge_decision"],
        confidence=preliminary["confidence"],
        reason=preliminary["reason"],
        evidence=preliminary["evidence"],
        verified_evidence=preliminary["verified_evidence"],
        label_support=preliminary["label_support"],
        labeler_analyses=records,
        policy_version=policy.version,
        human_review=human_review,
    ).model_dump(mode="json")


def _human_review(state: HarnessState) -> dict[str, Any]:
    review_ids = state["review_item_ids"]
    items_by_id = {item["id"]: item for item in state["items"]}
    preliminary_by_id = {result["item_id"]: result for result in state["preliminary_results"]}
    request = {
        "type": "ensemble_data_labeling_review",
        "schema_version": SCHEMA_VERSION,
        "harness_version": state["harness_version"],
        "run_id": state["run_id"],
        "input_digest": state["input_digest"],
        "policy": state["policy"],
        "policy_digest": state["policy_digest"],
        "ensemble_config": state["ensemble_config"],
        "ensemble_config_digest": state["ensemble_config_digest"],
        "loop_config": state["loop_config"],
        "loop_config_digest": state["loop_config_digest"],
        "instructions": "为每个待复核 item 提供且仅提供一个 labels resolution。",
        "items": [
            {
                "item_id": item_id,
                "text": items_by_id[item_id]["text"],
                "judge_result": preliminary_by_id[item_id],
                "labeler_analyses": _candidates_for_item(state, item_id),
                "judge_iterations": state["judge_history_by_id"][item_id],
            }
            for item_id in review_ids
        ],
    }
    response = HumanReviewResponse.model_validate(interrupt(request))
    resolutions = {resolution.item_id: resolution for resolution in response.resolutions}
    if set(resolutions) != set(review_ids):
        raise InputValidationError(
            f"review item ids must exactly match pending ids: {sorted(review_ids)}"
        )
    policy = LabelingPolicy.model_validate(state["policy"])
    reviewed_at = utc_now()
    final_results: list[dict[str, Any]] = []
    events: dict[str, dict[str, Any]] = {}
    for preliminary in state["preliminary_results"]:
        item_id = preliminary["item_id"]
        records = [
            LabelerRecord.model_validate(record) for record in _candidates_for_item(state, item_id)
        ]
        if item_id not in resolutions:
            final_results.append(
                _build_result(
                    preliminary=preliminary,
                    records=records,
                    policy=policy,
                )
            )
            continue
        resolution = resolutions[item_id]
        if not set(resolution.labels).issubset(policy.label_names):
            raise InputValidationError("human resolution contains label outside frozen taxonomy")
        if len(resolution.labels) > policy.max_labels_per_item:
            raise InputValidationError("human resolution exceeds maximum labels per item")
        final_results.append(
            _build_result(
                preliminary=preliminary,
                records=records,
                policy=policy,
                human={
                    **resolution.model_dump(mode="json"),
                    "reviewed_at": reviewed_at,
                },
            )
        )
        events[f"human:{item_id}"] = {
            "event": "human_review_completed",
            "at": reviewed_at,
            "item_id": item_id,
            "iteration": len(state["judge_history_by_id"][item_id]) - 1,
            "labels": resolution.labels,
            "reviewer": resolution.reviewer,
        }
    return {"final_results": final_results, "audit_events": events}


def _finalize(state: HarnessState) -> dict[str, Any]:
    policy = LabelingPolicy.model_validate(state["policy"])
    if state.get("final_results"):
        results = state["final_results"]
    else:
        results = [
            _build_result(
                preliminary=preliminary,
                records=[
                    LabelerRecord.model_validate(record)
                    for record in _candidates_for_item(state, preliminary["item_id"])
                ],
                policy=policy,
            )
            for preliminary in state["preliminary_results"]
        ]
    labeler_records = [
        record for item in state["items"] for record in _candidates_for_item(state, item["id"])
    ]
    loop_trace = [
        ItemLoopTrace(
            item_id=item["id"],
            iterations=[
                JudgeIterationRecord.model_validate(record)
                for record in state["judge_history_by_id"][item["id"]]
            ],
        ).model_dump(mode="json")
        for item in state["items"]
    ]
    summary = {
        "total": len(results),
        "auto_labeled": sum(result["decision_source"] == "judge" for result in results),
        "human_labeled": sum(result["decision_source"] == "human" for result in results),
        "disagreement_items": sum(
            len(
                {
                    tuple(sorted(record["analysis"]["labels"]))
                    for record in result["labeler_analyses"]
                }
            )
            > 1
            for result in results
        ),
    }
    loop_summary = {
        "total_labeler_calls": len(labeler_records),
        "total_judge_calls": sum(len(trace["iterations"]) for trace in loop_trace),
        "revised_items": sum(len(trace["iterations"]) > 1 for trace in loop_trace),
        "max_iteration": max(trace["iterations"][-1]["iteration"] for trace in loop_trace),
        "budget_exhausted_items": sum(
            trace["iterations"][-1]["evaluation"]["budget_exhausted"] for trace in loop_trace
        ),
        "no_progress_items": sum(
            RevisionCode.NO_PROGRESS.value in trace["iterations"][-1]["evaluation"]["codes"]
            for trace in loop_trace
        ),
    }
    completed_at = utc_now()
    audit_events = {
        **state.get("audit_events", {}),
        "batch:completed": {
            "event": "batch_completed",
            "at": completed_at,
            "summary": summary,
            "loop_summary": loop_summary,
        },
    }
    return {
        "status": "COMPLETED",
        "completed_at": completed_at,
        "summary": summary,
        "loop_summary": loop_summary,
        "labeler_records": labeler_records,
        "loop_trace": loop_trace,
        "results": results,
        "audit_events": {"batch:completed": audit_events["batch:completed"]},
        "audit_trail": [audit_events[key] for key in sorted(audit_events)],
    }


def build_graph(*, checkpointer: Any, settings: Settings) -> Any:
    builder = StateGraph(
        HarnessState,
        context_schema=HarnessContext,
        input_schema=HarnessInput,
        output_schema=HarnessGraphOutput,
    )
    retry_policy = RetryPolicy(
        initial_interval=settings.retry_initial_interval_seconds,
        backoff_factor=2.0,
        max_interval=10.0,
        max_attempts=settings.model_max_attempts,
        jitter=True,
        retry_on=(TransientModelError, NodeTimeoutError),
    )
    builder.add_node("validate_input", _validate_input)
    builder.add_node(
        "label_item",
        _label_item,
        input_schema=LabelerTask,
        retry_policy=retry_policy,
        timeout=settings.node_timeout_seconds,
    )
    builder.add_node("validate_labeler_batch", _validate_labeler_batch)
    builder.add_node(
        "judge_item",
        _judge_item,
        input_schema=JudgeTask,
        retry_policy=retry_policy,
        timeout=settings.node_timeout_seconds,
    )
    builder.add_node("evaluate_batch", _evaluate_batch)
    builder.add_node("human_review", _human_review)
    builder.add_node("finalize", _finalize)

    builder.add_edge(START, "validate_input")
    builder.add_conditional_edges("validate_input", _fan_out_labelers, ["label_item"])
    builder.add_edge("label_item", "validate_labeler_batch")
    builder.add_conditional_edges(
        "validate_labeler_batch",
        _fan_out_judges,
        ["judge_item"],
    )
    builder.add_edge("judge_item", "evaluate_batch")
    builder.add_conditional_edges(
        "evaluate_batch",
        _after_evaluation,
        ["judge_item", "human_review", "finalize"],
    )
    builder.add_edge("human_review", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=checkpointer, name="ensemble_data_labeling_harness")
