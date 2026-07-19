"""LangGraph workflow: fan-out analysis, policy gate, human review, finalization."""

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
from harness_demo.integrity import provider_config_digest, validate_checkpoint_provenance
from harness_demo.loop import build_revision, evaluate_analysis
from harness_demo.models import (
    SCHEMA_VERSION,
    AnalysisIterationRecord,
    AnalysisRevision,
    Decision,
    HarnessGraphOutput,
    HumanReviewResponse,
    ItemLoopTrace,
    LoopAction,
    LoopConfig,
    ModelAnalysis,
    ModerationResult,
    PolicyConfig,
    ProviderSnapshot,
    TextItem,
)
from harness_demo.policy import adjudicate
from harness_demo.providers.base import AnalysisProvider
from harness_demo.providers.base import provider_snapshot as get_provider_snapshot


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def merge_dicts(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Reducer for concurrent map results; item IDs make writes idempotent."""

    return {**left, **right}


class HarnessInput(TypedDict):
    schema_version: str
    harness_version: str
    run_id: str
    input_digest: str
    policy_version: str
    policy_digest: str
    provider_config: dict[str, Any]
    provider_config_digest: str
    loop_config: dict[str, Any]
    loop_config_digest: str
    started_at: str
    items: list[dict[str, Any]]
    policy: dict[str, Any]
    analyses_by_id: dict[str, dict[str, Any]]
    analysis_history_by_id: dict[str, list[dict[str, Any]]]
    revision_directives_by_id: dict[str, dict[str, Any]]
    audit_events: dict[str, dict[str, Any]]


class HarnessState(TypedDict, total=False):
    schema_version: str
    harness_version: str
    run_id: str
    input_digest: str
    policy_version: str
    policy_digest: str
    provider_config: dict[str, Any]
    provider_config_digest: str
    loop_config: dict[str, Any]
    loop_config_digest: str
    started_at: str
    completed_at: str
    status: str
    items: list[dict[str, Any]]
    policy: dict[str, Any]
    analyses_by_id: Annotated[dict[str, dict[str, Any]], merge_dicts]
    analysis_history_by_id: Annotated[dict[str, list[dict[str, Any]]], merge_dicts]
    revision_directives_by_id: dict[str, dict[str, Any]]
    preliminary_results: list[dict[str, Any]]
    review_item_ids: list[str]
    final_results: list[dict[str, Any]]
    summary: dict[str, int]
    loop_summary: dict[str, int]
    loop_trace: list[dict[str, Any]]
    results: list[dict[str, Any]]
    audit_events: Annotated[dict[str, dict[str, Any]], merge_dicts]
    audit_trail: list[dict[str, Any]]


class AnalysisTask(TypedDict):
    item: dict[str, Any]
    policy: dict[str, Any]
    iteration: int
    revision: dict[str, Any] | None
    history: list[dict[str, Any]]
    provider_config: dict[str, Any]
    provider_config_digest: str


@dataclass(frozen=True, slots=True)
class HarnessContext:
    provider: AnalysisProvider


def _validate_input(state: HarnessState) -> dict[str, Any]:
    request, policy, _, _ = validate_checkpoint_provenance(state)
    return {
        "status": "RUNNING",
        "audit_events": {
            "batch:validated": {
                "event": "batch_validated",
                "at": utc_now(),
                "item_count": len(request.items),
                "input_digest": state["input_digest"],
                "policy_version": policy.version,
                "policy_digest": state["policy_digest"],
                "provider_config_digest": state["provider_config_digest"],
                "loop_config_digest": state["loop_config_digest"],
            }
        },
    }


def _fan_out(state: HarnessState) -> list[Send]:
    return [
        Send(
            "analyze_item",
            {
                "item": item,
                "policy": state["policy"],
                "iteration": 0,
                "revision": None,
                "history": [],
                "provider_config": state["provider_config"],
                "provider_config_digest": state["provider_config_digest"],
            },
        )
        for item in state["items"]
    ]


async def _analyze_item(task: AnalysisTask, runtime: Runtime[HarnessContext]) -> dict[str, Any]:
    item = TextItem.model_validate(task["item"])
    policy = PolicyConfig.model_validate(task["policy"])
    iteration = task["iteration"]
    history = [AnalysisIterationRecord.model_validate(record) for record in task["history"]]
    revision = (
        AnalysisRevision.model_validate(task["revision"])
        if task.get("revision") is not None
        else None
    )
    frozen_provider = ProviderSnapshot.model_validate(task["provider_config"])
    current_provider = get_provider_snapshot(runtime.context.provider)
    if (
        not hmac.compare_digest(
            provider_config_digest(frozen_provider), task["provider_config_digest"]
        )
        or current_provider != frozen_provider
    ):
        raise InputValidationError("runtime provider does not match frozen provider configuration")
    if iteration != len(history):
        raise InputValidationError("analysis iteration does not match persisted history")
    if iteration == 0 and revision is not None:
        raise InputValidationError("initial analysis cannot contain revision feedback")
    if iteration > 0:
        if revision is None or revision.next_iteration != iteration:
            raise InputValidationError("revision metadata does not match analysis iteration")
        if not history or history[-1].analysis != revision.prior_analysis:
            raise InputValidationError("revision prior analysis does not match persisted history")

    if revision is None:
        analysis = await runtime.context.provider.analyze(item, policy)
    else:
        analysis = await runtime.context.provider.analyze(item, policy, revision=revision)
    analyzed_at = utc_now()
    record = analysis.model_dump(mode="json")
    record.update(
        {
            "item_id": item.id,
            "provider": runtime.context.provider.name,
            "analyzed_at": analyzed_at,
            "iteration": iteration,
        }
    )
    history_record = AnalysisIterationRecord(
        iteration=iteration,
        provider=runtime.context.provider.name,
        analyzed_at=analyzed_at,
        analysis=analysis,
    )
    return {
        "analyses_by_id": {item.id: record},
        "analysis_history_by_id": {
            item.id: [
                *[entry.model_dump(mode="json") for entry in history],
                history_record.model_dump(mode="json"),
            ]
        },
        "audit_events": {
            f"analysis:{item.id}:{iteration}": {
                "event": "model_analysis_completed",
                "at": analyzed_at,
                "item_id": item.id,
                "iteration": iteration,
                "provider": runtime.context.provider.name,
            }
        },
    }


def _adjudicate_batch(state: HarnessState) -> dict[str, Any]:
    policy = PolicyConfig.model_validate(state["policy"])
    loop_config = LoopConfig.model_validate(state["loop_config"])
    analyses = state.get("analyses_by_id", {})
    histories = state.get("analysis_history_by_id", {})
    item_ids = [item["id"] for item in state["items"]]
    missing = [item_id for item_id in item_ids if item_id not in analyses]
    if missing:
        raise RuntimeError(f"missing model analyses for item ids: {missing}")
    missing_history = [item_id for item_id in item_ids if item_id not in histories]
    if missing_history:
        raise RuntimeError(f"missing analysis history for item ids: {missing_history}")

    results: list[dict[str, Any]] = []
    events: dict[str, dict[str, Any]] = {}
    review_ids: list[str] = []
    directives: dict[str, dict[str, Any]] = {}
    updated_histories: dict[str, list[dict[str, Any]]] = {}
    items_by_id = {item["id"]: item for item in state["items"]}
    adjudicated_at = utc_now()
    for item_id in item_ids:
        # The checkpoint record also carries Harness provenance fields. Keep the
        # provider's strict public schema separate from that execution metadata.
        analysis = ModelAnalysis.model_validate(
            {field_name: analyses[item_id][field_name] for field_name in ModelAnalysis.model_fields}
        )
        result = ModerationResult.model_validate(
            adjudicate(
                item_id=item_id,
                text=items_by_id[item_id]["text"],
                analysis=analysis,
                policy=policy,
            )
        )
        history = [AnalysisIterationRecord.model_validate(record) for record in histories[item_id]]
        if not history or history[-1].analysis != analysis:
            raise RuntimeError(f"analysis history does not match current analysis for {item_id}")
        current = history[-1]
        if current.evaluation is None:
            evaluation = evaluate_analysis(
                analysis=analysis,
                result=result,
                policy=policy,
                loop_config=loop_config,
                iteration=current.iteration,
                prior_analysis=history[-2].analysis if len(history) > 1 else None,
                evaluated_at=adjudicated_at,
            )
            current = current.model_copy(update={"evaluation": evaluation})
            history[-1] = current
            events[f"adjudication:{item_id}:{current.iteration}"] = {
                "event": "policy_adjudication_completed",
                "at": adjudicated_at,
                "item_id": item_id,
                "iteration": current.iteration,
                "decision": result.decision.value,
                "loop_action": evaluation.action.value,
                "revision_codes": [code.value for code in evaluation.codes],
                "budget_exhausted": evaluation.budget_exhausted,
                "policy_version": policy.version,
            }
        else:
            evaluation = current.evaluation

        if evaluation.action is LoopAction.REVISE:
            directives[item_id] = build_revision(
                evaluation=evaluation,
                analysis=analysis,
                iteration=current.iteration,
            ).model_dump(mode="json")
        elif evaluation.action is LoopAction.HUMAN_REVIEW:
            review_ids.append(item_id)
        results.append(result.model_dump(mode="json"))
        updated_histories[item_id] = [record.model_dump(mode="json") for record in history]

    return {
        "preliminary_results": results,
        "review_item_ids": review_ids,
        "revision_directives_by_id": directives,
        "analysis_history_by_id": updated_histories,
        "audit_events": events,
    }


def _after_adjudication(state: HarnessState) -> str | list[Send]:
    directives = state.get("revision_directives_by_id", {})
    if directives:
        items_by_id = {item["id"]: item for item in state["items"]}
        return [
            Send(
                "analyze_item",
                {
                    "item": items_by_id[item_id],
                    "policy": state["policy"],
                    "iteration": directive["next_iteration"],
                    "revision": directive,
                    "history": state["analysis_history_by_id"][item_id],
                    "provider_config": state["provider_config"],
                    "provider_config_digest": state["provider_config_digest"],
                },
            )
            for item_id, directive in sorted(directives.items())
        ]
    return "human_review" if state.get("review_item_ids") else "finalize"


def _human_review(state: HarnessState) -> dict[str, Any]:
    review_ids = state["review_item_ids"]
    items_by_id = {item["id"]: item for item in state["items"]}
    results_by_id = {result["item_id"]: result for result in state["preliminary_results"]}
    request = {
        "type": "text_moderation_review",
        "schema_version": SCHEMA_VERSION,
        "harness_version": state["harness_version"],
        "run_id": state["run_id"],
        "input_digest": state["input_digest"],
        "policy_version": state["policy_version"],
        "policy_digest": state["policy_digest"],
        "provider_config": state["provider_config"],
        "provider_config_digest": state["provider_config_digest"],
        "loop_config": state["loop_config"],
        "loop_config_digest": state["loop_config_digest"],
        "instructions": "为每个待复核 item 提供且仅提供一个 resolution。",
        "items": [
            {
                "item_id": item_id,
                "text": items_by_id[item_id]["text"],
                "model_result": results_by_id[item_id],
                "analysis_iterations": state["analysis_history_by_id"][item_id],
            }
            for item_id in review_ids
        ],
    }

    # Nothing with side effects may be placed before this call: the node restarts on resume.
    response = HumanReviewResponse.model_validate(interrupt(request))
    resolutions = {resolution.item_id: resolution for resolution in response.resolutions}
    expected = set(review_ids)
    if set(resolutions) != expected:
        raise InputValidationError(
            f"review item ids must exactly match pending ids: {sorted(expected)}"
        )

    reviewed_at = utc_now()
    final_results: list[dict[str, Any]] = []
    events: dict[str, dict[str, Any]] = {}
    for result in state["preliminary_results"]:
        item_id = result["item_id"]
        if item_id not in resolutions:
            final_results.append(result)
            continue
        resolution = resolutions[item_id]
        updated = {
            **result,
            "decision": resolution.decision.value,
            "decision_source": "human",
            "human_review": {
                "reviewer": resolution.reviewer,
                "comment": resolution.comment,
                "reviewed_at": reviewed_at,
            },
        }
        final_results.append(updated)
        events[f"human_review:{item_id}"] = {
            "event": "human_review_completed",
            "at": reviewed_at,
            "item_id": item_id,
            "iteration": len(state["analysis_history_by_id"][item_id]) - 1,
            "decision": resolution.decision.value,
            "reviewer": resolution.reviewer,
        }

    return {"final_results": final_results, "audit_events": events}


def _finalize(state: HarnessState) -> dict[str, Any]:
    results = state.get("final_results") or state["preliminary_results"]
    counts = {decision.value: 0 for decision in Decision}
    for result in results:
        counts[result["decision"]] += 1
    summary = {
        "total": len(results),
        "pass": counts[Decision.PASS.value],
        "fail": counts[Decision.FAIL.value],
        "review": counts[Decision.REVIEW.value],
        "human_reviewed": sum(result["decision_source"] == "human" for result in results),
    }
    loop_trace = [
        ItemLoopTrace(
            item_id=item["id"],
            iterations=[
                AnalysisIterationRecord.model_validate(record)
                for record in state["analysis_history_by_id"][item["id"]]
            ],
        ).model_dump(mode="json")
        for item in state["items"]
    ]
    loop_summary = {
        "total_model_calls": sum(len(trace["iterations"]) for trace in loop_trace),
        "revised_items": sum(len(trace["iterations"]) > 1 for trace in loop_trace),
        "max_iteration": max(trace["iterations"][-1]["iteration"] for trace in loop_trace),
        "budget_exhausted_items": sum(
            trace["iterations"][-1]["evaluation"]["budget_exhausted"] for trace in loop_trace
        ),
        "no_progress_items": sum(
            "NO_PROGRESS" in trace["iterations"][-1]["evaluation"]["codes"] for trace in loop_trace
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
    audit_trail = [audit_events[key] for key in sorted(audit_events)]
    return {
        "status": "COMPLETED",
        "completed_at": completed_at,
        "summary": summary,
        "loop_summary": loop_summary,
        "loop_trace": loop_trace,
        "results": results,
        "audit_events": {"batch:completed": audit_events["batch:completed"]},
        "audit_trail": audit_trail,
    }


def build_graph(*, checkpointer: Any, settings: Settings) -> Any:
    builder = StateGraph(
        HarnessState,
        context_schema=HarnessContext,
        input_schema=HarnessInput,
        output_schema=HarnessGraphOutput,
    )
    builder.add_node("validate_input", _validate_input)
    builder.add_node(
        "analyze_item",
        _analyze_item,
        input_schema=AnalysisTask,
        retry_policy=RetryPolicy(
            initial_interval=settings.retry_initial_interval_seconds,
            backoff_factor=2.0,
            max_interval=10.0,
            max_attempts=settings.model_max_attempts,
            jitter=True,
            retry_on=(TransientModelError, NodeTimeoutError),
        ),
        timeout=settings.node_timeout_seconds,
    )
    builder.add_node("adjudicate_batch", _adjudicate_batch)
    builder.add_node("human_review", _human_review)
    builder.add_node("finalize", _finalize)

    builder.add_edge(START, "validate_input")
    builder.add_conditional_edges("validate_input", _fan_out, ["analyze_item"])
    builder.add_edge("analyze_item", "adjudicate_batch")
    builder.add_conditional_edges(
        "adjudicate_batch",
        _after_adjudication,
        ["analyze_item", "human_review", "finalize"],
    )
    builder.add_edge("human_review", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=checkpointer, name="text_moderation_harness")
