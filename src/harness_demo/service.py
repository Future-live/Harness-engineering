"""Use-case service around the graph and durable run lifecycle."""

from __future__ import annotations

import hmac
import uuid
from typing import Any

from langgraph.types import Command, GraphOutput
from pydantic import ValidationError

from harness_demo import __version__
from harness_demo.config import Settings
from harness_demo.errors import (
    InputValidationError,
    RunConflictError,
    RunNotFoundError,
    redact_secrets,
    validation_error_summary,
)
from harness_demo.integrity import (
    batch_digest,
    loop_config_digest,
    policy_digest,
    provider_config_digest,
    validate_checkpoint_provenance,
)
from harness_demo.models import (
    RUN_ID_PATTERN,
    SCHEMA_VERSION,
    BatchRequest,
    HarnessGraphOutput,
    HumanReviewResponse,
    LoopConfig,
    PolicyConfig,
    RunOutcome,
    RunState,
)
from harness_demo.persistence import open_checkpointer
from harness_demo.providers.base import AnalysisProvider
from harness_demo.providers.base import provider_snapshot as get_provider_snapshot
from harness_demo.workflow import HarnessContext, build_graph, utc_now


def new_run_id() -> str:
    return f"run-{uuid.uuid4().hex}"


def _safe_error(exc: BaseException) -> str:
    if isinstance(exc, ValidationError):
        message = validation_error_summary(exc)
    else:
        message = redact_secrets(str(exc).replace("\n", " ").strip())
    return f"{type(exc).__name__}: {message[:500]}"


class HarnessService:
    def __init__(
        self,
        *,
        settings: Settings,
        provider: AnalysisProvider,
        policy: PolicyConfig | None = None,
    ) -> None:
        self.settings = settings
        self.provider = provider
        self.policy = policy

    def validate_batch(self, request: BatchRequest) -> None:
        if len(request.items) > self.settings.max_batch_size:
            raise InputValidationError(
                f"batch has {len(request.items)} items; limit is {self.settings.max_batch_size}"
            )
        too_long = [
            item.id for item in request.items if len(item.text) > self.settings.max_text_chars
        ]
        if too_long:
            raise InputValidationError(
                f"text exceeds {self.settings.max_text_chars} characters for ids: {too_long}"
            )

    @staticmethod
    def validate_run_id(run_id: str) -> None:
        if not RUN_ID_PATTERN.fullmatch(run_id):
            raise InputValidationError(
                "run_id must be 1-128 characters: letters, digits, dot, underscore, colon, hyphen"
            )

    def _config(self, run_id: str) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": run_id},
            "max_concurrency": self.settings.max_concurrency,
            "recursion_limit": 20,
            "metadata": {"run_id": run_id},
            "tags": ["harness-demo", "text-moderation"],
        }

    async def start(self, request: BatchRequest, *, run_id: str | None = None) -> RunOutcome:
        if self.policy is None:
            raise InputValidationError("a policy is required to start a new run")
        self.validate_batch(request)
        run_id = run_id or new_run_id()
        self.validate_run_id(run_id)
        config = self._config(run_id)

        async with open_checkpointer(
            self.settings.database_url,
            encryption_key=self.settings.checkpoint_aes_key,
        ) as checkpointer:
            graph = build_graph(checkpointer=checkpointer, settings=self.settings)
            existing = await graph.aget_state(config)
            if existing.values:
                raise RunConflictError(f"run_id already exists: {run_id}")

            started_at = utc_now()
            frozen_policy_digest = policy_digest(self.policy)
            frozen_loop_config = LoopConfig(max_revision_rounds=self.settings.max_revision_rounds)
            frozen_provider_config = get_provider_snapshot(self.provider)
            initial = {
                "schema_version": SCHEMA_VERSION,
                "harness_version": __version__,
                "run_id": run_id,
                "input_digest": batch_digest(request),
                "policy_version": self.policy.version,
                "policy_digest": frozen_policy_digest,
                "provider_config": frozen_provider_config.model_dump(mode="json"),
                "provider_config_digest": provider_config_digest(frozen_provider_config),
                "loop_config": frozen_loop_config.model_dump(mode="json"),
                "loop_config_digest": loop_config_digest(frozen_loop_config),
                "started_at": started_at,
                "items": [item.model_dump(mode="json") for item in request.items],
                "policy": self.policy.model_dump(mode="json"),
                "analyses_by_id": {},
                "analysis_history_by_id": {},
                "revision_directives_by_id": {},
                "audit_events": {
                    "batch:started": {
                        "event": "batch_started",
                        "at": started_at,
                        "run_id": run_id,
                    }
                },
            }
            return await self._invoke(graph, initial, config, run_id)

    async def resume_review(self, *, run_id: str, review: HumanReviewResponse) -> RunOutcome:
        self.validate_run_id(run_id)
        config = self._config(run_id)
        async with open_checkpointer(
            self.settings.database_url,
            encryption_key=self.settings.checkpoint_aes_key,
        ) as checkpointer:
            graph = build_graph(checkpointer=checkpointer, settings=self.settings)
            snapshot = await graph.aget_state(config)
            if not snapshot.values:
                raise RunNotFoundError(f"run not found: {run_id}")
            validate_checkpoint_provenance(snapshot.values, expected_run_id=run_id)
            if not snapshot.interrupts:
                raise RunConflictError(f"run is not waiting for review: {run_id}")

            expected = set(snapshot.values.get("review_item_ids", []))
            actual = {resolution.item_id for resolution in review.resolutions}
            if actual != expected:
                raise InputValidationError(
                    f"review item ids must exactly match pending ids: {sorted(expected)}"
                )
            command = Command(resume=review.model_dump(mode="json"))
            return await self._invoke(graph, command, config, run_id)

    async def retry_failed(self, *, run_id: str) -> RunOutcome:
        self.validate_run_id(run_id)
        config = self._config(run_id)
        async with open_checkpointer(
            self.settings.database_url,
            encryption_key=self.settings.checkpoint_aes_key,
        ) as checkpointer:
            graph = build_graph(checkpointer=checkpointer, settings=self.settings)
            snapshot = await graph.aget_state(config)
            if not snapshot.values:
                raise RunNotFoundError(f"run not found: {run_id}")
            _, _, _, frozen_provider_config = validate_checkpoint_provenance(
                snapshot.values, expected_run_id=run_id
            )
            current_provider_config = get_provider_snapshot(self.provider)
            if not hmac.compare_digest(
                provider_config_digest(current_provider_config),
                snapshot.values["provider_config_digest"],
            ):
                raise RunConflictError(
                    "configured provider does not match the frozen provider for this run"
                )
            if current_provider_config != frozen_provider_config:
                raise RunConflictError(
                    "configured provider does not match the frozen provider for this run"
                )
            if snapshot.interrupts:
                raise RunConflictError("run needs human review; use resume instead")
            if snapshot.values.get("status") == RunState.COMPLETED.value:
                raise RunConflictError("completed runs cannot be retried")
            if not snapshot.next and not any(task.error for task in snapshot.tasks):
                raise RunConflictError("run has no failed or incomplete task to retry")
            return await self._invoke(graph, None, config, run_id)

    async def status(self, *, run_id: str) -> RunOutcome:
        self.validate_run_id(run_id)
        config = self._config(run_id)
        async with open_checkpointer(
            self.settings.database_url,
            encryption_key=self.settings.checkpoint_aes_key,
        ) as checkpointer:
            graph = build_graph(checkpointer=checkpointer, settings=self.settings)
            snapshot = await graph.aget_state(config)
            if not snapshot.values:
                return RunOutcome(run_id=run_id, state=RunState.NOT_FOUND)
            validate_checkpoint_provenance(snapshot.values, expected_run_id=run_id)
            if snapshot.interrupts:
                request = dict(snapshot.interrupts[0].value)
                request["interrupt_id"] = snapshot.interrupts[0].id
                return RunOutcome(
                    run_id=run_id,
                    state=RunState.NEEDS_REVIEW,
                    review_request=request,
                )
            if snapshot.values.get("status") == RunState.COMPLETED.value:
                return RunOutcome(
                    run_id=run_id,
                    state=RunState.COMPLETED,
                    output=self._completed_output(snapshot.values),
                )
            failed_task = next((task for task in snapshot.tasks if task.error), None)
            if failed_task:
                return RunOutcome(
                    run_id=run_id,
                    state=RunState.FAILED,
                    error=_safe_error(failed_task.error),
                    failed_node=failed_task.name,
                    pending_nodes=list(snapshot.next),
                    checkpoint_created_at=snapshot.created_at,
                )
            return RunOutcome(
                run_id=run_id,
                state=RunState.INCOMPLETE,
                pending_nodes=list(snapshot.next),
                checkpoint_created_at=snapshot.created_at,
            )

    async def _invoke(
        self, graph: Any, graph_input: Any, config: dict[str, Any], run_id: str
    ) -> RunOutcome:
        try:
            result = await graph.ainvoke(
                graph_input,
                config=config,
                context=HarnessContext(provider=self.provider),
                durability="sync",
                version="v2",
            )
        except Exception as exc:
            return RunOutcome(
                run_id=run_id,
                state=RunState.FAILED,
                error=_safe_error(exc),
            )

        if not isinstance(result, GraphOutput):
            raise RuntimeError("LangGraph v2 invocation did not return GraphOutput")
        if result.interrupts:
            request = dict(result.interrupts[0].value)
            request["interrupt_id"] = result.interrupts[0].id
            return RunOutcome(
                run_id=run_id,
                state=RunState.NEEDS_REVIEW,
                review_request=request,
            )
        output = self._completed_output(result.value)
        return RunOutcome(run_id=run_id, state=RunState.COMPLETED, output=output)

    @staticmethod
    def _completed_output(values: dict[str, Any] | HarnessGraphOutput) -> dict[str, Any]:
        try:
            if isinstance(values, HarnessGraphOutput):
                output = values
            else:
                selected = {
                    key: values[key] for key in HarnessGraphOutput.model_fields if key in values
                }
                output = HarnessGraphOutput.model_validate(selected)
            if output.status != RunState.COMPLETED.value:
                raise RuntimeError("graph output is not completed")
            return output.model_dump(mode="json", by_alias=True, exclude_none=True)
        except ValidationError as exc:
            raise RuntimeError(
                f"completed graph output failed validation: {validation_error_summary(exc)}"
            ) from exc
