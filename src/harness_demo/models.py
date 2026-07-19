"""Public domain contracts. These models are independent of LangGraph."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from enum import StrEnum
from math import isfinite
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ITEM_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
RUN_ID_PATTERN = ITEM_ID_PATTERN
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
SCHEMA_VERSION = "2.0"


def _canonical_digest(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Decision(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    REVIEW = "REVIEW"


class Category(StrEnum):
    SAFE = "safe"
    HATE = "hate"
    VIOLENCE = "violence"
    SEXUAL = "sexual"
    SELF_HARM = "self_harm"
    ILLEGAL = "illegal"
    PII = "pii"
    SPAM = "spam"
    OTHER = "other"


class TextItem(StrictModel):
    id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def valid_id(cls, value: str) -> str:
        if not ITEM_ID_PATTERN.fullmatch(value):
            raise ValueError(
                "id must be 1-128 characters: letters, digits, dot, underscore, colon, hyphen"
            )
        return value

    @field_validator("text")
    @classmethod
    def valid_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank")
        if "\x00" in value:
            raise ValueError("text must not contain NUL")
        return value

    @field_validator("metadata")
    @classmethod
    def json_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        def validate_json(node: Any, depth: int = 0) -> None:
            if depth > 8:
                raise ValueError("metadata nesting exceeds 8 levels")
            if isinstance(node, float) and not isfinite(node):
                raise ValueError("metadata floats must be finite")
            if node is None or isinstance(node, (str, int, float, bool)):
                return
            if isinstance(node, list):
                for child in node:
                    validate_json(child, depth + 1)
                return
            if isinstance(node, dict) and all(isinstance(k, str) for k in node):
                for child in node.values():
                    validate_json(child, depth + 1)
                return
            raise ValueError("metadata must contain JSON-compatible values only")

        validate_json(value)
        return value


class BatchRequest(StrictModel):
    items: list[TextItem] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_ids(self) -> BatchRequest:
        ids = [item.id for item in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError("item ids must be unique within a batch")
        return self


class ModelAnalysis(StrictModel):
    """Provider-neutral structured output requested from the language model."""

    decision: Decision
    confidence: float = Field(ge=0, le=1)
    categories: list[Category] = Field(min_length=1, max_length=8)
    reason: str = Field(min_length=1, max_length=1000)
    evidence: list[str] = Field(default_factory=list, max_length=5)

    @field_validator("categories")
    @classmethod
    def unique_categories(cls, value: list[Category]) -> list[Category]:
        return list(dict.fromkeys(value))

    @field_validator("evidence")
    @classmethod
    def bounded_evidence(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for evidence in value:
            evidence = evidence.strip()
            if evidence and evidence not in cleaned:
                cleaned.append(evidence[:200])
        return cleaned


class LoopAction(StrEnum):
    ACCEPT = "ACCEPT"
    REVISE = "REVISE"
    HUMAN_REVIEW = "HUMAN_REVIEW"


class RevisionCode(StrEnum):
    UNVERIFIED_EVIDENCE = "UNVERIFIED_EVIDENCE"
    DECISION_CATEGORY_CONFLICT = "DECISION_CATEGORY_CONFLICT"
    FAIL_WITHOUT_PROHIBITED_CATEGORY = "FAIL_WITHOUT_PROHIBITED_CATEGORY"
    NO_PROGRESS = "NO_PROGRESS"


class LoopConfig(StrictModel):
    max_revision_rounds: int = Field(default=1, ge=0, le=3)


class ProviderSnapshot(StrictModel):
    """Non-secret model adapter identity frozen for the lifetime of a run."""

    name: str = Field(min_length=1, max_length=200)
    adapter: str = Field(min_length=1, max_length=200)
    model: str = Field(min_length=1, max_length=200)
    endpoint_digest: str
    structured_output_method: str = Field(min_length=1, max_length=64)
    prompt_version: str = Field(min_length=1, max_length=64)

    @field_validator("endpoint_digest")
    @classmethod
    def valid_endpoint_digest(cls, value: str) -> str:
        if not SHA256_PATTERN.fullmatch(value):
            raise ValueError("endpoint_digest must be a lowercase SHA-256 hex value")
        return value


class AnalysisRevision(StrictModel):
    next_iteration: int = Field(ge=1, le=3)
    codes: list[RevisionCode] = Field(min_length=1, max_length=3)
    prior_analysis: ModelAnalysis

    @field_validator("codes")
    @classmethod
    def unique_revision_codes(cls, value: list[RevisionCode]) -> list[RevisionCode]:
        if len(value) != len(set(value)):
            raise ValueError("revision codes must be unique")
        if RevisionCode.NO_PROGRESS in value:
            raise ValueError("NO_PROGRESS is terminal and cannot be sent for revision")
        return value


class LoopEvaluationRecord(StrictModel):
    action: LoopAction
    codes: list[RevisionCode] = Field(default_factory=list, max_length=4)
    reason: str = Field(min_length=1, max_length=500)
    evaluated_at: datetime
    budget_exhausted: bool = False

    @model_validator(mode="after")
    def action_matches_codes(self) -> LoopEvaluationRecord:
        if self.action is LoopAction.REVISE and not self.codes:
            raise ValueError("REVISE requires at least one revision code")
        if self.action is LoopAction.ACCEPT and self.codes:
            raise ValueError("ACCEPT cannot contain revision codes")
        if self.budget_exhausted and self.action is not LoopAction.HUMAN_REVIEW:
            raise ValueError("only HUMAN_REVIEW can exhaust the revision budget")
        return self


class AnalysisIterationRecord(StrictModel):
    iteration: int = Field(ge=0, le=3)
    provider: str = Field(min_length=1, max_length=200)
    analyzed_at: datetime
    analysis: ModelAnalysis
    evaluation: LoopEvaluationRecord | None = None


class ItemLoopTrace(StrictModel):
    item_id: str
    iterations: list[AnalysisIterationRecord] = Field(min_length=1, max_length=4)

    @field_validator("item_id")
    @classmethod
    def valid_item_id(cls, value: str) -> str:
        if not ITEM_ID_PATTERN.fullmatch(value):
            raise ValueError("invalid item_id")
        return value

    @model_validator(mode="after")
    def iterations_are_contiguous_and_terminal(self) -> ItemLoopTrace:
        numbers = [record.iteration for record in self.iterations]
        if numbers != list(range(len(numbers))):
            raise ValueError("loop iterations must be contiguous and start at zero")
        if any(record.evaluation is None for record in self.iterations):
            raise ValueError("completed loop trace requires an evaluation for every iteration")
        if any(
            record.evaluation.action is not LoopAction.REVISE for record in self.iterations[:-1]
        ):
            raise ValueError("only the final loop iteration may terminate")
        if self.iterations[-1].evaluation.action is LoopAction.REVISE:
            raise ValueError("final loop iteration cannot request another revision")
        return self


class LoopSummary(StrictModel):
    total_model_calls: int = Field(ge=0)
    revised_items: int = Field(ge=0)
    max_iteration: int = Field(ge=0, le=3)
    budget_exhausted_items: int = Field(ge=0)
    no_progress_items: int = Field(ge=0)


class PolicyConfig(StrictModel):
    version: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=2000)
    pass_confidence_threshold: float = Field(default=0.85, ge=0, le=1)
    fail_confidence_threshold: float = Field(default=0.85, ge=0, le=1)
    require_evidence_for_fail: bool = True
    prohibited_categories: list[Category] = Field(min_length=1)
    category_rules: dict[Category, str] = Field(min_length=1)

    @field_validator("prohibited_categories")
    @classmethod
    def no_non_blocking_categories(cls, value: list[Category]) -> list[Category]:
        invalid = {Category.SAFE, Category.OTHER}.intersection(value)
        if invalid:
            raise ValueError("safe and other cannot be prohibited categories")
        return list(dict.fromkeys(value))

    @field_validator("category_rules")
    @classmethod
    def bounded_category_rules(cls, value: dict[Category, str]) -> dict[Category, str]:
        if any(not rule.strip() or len(rule) > 2000 for rule in value.values()):
            raise ValueError("category rules must contain 1-2000 non-whitespace characters")
        return value

    @model_validator(mode="after")
    def category_rules_exactly_match_prohibited_categories(self) -> PolicyConfig:
        missing = set(self.prohibited_categories).difference(self.category_rules)
        if missing:
            raise ValueError(f"category_rules is missing prohibited categories: {sorted(missing)}")
        extra = set(self.category_rules).difference(self.prohibited_categories)
        if extra:
            raise ValueError(f"category_rules contains non-prohibited categories: {sorted(extra)}")
        return self


class HumanResolution(StrictModel):
    item_id: str
    decision: Decision
    reviewer: str = Field(min_length=1, max_length=200)
    comment: str = Field(min_length=1, max_length=2000)

    @field_validator("item_id")
    @classmethod
    def valid_item_id(cls, value: str) -> str:
        if not ITEM_ID_PATTERN.fullmatch(value):
            raise ValueError("invalid item_id")
        return value


class HumanReviewResponse(StrictModel):
    resolutions: list[HumanResolution] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_item_ids(self) -> HumanReviewResponse:
        ids = [resolution.item_id for resolution in self.resolutions]
        if len(ids) != len(set(ids)):
            raise ValueError("review resolutions must contain unique item ids")
        return self


class RunState(StrEnum):
    NOT_FOUND = "NOT_FOUND"
    INCOMPLETE = "INCOMPLETE"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class HumanReviewRecord(StrictModel):
    reviewer: str = Field(min_length=1, max_length=200)
    comment: str = Field(min_length=1, max_length=2000)
    reviewed_at: datetime


class ModerationResult(StrictModel):
    item_id: str
    decision: Decision
    decision_source: Literal["model_policy", "human"]
    model_decision: Decision
    confidence: float = Field(ge=0, le=1)
    categories: list[Category] = Field(min_length=1, max_length=8)
    reason: str = Field(min_length=1, max_length=1000)
    evidence: list[str] = Field(default_factory=list, max_length=5)
    verified_evidence: list[str] = Field(default_factory=list, max_length=5)
    policy_gate_reason: Literal[
        "model_or_policy_uncertain",
        "prohibited_category_with_sufficient_confidence",
        "fail_suggestion_did_not_meet_policy_gate",
        "pass_suggestion_met_policy_gate",
        "pass_suggestion_did_not_meet_policy_gate",
    ]
    matched_prohibited_categories: list[Category] = Field(default_factory=list)
    policy_version: str = Field(min_length=1, max_length=64)
    human_review: HumanReviewRecord | None = None

    @field_validator("item_id")
    @classmethod
    def valid_item_id(cls, value: str) -> str:
        if not ITEM_ID_PATTERN.fullmatch(value):
            raise ValueError("invalid item_id")
        return value

    @model_validator(mode="after")
    def internally_consistent(self) -> ModerationResult:
        for field_name, values in (
            ("categories", self.categories),
            ("evidence", self.evidence),
            ("verified_evidence", self.verified_evidence),
            ("matched_prohibited_categories", self.matched_prohibited_categories),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"{field_name} must not contain duplicates")
        if not set(self.verified_evidence).issubset(self.evidence):
            raise ValueError("verified_evidence must be a subset of evidence")
        if self.decision_source == "human" and self.human_review is None:
            raise ValueError("human decisions require human_review provenance")
        if self.decision_source == "model_policy" and self.human_review is not None:
            raise ValueError("model_policy decisions cannot contain human_review provenance")
        return self


class RunSummary(StrictModel):
    total: int = Field(ge=0)
    pass_count: int = Field(alias="pass", ge=0)
    fail: int = Field(ge=0)
    review: int = Field(ge=0)
    human_reviewed: int = Field(ge=0)

    @model_validator(mode="after")
    def counts_are_consistent(self) -> RunSummary:
        if self.total != self.pass_count + self.fail + self.review:
            raise ValueError("summary total must equal pass + fail + review")
        if self.human_reviewed > self.total:
            raise ValueError("human_reviewed cannot exceed total")
        return self


class HarnessGraphOutput(StrictModel):
    """Runtime-validated graph output; incomplete fields are allowed before completion."""

    schema_version: Literal["2.0"]
    harness_version: str = Field(min_length=1, max_length=64)
    run_id: str
    input_digest: str
    policy_version: str = Field(min_length=1, max_length=64)
    policy_digest: str
    provider_config: ProviderSnapshot
    provider_config_digest: str
    loop_config: LoopConfig
    loop_config_digest: str
    started_at: datetime
    completed_at: datetime | None = None
    status: Literal["RUNNING", "COMPLETED"] | None = None
    summary: RunSummary | None = None
    loop_summary: LoopSummary | None = None
    loop_trace: list[ItemLoopTrace] | None = None
    results: list[ModerationResult] | None = None
    audit_trail: list[dict[str, Any]] | None = None

    @field_validator("run_id")
    @classmethod
    def valid_run_id(cls, value: str) -> str:
        if not RUN_ID_PATTERN.fullmatch(value):
            raise ValueError("invalid run_id")
        return value

    @field_validator(
        "input_digest", "policy_digest", "provider_config_digest", "loop_config_digest"
    )
    @classmethod
    def valid_digest(cls, value: str) -> str:
        if not SHA256_PATTERN.fullmatch(value):
            raise ValueError("digest must be a lowercase SHA-256 hex value")
        return value

    @model_validator(mode="after")
    def completed_output_is_consistent(self) -> HarnessGraphOutput:
        if self.provider_config_digest != _canonical_digest(
            self.provider_config.model_dump(mode="json")
        ):
            raise ValueError("provider_config_digest does not match provider_config")
        if self.loop_config_digest != _canonical_digest(self.loop_config.model_dump(mode="json")):
            raise ValueError("loop_config_digest does not match loop_config")
        if self.status != "COMPLETED":
            return self
        if self.completed_at is None or self.summary is None or self.results is None:
            raise ValueError("completed output requires completed_at, summary, and results")
        if self.audit_trail is None or self.loop_summary is None or self.loop_trace is None:
            raise ValueError("completed output requires audit_trail, loop_summary, and loop_trace")
        if self.completed_at < self.started_at:
            raise ValueError("completed_at cannot precede started_at")

        result_ids = [result.item_id for result in self.results]
        if len(result_ids) != len(set(result_ids)):
            raise ValueError("completed output contains duplicate result item_ids")
        decisions = {decision: 0 for decision in Decision}
        for result in self.results:
            decisions[result.decision] += 1
            if result.policy_version != self.policy_version:
                raise ValueError("result policy_version does not match run policy_version")
        expected_summary = {
            "total": len(self.results),
            "pass": decisions[Decision.PASS],
            "fail": decisions[Decision.FAIL],
            "review": decisions[Decision.REVIEW],
            "human_reviewed": sum(result.decision_source == "human" for result in self.results),
        }
        if self.summary.model_dump(by_alias=True) != expected_summary:
            raise ValueError("summary does not match completed results")

        traces_by_id = {trace.item_id: trace for trace in self.loop_trace}
        if len(traces_by_id) != len(self.loop_trace) or set(traces_by_id) != set(result_ids):
            raise ValueError("loop_trace must contain exactly one trace for every result")
        expected_loop_summary = {
            "total_model_calls": sum(len(trace.iterations) for trace in self.loop_trace),
            "revised_items": sum(len(trace.iterations) > 1 for trace in self.loop_trace),
            "max_iteration": max(trace.iterations[-1].iteration for trace in self.loop_trace),
            "budget_exhausted_items": sum(
                trace.iterations[-1].evaluation.budget_exhausted for trace in self.loop_trace
            ),
            "no_progress_items": sum(
                RevisionCode.NO_PROGRESS in trace.iterations[-1].evaluation.codes
                for trace in self.loop_trace
            ),
        }
        if self.loop_summary.model_dump() != expected_loop_summary:
            raise ValueError("loop_summary does not match loop_trace")

        results_by_id = {result.item_id: result for result in self.results}
        for trace in self.loop_trace:
            if len(trace.iterations) > self.loop_config.max_revision_rounds + 1:
                raise ValueError("loop_trace exceeds configured revision budget")
            result = results_by_id[trace.item_id]
            final_iteration = trace.iterations[-1]
            final_analysis = final_iteration.analysis
            if result.decision_source == "human":
                if final_iteration.evaluation.action is not LoopAction.HUMAN_REVIEW:
                    raise ValueError("human result requires HUMAN_REVIEW loop termination")
            elif final_iteration.evaluation.action is not LoopAction.ACCEPT:
                raise ValueError("model_policy result requires ACCEPT loop termination")
            if (
                result.model_decision is not final_analysis.decision
                or result.confidence != final_analysis.confidence
                or result.categories != final_analysis.categories
                or result.reason != final_analysis.reason
                or result.evidence != final_analysis.evidence
            ):
                raise ValueError("final result does not match final loop analysis")

        valid_item_ids = set(result_ids)
        item_event_names = {
            "model_analysis_completed",
            "policy_adjudication_completed",
            "human_review_completed",
        }
        batch_event_names = {"batch_started", "batch_validated", "batch_completed"}
        allowed_event_names = item_event_names | batch_event_names
        event_keys: list[tuple[str, str | None, int | None]] = []
        events_by_key: dict[tuple[str, str | None, int | None], dict[str, Any]] = {}
        for event in self.audit_trail:
            event_name = event.get("event")
            timestamp = event.get("at")
            item_id = event.get("item_id")
            iteration = event.get("iteration")
            if not isinstance(event_name, str) or not event_name:
                raise ValueError("audit event requires a non-empty event name")
            if event_name not in allowed_event_names:
                raise ValueError("audit trail contains an unsupported event name")
            if not isinstance(timestamp, str):
                raise ValueError("audit event requires an ISO timestamp")
            try:
                parsed_at = datetime.fromisoformat(timestamp)
            except ValueError as exc:
                raise ValueError("audit event requires an ISO timestamp") from exc
            if parsed_at.tzinfo is None:
                raise ValueError("audit event timestamp must include a timezone")
            if item_id is not None and not isinstance(item_id, str):
                raise ValueError("audit event item_id must be a string")
            if event_name in item_event_names:
                if item_id is None:
                    raise ValueError("item audit event requires item_id")
                if not isinstance(iteration, int) or isinstance(iteration, bool) or iteration < 0:
                    raise ValueError("item audit event requires a non-negative iteration")
            elif item_id is not None or iteration is not None:
                raise ValueError("batch audit event cannot contain item_id or iteration")
            if item_id is not None and item_id not in valid_item_ids:
                raise ValueError("audit event references an unknown item_id")
            event_key = (event_name, item_id, iteration)
            event_keys.append(event_key)
            events_by_key[event_key] = event
        if len(event_keys) != len(set(event_keys)):
            raise ValueError("audit trail contains duplicate event/item/iteration keys")
        for event_name in ("batch_started", "batch_validated", "batch_completed"):
            if (event_name, None, None) not in event_keys:
                raise ValueError(f"audit trail is missing {event_name}")
        if events_by_key[("batch_started", None, None)].get("run_id") != self.run_id:
            raise ValueError("batch_started run_id does not match output run_id")
        validated_event = events_by_key[("batch_validated", None, None)]
        if validated_event.get("item_count") != len(self.results):
            raise ValueError("batch_validated item_count does not match results")
        if validated_event.get("input_digest") != self.input_digest:
            raise ValueError("batch_validated input_digest does not match output")
        if validated_event.get("policy_version") != self.policy_version:
            raise ValueError("batch_validated policy_version does not match output")
        if validated_event.get("policy_digest") != self.policy_digest:
            raise ValueError("batch_validated policy_digest does not match output")
        if validated_event.get("provider_config_digest") != self.provider_config_digest:
            raise ValueError("batch_validated provider_config_digest does not match output")
        if validated_event.get("loop_config_digest") != self.loop_config_digest:
            raise ValueError("batch_validated loop_config_digest does not match output")
        completed_event = events_by_key[("batch_completed", None, None)]
        if completed_event.get("summary") != expected_summary:
            raise ValueError("batch_completed summary does not match output summary")
        if completed_event.get("loop_summary") != expected_loop_summary:
            raise ValueError("batch_completed loop_summary does not match loop_trace")

        for trace in self.loop_trace:
            result = results_by_id[trace.item_id]
            for record in trace.iterations:
                analysis_key = ("model_analysis_completed", trace.item_id, record.iteration)
                evaluation_key = (
                    "policy_adjudication_completed",
                    trace.item_id,
                    record.iteration,
                )
                if analysis_key not in events_by_key or evaluation_key not in events_by_key:
                    raise ValueError(f"audit trail is incomplete for item_id {trace.item_id}")
                if events_by_key[analysis_key].get("provider") != record.provider:
                    raise ValueError("analysis audit provider does not match loop trace")
                if record.provider != self.provider_config.name:
                    raise ValueError("loop trace provider does not match frozen provider config")
                evaluation_event = events_by_key[evaluation_key]
                if evaluation_event.get("loop_action") != record.evaluation.action.value:
                    raise ValueError("evaluation audit action does not match loop trace")
                if evaluation_event.get("revision_codes", []) != [
                    code.value for code in record.evaluation.codes
                ]:
                    raise ValueError("evaluation audit codes do not match loop trace")
                if evaluation_event.get("policy_version") != self.policy_version:
                    raise ValueError("evaluation audit policy_version does not match output")

            final_iteration = trace.iterations[-1]
            human_key = ("human_review_completed", trace.item_id, final_iteration.iteration)
            if result.decision_source == "human":
                if human_key not in events_by_key:
                    raise ValueError("human result requires human review audit event")
                review_event = events_by_key[human_key]
                if review_event.get("decision") != result.decision.value:
                    raise ValueError("human review audit decision does not match result")
                if review_event.get("reviewer") != result.human_review.reviewer:
                    raise ValueError("human review audit reviewer does not match result")
            elif any(
                key[0] == "human_review_completed" and key[1] == trace.item_id for key in event_keys
            ):
                raise ValueError("audit trail has human review for a non-human decision")
        return self


class RunOutcome(StrictModel):
    run_id: str
    state: RunState
    output: dict[str, Any] | None = None
    review_request: dict[str, Any] | None = None
    error: str | None = None
    pending_nodes: list[str] = Field(default_factory=list)
    checkpoint_created_at: datetime | None = None
    failed_node: str | None = None

    @model_validator(mode="after")
    def state_payload_is_consistent(self) -> RunOutcome:
        if self.state is RunState.COMPLETED and self.output is None:
            raise ValueError("COMPLETED outcome requires output")
        if self.state is RunState.NEEDS_REVIEW and self.review_request is None:
            raise ValueError("NEEDS_REVIEW outcome requires review_request")
        if self.state is RunState.FAILED and not self.error:
            raise ValueError("FAILED outcome requires error")
        if self.state is not RunState.COMPLETED and self.output is not None:
            raise ValueError("only COMPLETED outcome can contain output")
        if self.state is not RunState.NEEDS_REVIEW and self.review_request is not None:
            raise ValueError("only NEEDS_REVIEW outcome can contain review_request")
        return self
