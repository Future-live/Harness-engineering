"""Public contracts for the ensemble data-labeling Harness."""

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
AGENT_ID_PATTERN = re.compile(r"^[a-z][a-z0-9-]{0,63}$")
LABEL_PATTERN = re.compile(r"^[a-z][a-z0-9_:-]{0,63}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
SCHEMA_VERSION = "3.0"


def canonical_digest(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class DataItem(StrictModel):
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
            if isinstance(node, dict) and all(isinstance(key, str) for key in node):
                for child in node.values():
                    validate_json(child, depth + 1)
                return
            raise ValueError("metadata must contain JSON-compatible values only")

        validate_json(value)
        return value


class BatchRequest(StrictModel):
    items: list[DataItem] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_ids(self) -> BatchRequest:
        ids = [item.id for item in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError("item ids must be unique within a batch")
        return self


class LabelDefinition(StrictModel):
    name: str
    description: str = Field(min_length=1, max_length=1000)
    keywords: list[str] = Field(default_factory=list, max_length=30)

    @field_validator("name")
    @classmethod
    def valid_name(cls, value: str) -> str:
        if not LABEL_PATTERN.fullmatch(value):
            raise ValueError("label name must be lowercase and contain only a-z, 0-9, _, :, -")
        return value

    @field_validator("keywords")
    @classmethod
    def clean_keywords(cls, value: list[str]) -> list[str]:
        cleaned = [keyword.strip()[:100] for keyword in value if keyword.strip()]
        return list(dict.fromkeys(cleaned))


class LabelingPolicy(StrictModel):
    version: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=2000)
    labels: list[LabelDefinition] = Field(min_length=2, max_length=100)
    fallback_label: str = "other"
    min_labeler_support: int = Field(default=2, ge=1, le=4)
    judge_confidence_threshold: float = Field(default=0.75, ge=0, le=1)
    require_grounded_evidence: bool = True
    max_labels_per_item: int = Field(default=3, ge=1, le=5)

    @model_validator(mode="after")
    def taxonomy_is_consistent(self) -> LabelingPolicy:
        names = [label.name for label in self.labels]
        if len(names) != len(set(names)):
            raise ValueError("policy label names must be unique")
        if self.fallback_label not in names:
            raise ValueError("fallback_label must exist in labels")
        return self

    @property
    def label_names(self) -> set[str]:
        return {label.name for label in self.labels}


class LabelerAnalysis(StrictModel):
    labels: list[str] = Field(min_length=1, max_length=5)
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(min_length=1, max_length=1000)
    evidence: list[str] = Field(default_factory=list, max_length=5)

    @field_validator("labels", "evidence")
    @classmethod
    def unique_strings(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip()[:200] for item in value if item.strip()))


class JudgeDecision(StrEnum):
    LABELED = "LABELED"
    REVIEW = "REVIEW"


class JudgeAnalysis(StrictModel):
    decision: JudgeDecision
    labels: list[str] = Field(default_factory=list, max_length=5)
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(min_length=1, max_length=1000)
    evidence: list[str] = Field(default_factory=list, max_length=5)

    @field_validator("labels", "evidence")
    @classmethod
    def unique_strings(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip()[:200] for item in value if item.strip()))

    @model_validator(mode="after")
    def labeled_requires_labels(self) -> JudgeAnalysis:
        if self.decision is JudgeDecision.LABELED and not self.labels:
            raise ValueError("LABELED judge decision requires at least one label")
        return self


class LoopAction(StrEnum):
    ACCEPT = "ACCEPT"
    REVISE = "REVISE"
    HUMAN_REVIEW = "HUMAN_REVIEW"


class RevisionCode(StrEnum):
    UNKNOWN_LABEL = "UNKNOWN_LABEL"
    UNSUPPORTED_LABEL = "UNSUPPORTED_LABEL"
    UNVERIFIED_EVIDENCE = "UNVERIFIED_EVIDENCE"
    TOO_MANY_LABELS = "TOO_MANY_LABELS"
    NO_PROGRESS = "NO_PROGRESS"


class LoopConfig(StrictModel):
    max_revision_rounds: int = Field(default=1, ge=0, le=3)


class ProviderSnapshot(StrictModel):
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


class AgentProviderSnapshot(StrictModel):
    agent_id: str
    provider: ProviderSnapshot

    @field_validator("agent_id")
    @classmethod
    def valid_agent_id(cls, value: str) -> str:
        if not AGENT_ID_PATTERN.fullmatch(value):
            raise ValueError("invalid agent_id")
        return value


class EnsembleSnapshot(StrictModel):
    labelers: list[AgentProviderSnapshot] = Field(min_length=4, max_length=4)
    judge: AgentProviderSnapshot

    @model_validator(mode="after")
    def agents_are_unique(self) -> EnsembleSnapshot:
        labeler_ids = [entry.agent_id for entry in self.labelers]
        if len(labeler_ids) != len(set(labeler_ids)):
            raise ValueError("the four labeler agent_ids must be unique")
        if self.judge.agent_id in labeler_ids:
            raise ValueError("judge agent_id must differ from labeler agent_ids")
        return self


class JudgeRevision(StrictModel):
    next_iteration: int = Field(ge=1, le=3)
    codes: list[RevisionCode] = Field(min_length=1, max_length=4)
    prior_analysis: JudgeAnalysis

    @field_validator("codes")
    @classmethod
    def valid_codes(cls, value: list[RevisionCode]) -> list[RevisionCode]:
        if len(value) != len(set(value)):
            raise ValueError("revision codes must be unique")
        if RevisionCode.NO_PROGRESS in value:
            raise ValueError("NO_PROGRESS is terminal and cannot be sent for revision")
        return value


class LoopEvaluationRecord(StrictModel):
    action: LoopAction
    codes: list[RevisionCode] = Field(default_factory=list, max_length=5)
    reason: str = Field(min_length=1, max_length=500)
    evaluated_at: datetime
    budget_exhausted: bool = False

    @model_validator(mode="after")
    def action_matches_codes(self) -> LoopEvaluationRecord:
        if self.action is LoopAction.REVISE and not self.codes:
            raise ValueError("REVISE requires revision codes")
        if self.action is LoopAction.ACCEPT and self.codes:
            raise ValueError("ACCEPT cannot contain revision codes")
        if self.budget_exhausted and self.action is not LoopAction.HUMAN_REVIEW:
            raise ValueError("only HUMAN_REVIEW can exhaust revision budget")
        return self


class LabelerRecord(StrictModel):
    item_id: str
    agent_id: str
    provider: str = Field(min_length=1, max_length=200)
    analyzed_at: datetime
    analysis: LabelerAnalysis

    @field_validator("item_id")
    @classmethod
    def valid_item_id(cls, value: str) -> str:
        if not ITEM_ID_PATTERN.fullmatch(value):
            raise ValueError("invalid item_id")
        return value

    @field_validator("agent_id")
    @classmethod
    def valid_agent_id(cls, value: str) -> str:
        if not AGENT_ID_PATTERN.fullmatch(value):
            raise ValueError("invalid agent_id")
        return value


class LabelAssessment(StrictModel):
    accepted: bool
    codes: list[RevisionCode] = Field(default_factory=list)
    reason: str = Field(min_length=1, max_length=500)
    verified_evidence: list[str] = Field(default_factory=list, max_length=5)
    label_support: dict[str, int] = Field(default_factory=dict)
    consensus_available: bool

    @model_validator(mode="after")
    def accepted_has_no_defects(self) -> LabelAssessment:
        if self.accepted and self.codes:
            raise ValueError("accepted assessment cannot contain revision codes")
        return self


class JudgeIterationRecord(StrictModel):
    iteration: int = Field(ge=0, le=3)
    provider: str = Field(min_length=1, max_length=200)
    analyzed_at: datetime
    analysis: JudgeAnalysis
    assessment: LabelAssessment | None = None
    evaluation: LoopEvaluationRecord | None = None


class ItemLoopTrace(StrictModel):
    item_id: str
    iterations: list[JudgeIterationRecord] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def contiguous_and_terminal(self) -> ItemLoopTrace:
        if [record.iteration for record in self.iterations] != list(range(len(self.iterations))):
            raise ValueError("judge iterations must be contiguous and start at zero")
        if any(
            record.assessment is None or record.evaluation is None for record in self.iterations
        ):
            raise ValueError(
                "completed trace requires assessment and evaluation for every iteration"
            )
        if any(
            record.evaluation.action is not LoopAction.REVISE for record in self.iterations[:-1]
        ):
            raise ValueError("only the final judge iteration may terminate")
        if self.iterations[-1].evaluation.action is LoopAction.REVISE:
            raise ValueError("final judge iteration cannot request revision")
        return self


class LoopSummary(StrictModel):
    total_labeler_calls: int = Field(ge=0)
    total_judge_calls: int = Field(ge=0)
    revised_items: int = Field(ge=0)
    max_iteration: int = Field(ge=0, le=3)
    budget_exhausted_items: int = Field(ge=0)
    no_progress_items: int = Field(ge=0)


class HumanResolution(StrictModel):
    item_id: str
    labels: list[str] = Field(min_length=1, max_length=5)
    reviewer: str = Field(min_length=1, max_length=200)
    comment: str = Field(min_length=1, max_length=2000)

    @field_validator("labels")
    @classmethod
    def unique_labels(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(value))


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


class TaggingResult(StrictModel):
    item_id: str
    labels: list[str] = Field(min_length=1, max_length=5)
    decision_source: Literal["judge", "human"]
    judge_decision: JudgeDecision
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(min_length=1, max_length=1000)
    evidence: list[str] = Field(default_factory=list, max_length=5)
    verified_evidence: list[str] = Field(default_factory=list, max_length=5)
    label_support: dict[str, int]
    labeler_analyses: list[LabelerRecord] = Field(min_length=4, max_length=4)
    policy_version: str = Field(min_length=1, max_length=64)
    human_review: HumanReviewRecord | None = None

    @model_validator(mode="after")
    def internally_consistent(self) -> TaggingResult:
        if len(self.labels) != len(set(self.labels)):
            raise ValueError("result labels must be unique")
        if not set(self.verified_evidence).issubset(self.evidence):
            raise ValueError("verified_evidence must be a subset of evidence")
        if self.decision_source == "human" and self.human_review is None:
            raise ValueError("human result requires human_review provenance")
        if self.decision_source == "judge" and self.human_review is not None:
            raise ValueError("judge result cannot contain human_review provenance")
        return self


class RunSummary(StrictModel):
    total: int = Field(ge=0)
    auto_labeled: int = Field(ge=0)
    human_labeled: int = Field(ge=0)
    disagreement_items: int = Field(ge=0)

    @model_validator(mode="after")
    def counts_are_consistent(self) -> RunSummary:
        if self.total != self.auto_labeled + self.human_labeled:
            raise ValueError("total must equal auto_labeled + human_labeled")
        if self.disagreement_items > self.total:
            raise ValueError("disagreement_items cannot exceed total")
        return self


class HarnessGraphOutput(StrictModel):
    schema_version: Literal["3.0"]
    harness_version: str = Field(min_length=1, max_length=64)
    run_id: str
    input_digest: str
    policy: LabelingPolicy
    policy_digest: str
    ensemble_config: EnsembleSnapshot
    ensemble_config_digest: str
    loop_config: LoopConfig
    loop_config_digest: str
    started_at: datetime
    completed_at: datetime | None = None
    status: Literal["RUNNING", "COMPLETED"] | None = None
    summary: RunSummary | None = None
    loop_summary: LoopSummary | None = None
    labeler_records: list[LabelerRecord] | None = None
    loop_trace: list[ItemLoopTrace] | None = None
    results: list[TaggingResult] | None = None
    audit_trail: list[dict[str, Any]] | None = None

    @field_validator("run_id")
    @classmethod
    def valid_run_id(cls, value: str) -> str:
        if not RUN_ID_PATTERN.fullmatch(value):
            raise ValueError("invalid run_id")
        return value

    @field_validator(
        "input_digest", "policy_digest", "ensemble_config_digest", "loop_config_digest"
    )
    @classmethod
    def valid_digest(cls, value: str) -> str:
        if not SHA256_PATTERN.fullmatch(value):
            raise ValueError("digest must be a lowercase SHA-256 hex value")
        return value

    @model_validator(mode="after")
    def completed_output_is_consistent(self) -> HarnessGraphOutput:
        for snapshot, digest, name in (
            (self.policy.model_dump(mode="json"), self.policy_digest, "policy"),
            (
                self.ensemble_config.model_dump(mode="json"),
                self.ensemble_config_digest,
                "ensemble_config",
            ),
            (self.loop_config.model_dump(mode="json"), self.loop_config_digest, "loop_config"),
        ):
            if canonical_digest(snapshot) != digest:
                raise ValueError(f"{name}_digest does not match {name}")
        if self.status != "COMPLETED":
            return self
        if any(
            value is None
            for value in (
                self.completed_at,
                self.summary,
                self.loop_summary,
                self.labeler_records,
                self.loop_trace,
                self.results,
                self.audit_trail,
            )
        ):
            raise ValueError("completed output is missing required result or audit fields")
        if self.completed_at < self.started_at:
            raise ValueError("completed_at cannot precede started_at")

        result_ids = [result.item_id for result in self.results]
        if len(result_ids) != len(set(result_ids)):
            raise ValueError("completed output contains duplicate result item_ids")
        results_by_id = {result.item_id: result for result in self.results}
        expected_summary = {
            "total": len(self.results),
            "auto_labeled": sum(result.decision_source == "judge" for result in self.results),
            "human_labeled": sum(result.decision_source == "human" for result in self.results),
            "disagreement_items": sum(
                len({tuple(sorted(record.analysis.labels)) for record in result.labeler_analyses})
                > 1
                for result in self.results
            ),
        }
        if self.summary.model_dump() != expected_summary:
            raise ValueError("summary does not match results")

        expected_labeler_ids = {entry.agent_id for entry in self.ensemble_config.labelers}
        records_by_item: dict[str, list[LabelerRecord]] = {item_id: [] for item_id in result_ids}
        for record in self.labeler_records:
            if record.item_id not in records_by_item:
                raise ValueError("labeler record references unknown item_id")
            records_by_item[record.item_id].append(record)
        if len(self.labeler_records) != len(self.results) * 4:
            raise ValueError("completed output requires exactly four labeler records per item")

        traces_by_id = {trace.item_id: trace for trace in self.loop_trace}
        if len(traces_by_id) != len(self.loop_trace) or set(traces_by_id) != set(result_ids):
            raise ValueError("loop_trace must contain exactly one trace per result")
        expected_loop_summary = {
            "total_labeler_calls": len(self.labeler_records),
            "total_judge_calls": sum(len(trace.iterations) for trace in self.loop_trace),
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
            raise ValueError("loop_summary does not match execution records")

        taxonomy = self.policy.label_names
        provider_by_agent = {
            entry.agent_id: entry.provider.name for entry in self.ensemble_config.labelers
        }
        for item_id, result in results_by_id.items():
            item_records = records_by_item[item_id]
            if {record.agent_id for record in item_records} != expected_labeler_ids:
                raise ValueError("item does not contain the frozen four-labeler ensemble")
            if any(
                record.provider != provider_by_agent[record.agent_id] for record in item_records
            ):
                raise ValueError("labeler record provider does not match frozen ensemble")
            support = {
                label: sum(label in record.analysis.labels for record in item_records)
                for label in taxonomy
            }
            support = {label: count for label, count in support.items() if count}
            if result.label_support != support:
                raise ValueError("result label_support does not match labeler records")
            if result.labeler_analyses != item_records:
                raise ValueError("result labeler analyses do not match run records")
            if not set(result.labels).issubset(taxonomy):
                raise ValueError("result contains label outside frozen taxonomy")
            trace = traces_by_id[item_id]
            if len(trace.iterations) > self.loop_config.max_revision_rounds + 1:
                raise ValueError("judge trace exceeds revision budget")
            final = trace.iterations[-1]
            if final.provider != self.ensemble_config.judge.provider.name:
                raise ValueError("judge trace provider does not match frozen ensemble")
            if result.decision_source == "judge":
                if final.evaluation.action is not LoopAction.ACCEPT:
                    raise ValueError("judge result requires ACCEPT termination")
                if result.labels != final.analysis.labels:
                    raise ValueError("automatic labels do not match final judge analysis")
            elif final.evaluation.action is not LoopAction.HUMAN_REVIEW:
                raise ValueError("human result requires HUMAN_REVIEW termination")
            if (
                result.judge_decision is not final.analysis.decision
                or result.confidence != final.analysis.confidence
                or result.reason != final.analysis.reason
                or result.evidence != final.analysis.evidence
            ):
                raise ValueError("result provenance does not match final judge analysis")

        event_keys: set[tuple[str, str | None, str | None, int | None]] = set()
        events_by_key: dict[tuple[str, str | None, str | None, int | None], dict[str, Any]] = {}
        allowed = {
            "batch_started",
            "batch_validated",
            "labeler_analysis_completed",
            "judge_analysis_completed",
            "judge_evaluation_completed",
            "human_review_completed",
            "batch_completed",
        }
        for event in self.audit_trail:
            name = event.get("event")
            item_id = event.get("item_id")
            agent_id = event.get("agent_id")
            iteration = event.get("iteration")
            if name not in allowed or not isinstance(event.get("at"), str):
                raise ValueError("unsupported or malformed audit event")
            try:
                timestamp = datetime.fromisoformat(event["at"])
            except ValueError as exc:
                raise ValueError("audit timestamp must be ISO-8601") from exc
            if timestamp.tzinfo is None:
                raise ValueError("audit timestamp must include timezone")
            key = (name, item_id, agent_id, iteration)
            if key in event_keys:
                raise ValueError("duplicate audit event identity")
            event_keys.add(key)
            events_by_key[key] = event

        for name in ("batch_started", "batch_validated", "batch_completed"):
            if (name, None, None, None) not in events_by_key:
                raise ValueError(f"audit trail is missing {name}")
        validated = events_by_key[("batch_validated", None, None, None)]
        if (
            validated.get("item_count") != len(self.results)
            or validated.get("policy_digest") != self.policy_digest
            or validated.get("ensemble_config_digest") != self.ensemble_config_digest
            or validated.get("loop_config_digest") != self.loop_config_digest
        ):
            raise ValueError("batch_validated event does not match frozen run configuration")
        completed = events_by_key[("batch_completed", None, None, None)]
        if (
            completed.get("summary") != expected_summary
            or completed.get("loop_summary") != expected_loop_summary
        ):
            raise ValueError("batch_completed event does not match output")

        for item_id, result in results_by_id.items():
            for record in records_by_item[item_id]:
                key = ("labeler_analysis_completed", item_id, record.agent_id, None)
                if (
                    key not in events_by_key
                    or events_by_key[key].get("provider") != record.provider
                ):
                    raise ValueError("labeler audit does not match execution record")
            trace = traces_by_id[item_id]
            for iteration_record in trace.iterations:
                analysis_key = (
                    "judge_analysis_completed",
                    item_id,
                    self.ensemble_config.judge.agent_id,
                    iteration_record.iteration,
                )
                evaluation_key = (
                    "judge_evaluation_completed",
                    item_id,
                    self.ensemble_config.judge.agent_id,
                    iteration_record.iteration,
                )
                if analysis_key not in events_by_key or evaluation_key not in events_by_key:
                    raise ValueError("judge audit trail is incomplete")
                if (
                    events_by_key[evaluation_key].get("loop_action")
                    != iteration_record.evaluation.action.value
                ):
                    raise ValueError("judge evaluation audit does not match loop trace")
            human_key = (
                "human_review_completed",
                item_id,
                None,
                trace.iterations[-1].iteration,
            )
            if result.decision_source == "human" and human_key not in events_by_key:
                raise ValueError("human result requires human audit event")
            if result.decision_source == "judge" and human_key in events_by_key:
                raise ValueError("automatic result cannot contain human audit event")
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
