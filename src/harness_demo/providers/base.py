"""Provider ports and the five-model ensemble runtime container."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Protocol

from harness_demo.models import (
    AgentProviderSnapshot,
    DataItem,
    EnsembleSnapshot,
    JudgeAnalysis,
    JudgeRevision,
    LabelerAnalysis,
    LabelerRecord,
    LabelingPolicy,
    ProviderSnapshot,
)


def endpoint_digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def provider_snapshot(provider: Any) -> ProviderSnapshot:
    factory = getattr(provider, "snapshot", None)
    if callable(factory):
        snapshot = ProviderSnapshot.model_validate(factory())
    else:
        provider_type = type(provider)
        name = getattr(provider, "name", "")
        snapshot = ProviderSnapshot(
            name=name,
            adapter=f"{provider_type.__module__}.{provider_type.__qualname__}",
            model=name,
            endpoint_digest=endpoint_digest("custom-provider"),
            structured_output_method="custom",
            prompt_version="custom",
        )
    if snapshot.name != getattr(provider, "name", None):
        raise ValueError("provider snapshot name must match provider.name")
    return snapshot


class LabelerProvider(Protocol):
    name: str

    def snapshot(self) -> ProviderSnapshot: ...

    async def label(
        self, item: DataItem, policy: LabelingPolicy, *, agent_id: str
    ) -> LabelerAnalysis: ...


class JudgeProvider(Protocol):
    name: str

    def snapshot(self) -> ProviderSnapshot: ...

    async def judge(
        self,
        item: DataItem,
        policy: LabelingPolicy,
        candidates: list[LabelerRecord],
        *,
        revision: JudgeRevision | None = None,
    ) -> JudgeAnalysis: ...


@dataclass(frozen=True, slots=True)
class NamedLabeler:
    agent_id: str
    provider: LabelerProvider


@dataclass(frozen=True, slots=True)
class ProviderEnsemble:
    labelers: tuple[NamedLabeler, NamedLabeler, NamedLabeler, NamedLabeler]
    judge_agent_id: str
    judge: JudgeProvider

    def __post_init__(self) -> None:
        if len({entry.agent_id for entry in self.labelers}) != 4:
            raise ValueError("ensemble requires four unique labeler agent_ids")
        if self.judge_agent_id in {entry.agent_id for entry in self.labelers}:
            raise ValueError("judge agent_id must differ from labeler agent_ids")

    def labeler(self, agent_id: str) -> LabelerProvider:
        for entry in self.labelers:
            if entry.agent_id == agent_id:
                return entry.provider
        raise KeyError(f"unknown labeler agent_id: {agent_id}")

    def snapshot(self) -> EnsembleSnapshot:
        return EnsembleSnapshot(
            labelers=[
                AgentProviderSnapshot(
                    agent_id=entry.agent_id,
                    provider=provider_snapshot(entry.provider),
                )
                for entry in self.labelers
            ],
            judge=AgentProviderSnapshot(
                agent_id=self.judge_agent_id,
                provider=provider_snapshot(self.judge),
            ),
        )
