"""Model-provider boundary used by the graph runtime context."""

from __future__ import annotations

import hashlib
from typing import Any, Protocol

from harness_demo.models import (
    AnalysisRevision,
    ModelAnalysis,
    PolicyConfig,
    ProviderSnapshot,
    TextItem,
)


def endpoint_digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def provider_snapshot(provider: Any) -> ProviderSnapshot:
    """Return a non-secret, stable execution identity for a provider instance."""

    factory = getattr(provider, "snapshot", None)
    if callable(factory):
        snapshot = ProviderSnapshot.model_validate(factory())
    else:
        provider_type = type(provider)
        adapter = f"{provider_type.__module__}.{provider_type.__qualname__}"
        name = getattr(provider, "name", "")
        snapshot = ProviderSnapshot(
            name=name,
            adapter=adapter,
            model=name,
            endpoint_digest=endpoint_digest("custom-provider"),
            structured_output_method="custom",
            prompt_version="custom",
        )
    if snapshot.name != getattr(provider, "name", None):
        raise ValueError("provider snapshot name must match provider.name")
    return snapshot


class AnalysisProvider(Protocol):
    name: str

    def snapshot(self) -> ProviderSnapshot:
        """Return non-secret model, endpoint, schema method, and prompt provenance."""
        ...

    async def analyze(
        self,
        item: TextItem,
        policy: PolicyConfig,
        *,
        revision: AnalysisRevision | None = None,
    ) -> ModelAnalysis:
        """Return validated structured analysis for one text item."""
        ...
