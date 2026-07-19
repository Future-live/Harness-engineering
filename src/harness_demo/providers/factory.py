"""Provider composition root."""

from __future__ import annotations

from harness_demo.config import Settings
from harness_demo.errors import ProviderConfigurationError
from harness_demo.providers.base import AnalysisProvider
from harness_demo.providers.mock import MockAnalysisProvider


def create_provider(settings: Settings) -> AnalysisProvider:
    if settings.provider == "mock":
        return MockAnalysisProvider()

    try:
        settings.require_model_credentials()
        assert settings.model_api_key is not None
        from harness_demo.providers.openai import OpenAIAnalysisProvider

        return OpenAIAnalysisProvider(
            model_name=settings.model_name,
            api_key=settings.model_api_key,
            base_url=settings.model_base_url,
            timeout_seconds=settings.model_timeout_seconds,
            structured_output_method=settings.structured_output_method,
        )
    except (ValueError, ImportError) as exc:
        raise ProviderConfigurationError(str(exc)) from exc
