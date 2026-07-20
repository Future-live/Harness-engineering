"""Composition root for the four-labeler and one-judge ensemble."""

from __future__ import annotations

from harness_demo.config import Settings
from harness_demo.errors import ProviderConfigurationError
from harness_demo.providers.base import NamedLabeler, ProviderEnsemble
from harness_demo.providers.mock import create_mock_ensemble


def create_ensemble(settings: Settings) -> ProviderEnsemble:
    if settings.provider == "mock":
        return create_mock_ensemble()

    try:
        settings.require_model_credentials()
        assert settings.model_api_key is not None
        from harness_demo.providers.openai import (
            OpenAIJudgeProvider,
            OpenAILabelerProvider,
        )

        labelers = tuple(
            NamedLabeler(
                agent_id=f"labeler-{index}",
                provider=OpenAILabelerProvider(
                    agent_id=f"labeler-{index}",
                    model_name=model_name,
                    api_key=settings.model_api_key,
                    base_url=settings.model_base_url,
                    timeout_seconds=settings.model_timeout_seconds,
                    structured_output_method=settings.structured_output_method,
                ),
            )
            for index, model_name in enumerate(settings.labeler_model_names, start=1)
        )
        judge = OpenAIJudgeProvider(
            model_name=settings.judge_model_name,
            api_key=settings.model_api_key,
            base_url=settings.model_base_url,
            timeout_seconds=settings.model_timeout_seconds,
            structured_output_method=settings.structured_output_method,
        )
        return ProviderEnsemble(
            labelers=labelers,
            judge_agent_id="judge",
            judge=judge,
        )
    except (ValueError, ImportError) as exc:
        raise ProviderConfigurationError(str(exc)) from exc
