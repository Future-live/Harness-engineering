from __future__ import annotations

from dataclasses import dataclass, field

from harness_demo.providers.openai import _is_transient


@dataclass
class FakeResponse:
    status_code: int
    headers: dict[str, str] = field(default_factory=dict)


class FakeProviderError(Exception):
    def __init__(self, status_code: int, headers: dict[str, str] | None = None) -> None:
        self.response = FakeResponse(status_code, headers or {})


def test_provider_retry_classification_matches_sdk_http_semantics() -> None:
    for status_code in (408, 409, 429, 500, 503):
        assert _is_transient(FakeProviderError(status_code))
    for status_code in (400, 401, 403, 404, 422):
        assert not _is_transient(FakeProviderError(status_code))

    assert _is_transient(FakeProviderError(400, {"x-should-retry": "true"}))
    assert not _is_transient(FakeProviderError(503, {"x-should-retry": "false"}))
