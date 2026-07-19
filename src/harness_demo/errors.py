"""Stable error taxonomy used by retry and CLI boundaries."""

from __future__ import annotations

import json
import re
from typing import Any


def validation_error_summary(exc: Any) -> str:
    """Format Pydantic errors without echoing sensitive input values."""

    details = []
    for error in exc.errors(include_url=False, include_input=False):
        details.append(
            {
                "location": ".".join(str(part) for part in error.get("loc", ())),
                "type": error.get("type", "validation_error"),
                "message": error.get("msg", "invalid value"),
            }
        )
    return json.dumps(details, ensure_ascii=False, separators=(",", ":"))[:2000]


def redact_secrets(message: str) -> str:
    """Best-effort defense before exception text crosses the CLI/log boundary."""

    message = re.sub(
        r"((?:postgres(?:ql)?|https?)://[^:/\s]+:)[^@\s]+@",
        r"\1***@",
        message,
        flags=re.IGNORECASE,
    )
    message = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "sk-***", message)
    return message


class HarnessError(Exception):
    """Base class for expected Harness failures."""


class InputValidationError(HarnessError):
    """The batch or review input violates the public contract."""


class RunNotFoundError(HarnessError):
    """No checkpoint exists for the requested run."""


class RunConflictError(HarnessError):
    """The requested operation is incompatible with current run state."""


class ProviderConfigurationError(HarnessError):
    """A model or checkpointer adapter is not configured correctly."""


class TransientModelError(HarnessError):
    """A retryable model-provider failure."""


class PermanentModelError(HarnessError):
    """A non-retryable model-provider or structured-output failure."""
