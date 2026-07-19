"""Small JSON logging setup with a deliberate no-content logging contract."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any, ClassVar

from harness_demo.errors import redact_secrets


class JsonFormatter(logging.Formatter):
    _reserved: ClassVar[set[str]] = set(logging.makeLogRecord({}).__dict__)
    _allowed_extra: ClassVar[set[str]] = {
        "artifact",
        "error",
        "event",
        "exception_type",
        "run_id",
        "state",
    }

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        for key, value in record.__dict__.items():
            if key in self._allowed_extra and key not in self._reserved:
                payload[key] = redact_secrets(value) if isinstance(value, str) else value
        if record.exc_info:
            payload["exception_type"] = record.exc_info[0].__name__
        return json.dumps(payload, ensure_ascii=False, default=str, separators=(",", ":"))


def configure_logging(level: str) -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    application_logger = logging.getLogger("harness_demo")
    application_logger.handlers = [handler]
    application_logger.setLevel(level)
    application_logger.propagate = False
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        root_logger.addHandler(logging.NullHandler())
