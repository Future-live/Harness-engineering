from __future__ import annotations

import json
import logging

from harness_demo.logging import JsonFormatter


def test_logging_redacts_secrets_and_drops_unapproved_extra_fields() -> None:
    record = logging.LogRecord(
        name="harness_demo.test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="request failed for https://user:password@example.test with sk-abcdefghijk",
        args=(),
        exc_info=None,
    )
    record.event = "test_failure"
    record.run_id = "run-1"
    record.untrusted_text = "must-not-appear"

    payload = json.loads(JsonFormatter().format(record))
    assert "password" not in payload["message"]
    assert "sk-abcdefghijk" not in payload["message"]
    assert payload["event"] == "test_failure"
    assert "untrusted_text" not in payload
