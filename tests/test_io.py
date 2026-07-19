from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from harness_demo.cli import _persist_outcome
from harness_demo.config import Settings
from harness_demo.errors import InputValidationError
from harness_demo.io import atomic_write_json, load_batch
from harness_demo.models import RunOutcome, RunState


def test_load_jsonl_and_atomic_private_output(tmp_path: Path) -> None:
    source = tmp_path / "input.jsonl"
    source.write_text(
        '{"id":"a","text":"alpha"}\n{"id":"b","text":"beta"}\n',
        encoding="utf-8",
    )
    request = load_batch(source, max_bytes=1024)
    assert [item.id for item in request.items] == ["a", "b"]

    target = atomic_write_json(tmp_path / "result.json", {"ok": True})
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True}
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_input_size_limit(tmp_path: Path) -> None:
    source = tmp_path / "large.jsonl"
    source.write_text("x" * 100, encoding="utf-8")
    with pytest.raises(InputValidationError, match="limit"):
        load_batch(source, max_bytes=10)


def test_validation_error_does_not_echo_sensitive_text(tmp_path: Path) -> None:
    source = tmp_path / "invalid.jsonl"
    secret = "never-echo-this-sensitive-text"
    source.write_text(
        json.dumps({"id": "invalid id", "text": secret}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(InputValidationError) as captured:
        load_batch(source, max_bytes=1024)
    assert secret not in str(captured.value)


def test_run_artifact_is_one_atomic_state_file(tmp_path: Path) -> None:
    settings = Settings(provider="mock", output_dir=tmp_path)
    pending = RunOutcome(
        run_id="artifact-run",
        state=RunState.NEEDS_REVIEW,
        review_request={"items": [{"item_id": "a"}]},
    )
    path = _persist_outcome(settings, pending)
    assert path == tmp_path / "artifact-run.outcome.json"
    assert json.loads(path.read_text(encoding="utf-8"))["state"] == "NEEDS_REVIEW"

    completed = RunOutcome(
        run_id="artifact-run",
        state=RunState.COMPLETED,
        output={"run_id": "artifact-run", "status": "COMPLETED"},
    )
    assert _persist_outcome(settings, completed) == path
    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "COMPLETED"
    assert list(tmp_path.glob("artifact-run.*.json")) == [path]
