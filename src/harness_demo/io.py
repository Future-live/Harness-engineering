"""Bounded input parsing and atomic artifact writes."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from harness_demo.errors import InputValidationError, validation_error_summary
from harness_demo.models import BatchRequest, DataItem, HumanReviewResponse


def _ensure_bounded_file(path: Path, max_bytes: int) -> None:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise InputValidationError(f"cannot read input file {path}: {exc}") from exc
    if size > max_bytes:
        raise InputValidationError(f"input file is {size} bytes; limit is {max_bytes}")


def load_batch(path: Path, *, max_bytes: int) -> BatchRequest:
    _ensure_bounded_file(path, max_bytes)
    try:
        if path.suffix.lower() == ".jsonl":
            items: list[DataItem] = []
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        items.append(DataItem.model_validate_json(line))
                    except (json.JSONDecodeError, ValidationError) as exc:
                        detail = (
                            validation_error_summary(exc)
                            if isinstance(exc, ValidationError)
                            else str(exc)
                        )
                        raise InputValidationError(
                            f"invalid JSONL at line {line_number}: {detail}"
                        ) from exc
            return BatchRequest(items=items)

        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            raw = {"items": raw}
        return BatchRequest.model_validate(raw)
    except InputValidationError:
        raise
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        detail = validation_error_summary(exc) if isinstance(exc, ValidationError) else str(exc)
        raise InputValidationError(f"invalid batch file {path}: {detail}") from exc


def load_review(path: Path, *, max_bytes: int) -> HumanReviewResponse:
    _ensure_bounded_file(path, max_bytes)
    try:
        return HumanReviewResponse.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        detail = validation_error_summary(exc) if isinstance(exc, ValidationError) else str(exc)
        raise InputValidationError(f"invalid review file {path}: {detail}") from exc


def atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    """Write a private JSON file and durably publish it on the same filesystem."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            os.chmod(temporary_name, 0o600)
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        temporary_name = None
        if os.name != "nt":
            directory_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        return path
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
