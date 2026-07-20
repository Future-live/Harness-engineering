"""Canonical digests and checkpoint provenance validation."""

from __future__ import annotations

import hmac
from typing import Any

from pydantic import ValidationError

from harness_demo.errors import InputValidationError, validation_error_summary
from harness_demo.models import (
    SCHEMA_VERSION,
    BatchRequest,
    EnsembleSnapshot,
    LabelingPolicy,
    LoopConfig,
    canonical_digest,
)


def batch_digest(request: BatchRequest) -> str:
    return canonical_digest(request.model_dump(mode="json"))


def policy_digest(policy: LabelingPolicy) -> str:
    return canonical_digest(policy.model_dump(mode="json"))


def loop_config_digest(loop_config: LoopConfig) -> str:
    return canonical_digest(loop_config.model_dump(mode="json"))


def ensemble_config_digest(ensemble_config: EnsembleSnapshot) -> str:
    return canonical_digest(ensemble_config.model_dump(mode="json"))


def validate_checkpoint_provenance(
    values: dict[str, Any], *, expected_run_id: str | None = None
) -> tuple[BatchRequest, LabelingPolicy, LoopConfig, EnsembleSnapshot]:
    try:
        if values["schema_version"] != SCHEMA_VERSION:
            raise InputValidationError("unsupported checkpoint schema_version")
        if expected_run_id is not None and values["run_id"] != expected_run_id:
            raise InputValidationError("checkpoint run_id does not match requested run_id")
        request = BatchRequest.model_validate({"items": values["items"]})
        policy = LabelingPolicy.model_validate(values["policy"])
        loop_config = LoopConfig.model_validate(values["loop_config"])
        ensemble_config = EnsembleSnapshot.model_validate(values["ensemble_config"])
        checks = (
            (values["input_digest"], batch_digest(request), "input_digest"),
            (values["policy_digest"], policy_digest(policy), "policy_digest"),
            (
                values["ensemble_config_digest"],
                ensemble_config_digest(ensemble_config),
                "ensemble_config_digest",
            ),
            (
                values["loop_config_digest"],
                loop_config_digest(loop_config),
                "loop_config_digest",
            ),
        )
        for actual, expected, name in checks:
            if not hmac.compare_digest(actual, expected):
                raise InputValidationError(f"checkpoint {name} does not match frozen snapshot")
        harness_version = values["harness_version"]
        if not isinstance(harness_version, str) or not harness_version:
            raise InputValidationError("checkpoint harness_version is missing")
        return request, policy, loop_config, ensemble_config
    except InputValidationError:
        raise
    except ValidationError as exc:
        raise InputValidationError(
            f"invalid checkpointed input: {validation_error_summary(exc)}"
        ) from exc
    except (KeyError, TypeError) as exc:
        raise InputValidationError(
            f"checkpoint provenance is malformed: {type(exc).__name__}"
        ) from exc
