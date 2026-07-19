"""Canonical digests and checkpoint provenance validation."""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any

from pydantic import ValidationError

from harness_demo.errors import InputValidationError, validation_error_summary
from harness_demo.models import (
    SCHEMA_VERSION,
    BatchRequest,
    LoopConfig,
    PolicyConfig,
    ProviderSnapshot,
)


def _canonical_digest(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def batch_digest(request: BatchRequest) -> str:
    return _canonical_digest(request.model_dump(mode="json"))


def policy_digest(policy: PolicyConfig) -> str:
    return _canonical_digest(policy.model_dump(mode="json"))


def loop_config_digest(loop_config: LoopConfig) -> str:
    return _canonical_digest(loop_config.model_dump(mode="json"))


def provider_config_digest(provider_config: ProviderSnapshot) -> str:
    return _canonical_digest(provider_config.model_dump(mode="json"))


def validate_checkpoint_provenance(
    values: dict[str, Any], *, expected_run_id: str | None = None
) -> tuple[BatchRequest, PolicyConfig, LoopConfig, ProviderSnapshot]:
    """Validate immutable run inputs every time durable state crosses the service boundary."""

    try:
        if values["schema_version"] != SCHEMA_VERSION:
            raise InputValidationError("unsupported checkpoint schema_version")
        run_id = values["run_id"]
        if expected_run_id is not None and run_id != expected_run_id:
            raise InputValidationError("checkpoint run_id does not match requested run_id")
        request = BatchRequest.model_validate({"items": values["items"]})
        policy = PolicyConfig.model_validate(values["policy"])
        loop_config = LoopConfig.model_validate(values["loop_config"])
        provider_config = ProviderSnapshot.model_validate(values["provider_config"])
        if values["policy_version"] != policy.version:
            raise InputValidationError("checkpoint policy_version does not match policy snapshot")
        if not hmac.compare_digest(values["input_digest"], batch_digest(request)):
            raise InputValidationError("checkpoint input_digest does not match input snapshot")
        if not hmac.compare_digest(values["policy_digest"], policy_digest(policy)):
            raise InputValidationError("checkpoint policy_digest does not match policy snapshot")
        if not hmac.compare_digest(
            values["provider_config_digest"], provider_config_digest(provider_config)
        ):
            raise InputValidationError(
                "checkpoint provider_config_digest does not match provider configuration"
            )
        if not hmac.compare_digest(values["loop_config_digest"], loop_config_digest(loop_config)):
            raise InputValidationError(
                "checkpoint loop_config_digest does not match loop configuration"
            )
        harness_version = values["harness_version"]
        if not isinstance(harness_version, str) or not harness_version:
            raise InputValidationError("checkpoint harness_version is missing")
        return request, policy, loop_config, provider_config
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
