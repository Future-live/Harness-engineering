from __future__ import annotations

from copy import deepcopy

import pytest

from harness_demo.errors import InputValidationError
from harness_demo.integrity import (
    batch_digest,
    loop_config_digest,
    policy_digest,
    provider_config_digest,
    validate_checkpoint_provenance,
)
from harness_demo.models import (
    SCHEMA_VERSION,
    BatchRequest,
    LoopConfig,
    PolicyConfig,
    ProviderSnapshot,
    TextItem,
)
from harness_demo.providers.base import endpoint_digest


def checkpoint_values(policy: PolicyConfig) -> dict[str, object]:
    request = BatchRequest(items=[TextItem(id="a", text="immutable input")])
    loop_config = LoopConfig(max_revision_rounds=1)
    provider_config = ProviderSnapshot(
        name="test-provider",
        adapter="tests.provider",
        model="test-model",
        endpoint_digest=endpoint_digest("test-endpoint"),
        structured_output_method="test",
        prompt_version="test-v1",
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "harness_version": "0.2.0",
        "run_id": "integrity-run",
        "input_digest": batch_digest(request),
        "policy_version": policy.version,
        "policy_digest": policy_digest(policy),
        "provider_config": provider_config.model_dump(mode="json"),
        "provider_config_digest": provider_config_digest(provider_config),
        "loop_config": loop_config.model_dump(mode="json"),
        "loop_config_digest": loop_config_digest(loop_config),
        "items": [item.model_dump(mode="json") for item in request.items],
        "policy": policy.model_dump(mode="json"),
    }


def test_checkpoint_provenance_rejects_mutated_input(policy: PolicyConfig) -> None:
    values = checkpoint_values(policy)
    validate_checkpoint_provenance(values, expected_run_id="integrity-run")

    tampered = deepcopy(values)
    tampered["items"][0]["text"] = "modified after digest"
    with pytest.raises(InputValidationError, match="input_digest"):
        validate_checkpoint_provenance(tampered, expected_run_id="integrity-run")


def test_checkpoint_provenance_rejects_mutated_policy_and_wrong_run(
    policy: PolicyConfig,
) -> None:
    values = checkpoint_values(policy)
    tampered = deepcopy(values)
    tampered["policy"]["pass_confidence_threshold"] = 0.01
    with pytest.raises(InputValidationError, match="policy_digest"):
        validate_checkpoint_provenance(tampered, expected_run_id="integrity-run")
    with pytest.raises(InputValidationError, match="run_id"):
        validate_checkpoint_provenance(values, expected_run_id="another-run")


def test_checkpoint_provenance_rejects_mutated_loop_budget(policy: PolicyConfig) -> None:
    values = checkpoint_values(policy)
    values["loop_config"]["max_revision_rounds"] = 3
    with pytest.raises(InputValidationError, match="loop_config_digest"):
        validate_checkpoint_provenance(values, expected_run_id="integrity-run")


def test_checkpoint_provenance_rejects_mutated_provider_config(policy: PolicyConfig) -> None:
    values = checkpoint_values(policy)
    values["provider_config"]["model"] = "silently-swapped-model"
    with pytest.raises(InputValidationError, match="provider_config_digest"):
        validate_checkpoint_provenance(values, expected_run_id="integrity-run")
