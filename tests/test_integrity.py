from __future__ import annotations

from copy import deepcopy

import pytest

from harness_demo.errors import InputValidationError
from harness_demo.integrity import (
    batch_digest,
    ensemble_config_digest,
    loop_config_digest,
    policy_digest,
    validate_checkpoint_provenance,
)
from harness_demo.models import SCHEMA_VERSION, BatchRequest, DataItem, LabelingPolicy, LoopConfig
from harness_demo.providers.mock import create_mock_ensemble


def checkpoint_values(policy: LabelingPolicy) -> dict[str, object]:
    request = BatchRequest(items=[DataItem(id="a", text="immutable AI input")])
    loop_config = LoopConfig(max_revision_rounds=1)
    ensemble = create_mock_ensemble().snapshot()
    return {
        "schema_version": SCHEMA_VERSION,
        "harness_version": "0.3.0",
        "run_id": "integrity-run",
        "input_digest": batch_digest(request),
        "policy": policy.model_dump(mode="json"),
        "policy_digest": policy_digest(policy),
        "ensemble_config": ensemble.model_dump(mode="json"),
        "ensemble_config_digest": ensemble_config_digest(ensemble),
        "loop_config": loop_config.model_dump(mode="json"),
        "loop_config_digest": loop_config_digest(loop_config),
        "items": [item.model_dump(mode="json") for item in request.items],
    }


def test_checkpoint_provenance_accepts_frozen_ensemble(policy: LabelingPolicy) -> None:
    values = checkpoint_values(policy)
    request, frozen_policy, loop, ensemble = validate_checkpoint_provenance(
        values, expected_run_id="integrity-run"
    )
    assert request.items[0].id == "a"
    assert frozen_policy.version == policy.version
    assert loop.max_revision_rounds == 1
    assert len(ensemble.labelers) == 4


@pytest.mark.parametrize(
    ("path", "value", "expected_error"),
    [
        (("items", 0, "text"), "modified", "input_digest"),
        (("policy", "judge_confidence_threshold"), 0.1, "policy_digest"),
        (("loop_config", "max_revision_rounds"), 3, "loop_config_digest"),
        (
            ("ensemble_config", "judge", "provider", "model"),
            "swapped-model",
            "ensemble_config_digest",
        ),
    ],
)
def test_checkpoint_provenance_rejects_mutated_snapshots(
    policy: LabelingPolicy,
    path: tuple[object, ...],
    value: object,
    expected_error: str,
) -> None:
    values = deepcopy(checkpoint_values(policy))
    node: object = values
    for part in path[:-1]:
        node = node[part]
    node[path[-1]] = value
    with pytest.raises(InputValidationError, match=expected_error):
        validate_checkpoint_provenance(values, expected_run_id="integrity-run")


def test_checkpoint_provenance_rejects_wrong_run(policy: LabelingPolicy) -> None:
    with pytest.raises(InputValidationError, match="run_id"):
        validate_checkpoint_provenance(checkpoint_values(policy), expected_run_id="another-run")
