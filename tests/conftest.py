from __future__ import annotations

from pathlib import Path

import pytest

from harness_demo.models import LabelingPolicy
from harness_demo.policy import load_policy


@pytest.fixture
def policy() -> LabelingPolicy:
    return load_policy(Path("config/policy.json"))
