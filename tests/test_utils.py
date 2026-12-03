"""Tests des utilitaires (graine aléatoire)."""

import numpy as np
import torch

from src.utils import TRACKED_PACKAGES, describe_environment, set_seed, timestamp


def test_set_seed_is_reproducible():
    set_seed(42)
    first = (np.random.rand(3), torch.rand(3))
    set_seed(42)
    second = (np.random.rand(3), torch.rand(3))
    assert np.array_equal(first[0], second[0])
    assert torch.equal(first[1], second[1])


def test_timestamp_format():
    assert len(timestamp()) == len("20261203T154210Z")


def test_describe_environment_lists_all_packages():
    environment = describe_environment()
    assert {"python", "gpu", *TRACKED_PACKAGES} <= set(environment)
    assert "absent" not in environment.values()
