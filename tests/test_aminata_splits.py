import numpy as np
import pytest
from src.data.aminata_dataset import stratified_split_indices, validate_split_indices


def test_stratified_split_is_disjoint_and_complete():
    labels = np.repeat(np.arange(10), 100)
    splits = stratified_split_indices(labels, seed=42)
    assert {k: len(v) for k, v in splits.items()} == {
        "train": 800, "validation": 100, "calibration": 100
    }
    validate_split_indices(splits, len(labels))
    for split in splits.values():
        assert set(np.unique(labels[split])) == set(range(10))


def test_split_reproducible():
    labels = np.repeat(np.arange(3), 50)
    a = stratified_split_indices(labels, seed=42)
    b = stratified_split_indices(labels, seed=42)
    for k in a: np.testing.assert_array_equal(a[k], b[k])


def test_split_rejects_bad_fraction():
    with pytest.raises(ValueError):
        stratified_split_indices(np.arange(20), fractions=(0.8, 0.1, 0.2))


def test_split_rejects_overlap():
    with pytest.raises(ValueError):
        validate_split_indices({
            "train": np.array([0, 1]),
            "validation": np.array([1, 2]),
            "calibration": np.array([3, 4]),
        }, 5)
