"""Tests de compatibilité des métadonnées checkpoint Elias / Aminata."""
import pytest

from src.data.checkpoint_compat import checkpoint_split_protocol


def test_reads_aminata_checkpoint_metadata():
    checkpoint = {
        "config": {"dataset": "fashion-mnist", "seed": 42, "split_seed": 42},
        "dataset_metadata": {
            "split_sizes": {"train": 48000, "validation": 6000, "calibration": 6000},
            "split_manifest_sha256": "a" * 64,
        },
    }
    assert checkpoint_split_protocol(checkpoint) == {
        "split_seed": 42, "val_size": 6000, "calib_size": 6000,
        "manifest_sha256": "a" * 64, "exploratory": False,
    }


def test_reads_legacy_probabilistic_checkpoint_metadata():
    checkpoint = {
        "config": {
            "seed": 43, "split_seed": 42, "val_size": 6000, "calib_size": 6000,
            "split_indices_sha256": "b" * 64,
            "split_indices_source": "official_manifest",
        }
    }
    assert checkpoint_split_protocol(checkpoint)["manifest_sha256"] == "b" * 64


def test_rejects_conflicting_manifest_hashes():
    checkpoint = {
        "config": {"seed": 42, "split_seed": 42, "val_size": 6000, "calib_size": 6000,
                   "split_indices_sha256": "a" * 64},
        "dataset_metadata": {"split_sizes": {"validation": 6000, "calibration": 6000},
                             "split_manifest_sha256": "b" * 64},
    }
    with pytest.raises(ValueError, match="incohérentes"):
        checkpoint_split_protocol(checkpoint)


def test_rejects_missing_split_sizes():
    with pytest.raises(ValueError, match="validation"):
        checkpoint_split_protocol({"config": {"seed": 42, "split_seed": 42}})
