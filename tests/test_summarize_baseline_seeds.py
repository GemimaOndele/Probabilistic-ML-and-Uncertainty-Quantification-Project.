"""Regression tests for the final baseline seed summary and provenance checks."""
import hashlib
import json
from pathlib import Path

import pytest

from scripts.summarize_baseline_seeds import load_run, main


def _write_run(
    root: Path,
    seed: int,
    *,
    history_seed=None,
    metric_seed=None,
    split_hash=None,
    newline="lf",
    test_n=10000,
    official_test_only=True,
    batch_size=128,
    indices=None,
):
    history = {
        "config": {
            "dataset": "fashion-mnist",
            "seed": seed if history_seed is None else history_seed,
            "split_seed": 42,
            "epochs": 10,
            "batch_size": batch_size,
            "lr": 0.001,
            "weight_decay": 0.0001,
            "dropout_p": 0.25,
        },
        "split_manifest_sha256": None,
        "epochs": [{"epoch": i} for i in range(1, 11)],
        "best_validation_accuracy": 0.91,
        "training_seconds": 10.0,
    }
    manifest = {
        "dataset": "fashion-mnist",
        "split_seed": 42,
        "fractions": {"train": 0.8, "validation": 0.1, "calibration": 0.1},
        "split_sizes": {"train": 8, "validation": 1, "calibration": 1},
        "indices": indices or {
            "train": [0, 1, 2, 3, 4, 5, 6, 7],
            "validation": [8],
            "calibration": [9],
        },
        "normalization": {"mean": [0.286], "std": [0.353]},
        "official_train_count": 10,
        "official_test_count": 10,
    }
    manifest_path = root / "splits" / f"seed{seed}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    if newline == "crlf":
        raw = raw.replace(b"\n", b"\r\n")
    manifest_path.write_bytes(raw)
    history["split_manifest_sha256"] = split_hash if split_hash is not None else hashlib.sha256(raw).hexdigest()
    metrics = {
        "dataset": "fashion-mnist",
        "seed": seed if metric_seed is None else metric_seed,
        "split_seed": 42,
        "official_test_only": official_test_only,
        "n": test_n,
        "accuracy": 0.915,
        "nll": 0.24,
        "inference_seconds": 2.0,
        "split_manifest": str(manifest_path),
    }
    history_path = root / f"aminata_train_fashion-mnist_seed{seed}.json"
    metrics_path = root / f"aminata_test_fashion-mnist_seed{seed}" / "metrics.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history), encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")


def test_load_run_accepts_matching_seed_and_protocol(tmp_path):
    _write_run(tmp_path, 43)
    row = load_run(tmp_path, 43)
    assert row["seed"] == 43
    assert row["test_examples"] == 10000
    assert row["canonical_split_fingerprint"]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"history_seed": 44}, "history config contains seed"),
        ({"metric_seed": 44}, "metrics dataset/seed mismatch"),
        ({"batch_size": 64}, "config batch_size"),
        ({"test_n": 9999}, "expected 10,000"),
        ({"official_test_only": False}, "do not certify"),
        ({"split_hash": "bad"}, "invalid split-manifest SHA-256"),
    ],
)
def test_load_run_rejects_mismatched_or_incomplete_evidence(tmp_path, kwargs, message):
    _write_run(tmp_path, 43, **kwargs)
    with pytest.raises(ValueError, match=message):
        load_run(tmp_path, 43)


def test_load_run_fails_when_original_seed_artifacts_are_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="seed 42"):
        load_run(tmp_path, 42)


def test_main_accepts_same_indices_when_raw_manifest_hashes_differ(tmp_path, monkeypatch):
    _write_run(tmp_path, 43, newline="lf")
    _write_run(tmp_path, 44, newline="crlf")
    monkeypatch.setattr("sys.argv", ["summarize_baseline_seeds", "--results-dir", str(tmp_path)])
    main()
    report = json.loads(
        (tmp_path / "final_comparison" / "summary_seeds_43_44.json").read_text()
    )
    assert report["canonical_split_fingerprint"]
    assert report["split_verification"] == "manifest_files_verified"


def test_main_rejects_different_split_indices(tmp_path, monkeypatch):
    _write_run(tmp_path, 43)
    _write_run(
        tmp_path,
        44,
        indices={
            "train": [0, 1, 2, 3, 4, 5, 6, 8],
            "validation": [7],
            "calibration": [9],
        },
    )
    monkeypatch.setattr("sys.argv", ["summarize_baseline_seeds", "--results-dir", str(tmp_path)])
    with pytest.raises(ValueError, match="same split indices"):
        main()


def test_main_writes_explicit_two_seed_summary(tmp_path, monkeypatch):
    _write_run(tmp_path, 43)
    _write_run(tmp_path, 44)
    monkeypatch.setattr("sys.argv", ["summarize_baseline_seeds", "--results-dir", str(tmp_path)])
    main()



def test_load_run_rejects_manifest_not_matching_recorded_hash(tmp_path):
    _write_run(tmp_path, 43, split_hash="a" * 64)
    with pytest.raises(ValueError, match="does not match training history"):
        load_run(tmp_path, 43)


def test_load_run_accepts_line_ending_equivalent_manifest(tmp_path):
    _write_run(tmp_path, 43, newline="lf")
    path = tmp_path / "splits" / "seed43.json"
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert load_run(tmp_path, 43)["canonical_split_fingerprint"]
