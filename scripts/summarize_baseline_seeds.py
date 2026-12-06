"""Summarize deterministic SimpleCNN baseline runs for explicitly selected seeds.

The default remains (43, 44), matching the published workflow artifact.
Pass --seeds 42 43 44 only after the original seed-42 history and official-test
metrics have been supplied. Missing or protocol-incompatible files fail loudly.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


EXPECTED_CONFIG = {
    "dataset": "fashion-mnist",
    "split_seed": 42,
    "epochs": 10,
    "batch_size": 128,
    "lr": 0.001,
    "weight_decay": 0.0001,
    "dropout_p": 0.25,
}


def _require_finite(data: dict, keys: tuple[str, ...], source: str) -> None:
    for key in keys:
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{source}: {key} must be a finite number")


def _manifest_fingerprint(results: Path, metrics: dict, seed: int, recorded_sha256: str) -> str | None:
    """Bind the actual manifest to the training history, then hash its semantic contents."""
    reference = metrics.get("split_manifest")
    if not isinstance(reference, str) or not reference:
        return None

    path = Path(reference)
    candidates = (
        [path]
        if path.is_absolute()
        else [path, results / path.name, results / "splits" / path.name]
    )
    manifest_path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if manifest_path is None:
        return None

    raw = manifest_path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    accepted_hashes = {hashlib.sha256(data).hexdigest() for data in
                       (raw, lf, lf.replace(b"\n", b"\r\n"))}
    if recorded_sha256.lower() not in accepted_hashes:
        raise ValueError(f"seed {seed}: split manifest SHA-256 does not match training history")
    manifest = json.loads(raw.decode("utf-8"))
    if manifest.get("dataset") != "fashion-mnist" or manifest.get("split_seed") != 42:
        raise ValueError(f"seed {seed}: split manifest dataset/seed mismatch")
    required = ("fractions", "split_sizes", "indices", "normalization",
                "official_train_count", "official_test_count")
    if any(key not in manifest for key in required) or not isinstance(manifest["indices"], dict):
        raise ValueError(f"seed {seed}: split manifest is incomplete")

    canonical_fields = ("dataset", "split_seed", "fractions", "split_sizes", "indices",
                        "normalization", "official_train_count", "official_test_count")
    canonical = {key: manifest.get(key) for key in canonical_fields}
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_run(results: Path, seed: int) -> dict:
    history_path = results / f"aminata_train_fashion-mnist_seed{seed}.json"
    metrics_path = results / f"aminata_test_fashion-mnist_seed{seed}" / "metrics.json"
    if not history_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError(
            f"Missing training history or official-test metrics for seed {seed}: "
            f"{history_path} / {metrics_path}"
        )

    history = json.loads(history_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    config = history.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"seed {seed}: history is missing its training config")
    if config.get("seed") != seed:
        raise ValueError(f"seed {seed}: history config contains seed {config.get('seed')!r}")
    for key, expected in EXPECTED_CONFIG.items():
        if config.get(key) != expected:
            raise ValueError(
                f"seed {seed}: config {key}={config.get(key)!r}, expected {expected!r}"
            )

    if metrics.get("dataset") != "fashion-mnist" or metrics.get("seed") != seed:
        raise ValueError(f"seed {seed}: official-test metrics dataset/seed mismatch")
    if metrics.get("split_seed") != 42 or metrics.get("official_test_only") is not True:
        raise ValueError(f"seed {seed}: metrics do not certify the approved split and official test set")
    if metrics.get("n") != 10000:
        raise ValueError(f"seed {seed}: expected 10,000 official test examples, got {metrics.get('n')!r}")

    manifest_hash = history.get("split_manifest_sha256")
    if (
        not isinstance(manifest_hash, str)
        or len(manifest_hash) != 64
        or any(char not in "0123456789abcdef" for char in manifest_hash.lower())
    ):
        raise ValueError(f"seed {seed}: missing or invalid split-manifest SHA-256")

    epochs = history.get("epochs")
    if not isinstance(epochs, list) or len(epochs) != EXPECTED_CONFIG["epochs"]:
        raise ValueError(f"seed {seed}: expected {EXPECTED_CONFIG['epochs']} recorded epochs")
    _require_finite(history, ("best_validation_accuracy", "training_seconds"), f"seed {seed} history")
    _require_finite(metrics, ("accuracy", "nll", "inference_seconds"), f"seed {seed} metrics")

    return {
        "seed": seed,
        "best_validation_accuracy": history["best_validation_accuracy"],
        "training_seconds": history["training_seconds"],
        "test_accuracy": metrics["accuracy"],
        "test_nll": metrics["nll"],
        "inference_seconds": metrics["inference_seconds"],
        "test_examples": metrics["n"],
        "split_seed": metrics["split_seed"],
        "split_manifest_sha256": manifest_hash,
        "canonical_split_fingerprint": _manifest_fingerprint(results, metrics, seed, manifest_hash),
        "official_test_only": metrics["official_test_only"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=(43, 44),
        help="training seeds (default: 43 44; use 42 43 44 only when original seed-42 files exist)",
    )
    args = parser.parse_args()
    seeds = tuple(args.seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        parser.error("--seeds must contain distinct non-negative integers")

    rows = [load_run(args.results_dir, seed) for seed in seeds]
    fingerprints = {row["canonical_split_fingerprint"] for row in rows}
    raw_hashes = {row["split_manifest_sha256"] for row in rows}
    if len(fingerprints) == 1 and None not in fingerprints:
        pass
    elif len(fingerprints) == 1 and None in fingerprints and len(raw_hashes) == 1:
        pass  # Metadata-only comparison: actual manifest files were unavailable.
    else:
        raise ValueError(
            "Runs do not prove use of the same split indices: provide each run's "
            "split manifest (semantic comparison ignores LF/CRLF differences)"
        )

    out = args.results_dir / "final_comparison"
    out.mkdir(parents=True, exist_ok=True)
    seed_label = "_".join(str(seed) for seed in seeds)
    fields = list(rows[0])
    with (out / f"seeds_{seed_label}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    aggregate = {}
    for key in (
        "best_validation_accuracy",
        "training_seconds",
        "test_accuracy",
        "test_nll",
        "inference_seconds",
    ):
        values = [float(row[key]) for row in rows]
        aggregate[key] = {
            "mean": statistics.mean(values),
            "population_std": statistics.pstdev(values),
        }

    report = {
        "dataset": "fashion-mnist",
        "architecture": "SimpleCNN",
        "split_seed": 42,
        "split_manifest_sha256_by_seed": {
            str(row["seed"]): row["split_manifest_sha256"] for row in rows
        },
        "canonical_split_fingerprint": rows[0]["canonical_split_fingerprint"],
        "split_verification": ("manifest_files_verified" if rows[0]["canonical_split_fingerprint"] is not None
                               else "history_hashes_only_manifest_files_unavailable"),
        "training_seeds_evaluated": list(seeds),
        "training_protocol": {
            "epochs": 10,
            "batch_size": 128,
            "optimizer": "Adam",
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "dropout_p": 0.25,
        },
        "per_seed": rows,
        f"aggregate_seeds_{seed_label}": aggregate,
        "seed_42": (
            {"status": "included in aggregate"}
            if 42 in seeds
            else {
                "status": "not included: pass --seeds 42 43 44 after the original seed-42 history and official-test metrics are present",
                "required_to_complete_three_seed_comparison": [
                    "aminata_train_fashion-mnist_seed42.json",
                    "aminata_test_fashion-mnist_seed42/metrics.json",
                ],
            }
        ),
        "interpretation": (
            f"The aggregate uses only the explicitly selected seeds {list(seeds)}. "
            "It is not a three-seed estimate unless seeds 42, 43 and 44 are all present and selected."
        ),
    }
    (out / f"summary_seeds_{seed_label}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
