"""Summarize deterministic SimpleCNN baseline runs without fabricating seed 42."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def load_run(results: Path, seed: int) -> dict:
    history_path = results / f"aminata_train_fashion-mnist_seed{seed}.json"
    metrics_path = results / f"aminata_test_fashion-mnist_seed{seed}" / "metrics.json"
    if not history_path.exists() or not metrics_path.exists():
        raise FileNotFoundError(
            f"Missing training history or official-test metrics for seed {seed}"
        )
    history = json.loads(history_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return {
        "seed": seed,
        "best_validation_accuracy": history["best_validation_accuracy"],
        "training_seconds": history["training_seconds"],
        "test_accuracy": metrics["accuracy"],
        "test_nll": metrics["nll"],
        "inference_seconds": metrics["inference_seconds"],
        "test_examples": metrics["n"],
        "split_seed": metrics["split_seed"],
        "official_test_only": metrics["official_test_only"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    rows = [load_run(args.results_dir, seed) for seed in (43, 44)]
    if any(row["split_seed"] != 42 or not row["official_test_only"] for row in rows):
        raise ValueError("Runs do not follow the approved split/test protocol")

    out = args.results_dir / "final_comparison"
    out.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with (out / "seeds_43_44.csv").open("w", newline="", encoding="utf-8") as handle:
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
        "training_seeds_evaluated": [43, 44],
        "training_protocol": {
            "epochs": 10,
            "batch_size": 128,
            "optimizer": "Adam",
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "dropout_p": 0.25,
        },
        "per_seed": rows,
        "aggregate_seeds_43_44": aggregate,
        "seed_42": {
            "status": "not included: the existing checkpoint/history/metrics were not available in this repository or uploaded archive",
            "required_to_complete_three_seed_comparison": [
                "baseline_aminata_fashion-mnist_seed42.pt",
                "aminata_train_fashion-mnist_seed42.json",
                "aminata_test_fashion-mnist_seed42/metrics.json",
            ],
        },
        "interpretation": (
            "The aggregate is computed only over seeds 43 and 44. It must not be "
            "presented as a three-seed mean/std until seed 42 artifacts are added."
        ),
    }
    (out / "summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
