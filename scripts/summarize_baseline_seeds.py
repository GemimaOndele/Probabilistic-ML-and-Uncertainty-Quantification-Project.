"""Summarize deterministic SimpleCNN baseline runs for explicitly selected seeds.

The default remains (43, 44), matching the currently published workflow artifact.
Pass --seeds 42 43 44 once the historical seed-42 files are present to build the
three-seed report; missing files fail loudly and are never imputed.
"""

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
            f"Missing training history or official-test metrics for seed {seed}: "
            f"{history_path} / {metrics_path}"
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
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=(43, 44),
        help="training seeds to include (default: 43 44; use 42 43 44 for the final report)",
    )
    args = parser.parse_args()
    seeds = tuple(args.seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        parser.error("--seeds must contain distinct non-negative integers")

    rows = [load_run(args.results_dir, seed) for seed in seeds]
    if any(row["split_seed"] != 42 or not row["official_test_only"] for row in rows):
        raise ValueError("Runs do not follow the approved split/test protocol")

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
                "status": "not included: pass --seeds 42 43 44 after seed-42 history and metrics are present",
                "required_to_complete_three_seed_comparison": [
                    "aminata_train_fashion-mnist_seed42.json",
                    "aminata_test_fashion-mnist_seed42/metrics.json",
                ],
            }
        ),
        "interpretation": (
            f"The aggregate is computed only over the explicitly selected seeds {list(seeds)}. "
            "It must not be presented as a three-seed estimate unless seeds 42, 43 and 44 "
            "are all present and selected."
        ),
    }
    (out / f"summary_seeds_{seed_label}.json").write_text(
        json.dumps(report, indent=2) + "\\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
