"""EDA for the approved dataset. Downloads data through torchvision."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from src.data.aminata_dataset import DATASET_INFO, build_datasets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=DATASET_INFO, default="fashion-mnist")
    p.add_argument("--root", default="data/raw")
    p.add_argument("--output", default="results/aminata_eda")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    splits, manifest = build_datasets(args.dataset, args.root, args.seed)
    info = DATASET_INFO[args.dataset]

    counts = manifest["class_distribution"]
    names = info["class_names"]
    train_counts = [counts["train"][str(i)] for i in range(len(names))]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(names, train_counts)
    ax.set_title(f"{args.dataset}: training class distribution")
    ax.set_ylabel("Number of images"); ax.tick_params(axis="x", rotation=35)
    fig.tight_layout(); fig.savefig(out / "class_distribution.png", dpi=160); plt.close(fig)

    # Display unnormalized images: inverse normalization only for visualization.
    dataset = splits["train"].dataset
    indices = splits["train"].indices
    chosen = np.random.default_rng(args.seed).choice(indices, size=min(20, len(indices)), replace=False)
    mean = np.asarray(info["mean"]).reshape(-1, 1, 1)
    std = np.asarray(info["std"]).reshape(-1, 1, 1)
    fig, axes = plt.subplots(4, 5, figsize=(10, 8))
    for ax, idx in zip(axes.flat, chosen):
        x, y = dataset[int(idx)]
        image = x.numpy() * std + mean
        image = np.clip(image, 0, 1)
        if image.shape[0] == 1: image = image[0]
        else: image = np.transpose(image, (1, 2, 0))
        ax.imshow(image, cmap="gray" if image.ndim == 2 else None)
        ax.set_title(names[int(y)], fontsize=8); ax.axis("off")
    for ax in axes.flat[len(chosen):]: ax.axis("off")
    fig.suptitle(f"{args.dataset}: sample images (train)")
    fig.tight_layout(); fig.savefig(out / "sample_images.png", dpi=160); plt.close(fig)

    report = {
        "dataset": args.dataset,
        "shape": [info["channels"], info["image_size"], info["image_size"]],
        "num_classes": len(names),
        "class_names": names,
        "split_sizes": manifest["split_sizes"],
        "class_distribution": counts,
        "normalization": manifest["normalization"],
        "split_seed": args.seed,
        "official_test_preserved": True,
    }
    (out / "eda_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Figures and summary saved to: {out.resolve()}")

if __name__ == "__main__":
    main()
