"""Final test evaluation for Aminata's deterministic CNN baseline.

Run only after dataset, splits, checkpoint and hyperparameters are frozen.
Uses the official test set once; do not use these results for model selection.
"""
from __future__ import annotations
import argparse, csv, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from src.data.aminata_dataset import DATASET_INFO, build_datasets
from src.models.cnn import build_model

@torch.no_grad()
def evaluate(model, loader, device, n_classes, class_names):
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    loss_sum = 0.0; correct = 0; total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += criterion(logits, y).item()
        pred = logits.argmax(1)
        correct += (pred == y).sum().item(); total += y.numel()
        flat = (y.cpu().numpy() * n_classes + pred.cpu().numpy())
        confusion += np.bincount(flat, minlength=n_classes*n_classes).reshape(n_classes, n_classes)
    per_class = {}
    for i, name in enumerate(class_names):
        denom = int(confusion[i].sum())
        per_class[name] = float(confusion[i, i] / denom) if denom else None
    return {"accuracy": correct / total, "nll": loss_sum / total, "n": total,
            "confusion_matrix": confusion, "per_class_accuracy": per_class}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=DATASET_INFO, default="fashion-mnist")
    p.add_argument("--root", default="data/raw")
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--manifest", default=None)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    manifest_path = args.manifest or f"results/splits/aminata_{args.dataset}_80-10-10_seed{args.split_seed}.json"
    splits, manifest = build_datasets(args.dataset, args.root, args.split_seed, manifest_path=manifest_path)
    checkpoint_path = Path(args.checkpoint or f"results/checkpoints/baseline_aminata_{args.dataset}_seed{args.seed}.pt")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    if cfg.get("dataset") != args.dataset or cfg.get("seed") != args.seed:
        raise ValueError("checkpoint dataset/seed does not match requested evaluation")
    if cfg.get("split_seed") != args.split_seed:
        raise ValueError("checkpoint split seed differs from the evaluation split")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.dataset, dropout_p=float(cfg["dropout_p"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    loader = DataLoader(splits["test"], batch_size=args.batch_size, shuffle=False, num_workers=0)
    start = time.perf_counter()
    result = evaluate(model, loader, device, len(DATASET_INFO[args.dataset]["class_names"]), DATASET_INFO[args.dataset]["class_names"])
    result["inference_seconds"] = time.perf_counter() - start
    result["dataset"] = args.dataset; result["seed"] = args.seed; result["split_seed"] = args.split_seed
    result["checkpoint"] = str(checkpoint_path); result["official_test_only"] = True
    result["class_names"] = DATASET_INFO[args.dataset]["class_names"]
    result["split_manifest"] = str(manifest_path)
    out = Path(args.out or f"results/aminata_test_{args.dataset}_seed{args.seed}")
    out.mkdir(parents=True, exist_ok=False)
    cm = result.pop("confusion_matrix")
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    np.savetxt(out / "confusion_matrix.csv", cm, delimiter=",", fmt="%d")
    names = DATASET_INFO[args.dataset]["class_names"]
    with (out / "per_class_accuracy.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(["class", "accuracy"])
        writer.writerows(result["per_class_accuracy"].items())
    fig, ax = plt.subplots(figsize=(8, 7)); im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix — {args.dataset} (test)")
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=160); plt.close(fig)
    print(json.dumps(result, indent=2)); print(f"Outputs: {out.resolve()}")

if __name__ == "__main__":
    main()
