"""Train the deterministic CNN baseline on Aminata's approved data splits.

Requires src.models.cnn.build_model from the project's model branch (#34).
The model returns logits [batch, classes], as required by the shared contract.
"""
from __future__ import annotations
import argparse, copy, json, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from src.data.aminata_dataset import DATASET_INFO, build_datasets, manifest_sha256
from src.models.cnn import build_model


def seed_all(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_sum = 0.0; correct = 0; total = 0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += criterion(logits, y).item()
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return {"loss": loss_sum / total, "accuracy": correct / total, "n": total}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=DATASET_INFO, default="fashion-mnist")
    p.add_argument("--root", default="data/raw")
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout-p", type=float, default=0.25)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--manifest", default=None, help="manifeste de split ; par défaut dataset_splitseed.json")
    p.add_argument("--out", default=None)
    p.add_argument("--history", default=None)
    args = p.parse_args()

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest_path = args.manifest or f"results/splits/aminata_{args.dataset}_80-10-10_seed{args.split_seed}.json"
    datasets_by_split, manifest = build_datasets(
        args.dataset, args.root, args.split_seed, manifest_path=manifest_path
    )
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        datasets_by_split["train"], batch_size=args.batch_size, shuffle=True,
        generator=g, num_workers=args.num_workers, pin_memory=device.type == "cuda"
    )
    val_loader = DataLoader(
        datasets_by_split["validation"], batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda"
    )

    model = build_model(args.dataset, dropout_p=args.dropout_p).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    history = {"config": vars(args), "device": str(device), "torch_version": torch.__version__,
               "split_manifest_sha256": manifest_sha256(manifest_path), "epochs": []}
    best_acc = -1.0; best_state = None; start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train(); loss_total = 0.0; correct = 0; n = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward(); optimizer.step()
            loss_total += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item(); n += y.size(0)
        train_metrics = {"loss": loss_total / n, "accuracy": correct / n, "n": n}
        val_metrics = evaluate(model, val_loader, device)
        history["epochs"].append({"epoch": epoch, "train": train_metrics, "validation": val_metrics})
        print(f"Epoch {epoch:02d}/{args.epochs} train_acc={train_metrics['accuracy']:.4f} "
              f"val_acc={val_metrics['accuracy']:.4f} val_loss={val_metrics['loss']:.4f}")
        if val_metrics["accuracy"] > best_acc:
            best_acc = val_metrics["accuracy"]
            best_state = copy.deepcopy(model.state_dict())

    history["best_validation_accuracy"] = best_acc
    history["training_seconds"] = time.perf_counter() - start
    out = Path(args.out or f"results/checkpoints/baseline_aminata_{args.dataset}_seed{args.seed}.pt")
    hist_path = Path(args.history or f"results/aminata_train_{args.dataset}_seed{args.seed}.json")
    out.parent.mkdir(parents=True, exist_ok=True); hist_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": best_state,
        "config": vars(args),
        "dataset_metadata": {
            "dataset": args.dataset, "class_names": DATASET_INFO[args.dataset]["class_names"],
            "normalization": manifest["normalization"], "split_manifest_sha256": history["split_manifest_sha256"],
            "split_sizes": manifest["split_sizes"],
        },
        "best_validation_accuracy": best_acc,
    }
    torch.save(checkpoint, out)
    hist_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(f"Saved checkpoint: {out}"); print(f"Saved history: {hist_path}")
    print(f"Training time: {history['training_seconds']:.1f}s")

if __name__ == "__main__":
    main()
