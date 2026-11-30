"""Splits déterministes train / validation / calibration / test.

Helper local provisoire : la branche ``feature/data-baseline`` fournira les
chargeurs officiels ; ce module permet à la branche probabilistic-models
d'être exécutable de bout en bout de façon indépendante et reproductible.
Les indices sont sauvegardés pour garantir le même protocole à toutes les
méthodes (CNN classique, MC Dropout, Deep Ensembles).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms

STATS = {
    "fashion-mnist": {"mean": (0.2860,), "std": (0.3530,)},
    "cifar-10": {
        "mean": (0.4914, 0.4822, 0.4465),
        "std": (0.2470, 0.2435, 0.2616),
    },
}


def _torchvision_datasets(dataset: str, root: str) -> tuple[Dataset, Dataset]:
    if dataset not in STATS:
        raise ValueError(f"dataset inconnu : {dataset!r}")
    stats = STATS[dataset]
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(stats["mean"], stats["std"]),
        ]
    )
    cls = "FashionMNIST" if dataset == "fashion-mnist" else "CIFAR10"
    train_full = datasets.__dict__[cls](
        root=root, train=True, download=False, transform=transform
    )
    test = datasets.__dict__[cls](
        root=root, train=False, download=False, transform=transform
    )
    return train_full, test


def load_split_indices(path: str | Path) -> dict[str, np.ndarray]:
    """Relit un manifeste d'indices (provisoire ou officiel) et le valide."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    indices = manifest.get("indices")
    if not isinstance(indices, dict):
        raise ValueError("le manifeste doit contenir une cle 'indices'")
    required = ("train", "validation", "calibration")
    if any(name not in indices for name in required):
        raise ValueError("train, validation et calibration sont requis")
    splits = {name: np.asarray(indices[name], dtype=np.int64) for name in required}
    if any(a.ndim != 1 or len(a) == 0 for a in splits.values()):
        raise ValueError("les indices doivent être des vecteurs non vides")
    for left, right in (("train", "validation"), ("train", "calibration"), ("validation", "calibration")):
        if np.intersect1d(splits[left], splits[right]).size:
            raise ValueError(f"chevauchement d'indices entre {left} et {right}")
    return splits


def make_splits_from_indices(
    dataset: str, indices: dict[str, np.ndarray], root: str = "data/raw"
) -> dict[str, Dataset]:
    """Construit les splits à partir d'indices déjà figés."""
    train_full, test = _torchvision_datasets(dataset, root)
    return {
        "train": Subset(train_full, np.asarray(indices["train"], dtype=int).tolist()),
        "validation": Subset(train_full, np.asarray(indices["validation"], dtype=int).tolist()),
        "calibration": Subset(train_full, np.asarray(indices["calibration"], dtype=int).tolist()),
        "test": test,
    }


def make_splits(
    dataset: str,
    root: str = "data/raw",
    seed: int = 42,
    val_size: int = 5000,
    calib_size: int = 5000,
    indices_path: str | Path | None = None,
    load_indices: bool = False,
) -> dict[str, Dataset]:
    """Construit quatre splits disjoints à partir du split train officiel.

    Avec ``load_indices=True``, les indices du manifeste sont réutilisés tels
    quels : cela permet de brancher les splits officiels de ``data-baseline``
    sans recalculer les nôtres.
    """
    if dataset not in STATS:
        raise ValueError(f"dataset inconnu : {dataset!r}")
    if load_indices:
        if indices_path is None:
            raise ValueError("indices_path requis avec load_indices=True")
        return make_splits_from_indices(dataset, load_split_indices(indices_path), root)
    train_full, test = _torchvision_datasets(dataset, root)

    all_indices = np.arange(len(train_full))
    np.random.default_rng(seed).shuffle(all_indices)
    calibration = all_indices[:calib_size]
    validation = all_indices[calib_size : calib_size + val_size]
    train = all_indices[calib_size + val_size :]

    if indices_path is not None:
        path = Path(indices_path)
        if path.exists():
            existing = load_split_indices(path)
            if any(
                not np.array_equal(existing[name], values)
                for name, values in (
                    ("train", train),
                    ("validation", validation),
                    ("calibration", calibration),
                )
            ):
                raise ValueError(f"les indices calculés diffèrent du manifeste : {path}")
            return make_splits_from_indices(dataset, existing, root)
        path.parent.mkdir(parents=True, exist_ok=True)
        manifest: dict[str, Any] = {
            "dataset": dataset,
            "seed": seed,
            "sizes": {
                "train": len(train),
                "validation": len(validation),
                "calibration": len(calibration),
                "test": len(test),
            },
            "indices": {
                "train": train.tolist(),
                "validation": validation.tolist(),
                "calibration": calibration.tolist(),
            },
        }
        with path.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
            handle.write("\n")
    return {
        "train": Subset(train_full, train.tolist()),
        "validation": Subset(train_full, validation.tolist()),
        "calibration": Subset(train_full, calibration.tolist()),
        "test": test,
    }
