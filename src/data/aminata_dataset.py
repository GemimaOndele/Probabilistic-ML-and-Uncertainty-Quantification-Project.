"""Aminata's reproducible dataset/split utilities for project issue #5–#7.

Returns ordinary (image, label) pairs so it remains compatible with the project's
CNN/MC-Dropout scripts. Stable sample IDs are stored in the split manifest.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms

DATASET_INFO = {
    "fashion-mnist": {
        "class_name": "FashionMNIST",
        "channels": 1,
        "image_size": 28,
        "mean": (0.2860,),
        "std": (0.3530,),
        "class_names": [
            "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
            "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
        ],
        "official_train": 60000,
        "official_test": 10000,
        "source": "Zalando Research / torchvision FashionMNIST",
        "license_note": "The dataset is commonly distributed under MIT; verify the exact dataset-card/license used in the submitted version.",
    },
    "cifar-10": {
        "class_name": "CIFAR10",
        "channels": 3,
        "image_size": 32,
        "mean": (0.4914, 0.4822, 0.4465),
        "std": (0.2470, 0.2435, 0.2616),
        "class_names": [
            "airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck",
        ],
        "official_train": 50000,
        "official_test": 10000,
        "source": "CIFAR-10 / torchvision CIFAR10",
        "license_note": "Check the original CIFAR-10 terms before final submission.",
    },
}

SPLIT_NAMES = ("train", "validation", "calibration")


def stratified_split_indices(
    labels: Sequence[int] | np.ndarray,
    seed: int = 42,
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> dict[str, np.ndarray]:
    """Create reproducible class-stratified train/val/calibration indices.

    Fractions must sum to 1.0. Remainder samples are assigned deterministically
    so the three splits cover each source index exactly once.
    """
    y = np.asarray(labels)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("labels must be a non-empty 1-D array")
    if len(fractions) != 3 or any(f <= 0 for f in fractions):
        raise ValueError("three positive split fractions are required")
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("split fractions must sum to 1")

    rng = np.random.default_rng(seed)
    buckets = {name: [] for name in SPLIT_NAMES}
    for cls in np.unique(y):
        class_idx = np.flatnonzero(y == cls)
        rng.shuffle(class_idx)
        n = len(class_idx)
        n_train = int(round(n * fractions[0]))
        n_val = int(round(n * fractions[1]))
        # Assign any rounding remainder to calibration, preserving total count.
        n_cal = n - n_train - n_val
        if n_cal <= 0:
            raise ValueError(f"class {cls!r} too small for requested split")
        buckets["train"].extend(class_idx[:n_train].tolist())
        buckets["validation"].extend(class_idx[n_train:n_train+n_val].tolist())
        buckets["calibration"].extend(class_idx[n_train+n_val:].tolist())

    result = {}
    for name, idx in buckets.items():
        arr = np.asarray(idx, dtype=np.int64)
        rng.shuffle(arr)
        result[name] = arr
    validate_split_indices(result, len(y))
    return result


def validate_split_indices(
    indices: dict[str, np.ndarray], n_samples: int | None = None
) -> None:
    if set(indices) != set(SPLIT_NAMES):
        raise ValueError(f"expected exactly {SPLIT_NAMES}")
    arrays = [np.asarray(indices[k]) for k in SPLIT_NAMES]
    if any(a.ndim != 1 for a in arrays):
        raise ValueError("split indices must be one-dimensional")
    if any(a.size == 0 for a in arrays):
        raise ValueError("splits must not be empty")
    joined = np.concatenate(arrays)
    if len(np.unique(joined)) != len(joined):
        raise ValueError("overlap detected between splits")
    if n_samples is not None:
        if np.any(joined < 0) or np.any(joined >= n_samples):
            raise ValueError("index outside source dataset")
        if len(joined) != n_samples:
            raise ValueError("splits do not cover the full training pool")


def _targets(dataset) -> np.ndarray:
    values = getattr(dataset, "targets", None)
    if values is None:
        raise ValueError("torchvision dataset has no .targets attribute")
    if hasattr(values, "cpu"):
        values = values.cpu().numpy()
    return np.asarray(values, dtype=np.int64)


def build_datasets(
    dataset_name: str,
    root: str | Path = "data/raw",
    seed: int = 42,
    download: bool = True,
    manifest_path: str | Path | None = None,
):
    """Build train/validation/calibration/test datasets and save split manifest."""
    if dataset_name not in DATASET_INFO:
        raise ValueError(f"unsupported dataset: {dataset_name}")
    info = DATASET_INFO[dataset_name]
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    # Train transforms are intentionally identical to evaluation transforms:
    # this baseline uses no augmentation, so MC Dropout sees the same inputs.
    norm = transforms.Normalize(info["mean"], info["std"])
    transform = transforms.Compose([transforms.ToTensor(), norm])
    cls = getattr(datasets, info["class_name"])
    official_train = cls(root=str(root), train=True, download=download, transform=transform)
    official_test = cls(root=str(root), train=False, download=download, transform=transform)

    y = _targets(official_train)
    indices = stratified_split_indices(y, seed=seed)
    validate_split_indices(indices, len(official_train))

    manifest = {
        "schema_version": 1,
        "dataset": dataset_name,
        "source": info["source"],
        "split_seed": seed,
        "split_method": "class-stratified 80/10/10 of official training pool",
        "fractions": {"train": 0.8, "validation": 0.1, "calibration": 0.1},
        "official_train_count": len(official_train),
        "official_test_count": len(official_test),
        "class_names": info["class_names"],
        "normalization": {"mean": list(info["mean"]), "std": list(info["std"])},
        "split_sizes": {k: int(len(v)) for k, v in indices.items()},
        "class_distribution": {
            k: {str(c): int(np.sum(y[v] == c)) for c in range(len(info["class_names"]))}
            for k, v in indices.items()
        },
        "sample_ids": {
            k: [f"{dataset_name}:train:{int(i):05d}" for i in v]
            for k, v in indices.items()
        },
        "indices": {k: v.tolist() for k, v in indices.items()},
        "test_sample_ids": [
            f"{dataset_name}:test:{i:05d}" for i in range(len(official_test))
        ],
        "license_note": info["license_note"],
        "warning": "Dataset selection and split manifest must be approved by the team before final scientific runs.",
    }
    if manifest_path is None:
        manifest_path = Path(f"results/splits/aminata_{dataset_name}_80-10-10_seed{seed}.json")
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    # Never overwrite an existing split manifest silently.
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("dataset") != dataset_name or existing.get("split_seed") != seed:
            raise FileExistsError(
                f"{manifest_path} already exists with different dataset/seed; choose another path"
            )
        if existing.get("indices") != manifest["indices"]:
            raise ValueError("existing split manifest differs from deterministic split")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "train": Subset(official_train, indices["train"].tolist()),
        "validation": Subset(official_train, indices["validation"].tolist()),
        "calibration": Subset(official_train, indices["calibration"].tolist()),
        "test": official_test,
    }, manifest


def manifest_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
