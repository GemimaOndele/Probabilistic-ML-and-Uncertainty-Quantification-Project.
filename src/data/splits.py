"""Splits train / validation / calibration / test depuis un manifeste partagé."""

from __future__ import annotations

import hashlib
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


def _read_split_manifest(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("le manifeste doit être un objet JSON")
    indices = manifest.get("indices")
    if not isinstance(indices, dict):
        raise ValueError("le manifeste doit contenir une cle 'indices'")
    required = ("train", "validation", "calibration")
    if any(name not in indices for name in required):
        raise ValueError("train, validation et calibration sont requis")
    names = (*required, "test") if "test" in indices else required
    splits = {}
    for name in names:
        values = indices[name]
        if not isinstance(values, list) or any(type(value) is not int for value in values):
            raise ValueError(f"les indices de {name} doivent être des entiers")
        splits[name] = np.asarray(values, dtype=np.int64)
    if any(a.ndim != 1 or len(a) == 0 for a in splits.values()):
        raise ValueError("les indices doivent être des vecteurs non vides")
    if any(np.any(values < 0) for values in splits.values()):
        raise ValueError("les indices ne peuvent pas être négatifs")
    for left, right in (
        ("train", "validation"),
        ("train", "calibration"),
        ("validation", "calibration"),
    ):
        if np.intersect1d(splits[left], splits[right]).size:
            raise ValueError(f"chevauchement d'indices entre {left} et {right}")
    if any(len(np.unique(splits[name])) != len(splits[name]) for name in names):
        raise ValueError("les indices d'un split ne peuvent pas être dupliqués")
    return manifest, splits


def load_split_indices(path: str | Path) -> dict[str, np.ndarray]:
    """Relit un manifeste d'indices (provisoire ou officiel) et le valide."""
    return _read_split_manifest(path)[1]


def split_manifest_sha256(path: str | Path) -> str:
    """Retourne l'empreinte du manifeste utilisé pour une expérience."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _validate_manifest(
    manifest: dict[str, Any],
    dataset: str,
    seed: int,
    indices: dict[str, np.ndarray],
    test_size: int,
) -> None:
    manifest_dataset = manifest.get("dataset")
    if (
        not isinstance(manifest_dataset, str)
        or manifest_dataset.casefold() != dataset.casefold()
    ):
        raise ValueError(f"dataset incompatible dans le manifeste : {manifest_dataset!r}")
    manifest_seed = manifest.get("seed", manifest.get("split_seed"))
    if type(manifest_seed) is not int or manifest_seed != seed:
        raise ValueError(f"seed de split incompatible dans le manifeste : {manifest_seed!r}")
    if (
        "seed" in manifest
        and "split_seed" in manifest
        and manifest["seed"] != manifest["split_seed"]
    ):
        raise ValueError("seed et split_seed du manifeste sont incohérents")

    if dataset == "fashion-mnist":
        expected = {
            "train": 48000,
            "validation": 6000,
            "calibration": 6000,
            "test": 10000,
        }
        actual = {name: len(indices[name]) for name in ("train", "validation", "calibration")}
        actual["test"] = test_size
        if actual != expected:
            raise ValueError(
                f"Fashion-MNIST exige les tailles de splits {expected}, reçu {actual}"
            )
        if "test" in indices and not np.array_equal(indices["test"], np.arange(test_size)):
            raise ValueError("le test doit conserver l'ordre officiel")
    if "sizes" in manifest:
        sizes = {name: len(indices[name]) for name in ("train", "validation", "calibration")}
        sizes["test"] = test_size
        if manifest["sizes"] != sizes:
            raise ValueError("les tailles déclarées ne correspondent pas aux splits")


def _validate_indices_against_data(
    dataset: str,
    indices: dict[str, np.ndarray],
    train_full: Dataset,
    test: Dataset,
) -> None:
    train_ids = np.concatenate(
        [indices[name] for name in ("train", "validation", "calibration")]
    )
    if (
        len(train_ids) != len(train_full)
        or not np.array_equal(np.sort(train_ids), np.arange(len(train_full)))
    ):
        raise ValueError("les splits doivent partitionner tout le jeu d'entraînement")
    if np.any(train_ids >= len(train_full)):
        raise ValueError("un indice dépasse la taille du jeu d'entraînement")
    if "test" in indices and not np.array_equal(indices["test"], np.arange(len(test))):
        raise ValueError("le manifeste doit conserver le test officiel dans son ordre")

    if dataset == "fashion-mnist":
        train_targets = np.asarray(train_full.targets)
        test_targets = np.asarray(test.targets)
        if train_targets.shape != (60000,) or test_targets.shape != (10000,):
            raise ValueError("tailles de cibles Fashion-MNIST invalides")
        if (
            train_targets.dtype.kind not in "iu"
            or test_targets.dtype.kind not in "iu"
            or np.any((train_targets < 0) | (train_targets >= 10))
            or np.any((test_targets < 0) | (test_targets >= 10))
        ):
            raise ValueError("labels Fashion-MNIST invalides")
        for name, expected_per_class in (
            ("train", 4800),
            ("validation", 600),
            ("calibration", 600),
        ):
            counts = np.bincount(
                train_targets[indices[name]].astype(np.int64), minlength=10
            )
            if not np.array_equal(counts, np.full(10, expected_per_class)):
                raise ValueError(f"le split {name} n'est pas stratifié")
        test_counts = np.bincount(test_targets.astype(np.int64), minlength=10)
        if not np.array_equal(test_counts, np.full(10, 1000)):
            raise ValueError("le test Fashion-MNIST officiel a une distribution invalide")


def _subsets(
    train_full: Dataset, test: Dataset, indices: dict[str, np.ndarray]
) -> dict[str, Dataset]:
    return {
        "train": Subset(train_full, indices["train"].tolist()),
        "validation": Subset(train_full, indices["validation"].tolist()),
        "calibration": Subset(train_full, indices["calibration"].tolist()),
        "test": test,
    }


def make_splits_from_indices(
    dataset: str, indices: dict[str, np.ndarray], root: str = "data/raw"
) -> dict[str, Dataset]:
    """Construit les splits à partir d'indices déjà figés."""
    train_full, test = _torchvision_datasets(dataset, root)
    _validate_indices_against_data(dataset, indices, train_full, test)
    return _subsets(train_full, test, indices)


def make_splits(
    dataset: str,
    root: str = "data/raw",
    seed: int = 42,
    val_size: int = 5000,
    calib_size: int = 5000,
    indices_path: str | Path | None = None,
    load_indices: bool = False,
    expected_indices_sha256: str | None = None,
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
        manifest, indices = _read_split_manifest(indices_path)
        train_full, test = _torchvision_datasets(dataset, root)
        _validate_manifest(
            manifest,
            dataset,
            seed,
            indices,
            test_size=len(test),
        )
        manifest_sha256 = split_manifest_sha256(indices_path)
        if (
            expected_indices_sha256 is not None
            and manifest_sha256 != expected_indices_sha256
        ):
            raise ValueError("l'empreinte du manifeste ne correspond pas au checkpoint")
        _validate_indices_against_data(dataset, indices, train_full, test)
        return _subsets(train_full, test, indices)
    if expected_indices_sha256 is not None:
        raise ValueError("un manifeste --indices explicite est requis par ce checkpoint")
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
