"""Archives de prédictions par seed et par split, compatibles avec #33 et #35.

Une archive contient exactement une représentation de prédiction :
``probs`` ``[N, K]`` (méthode déterministe) ou ``mc_probs`` ``[T, N, K]``
(MC Dropout). Les identifiants et les labels sont globaux et stables sur
tous les seeds et toutes les méthodes, afin que l'évaluation appariée de
``experiment.batch`` puisse vérifier qu'aucune image n'est réutilisée entre
calibration et test. Les métadonnées (ordre des classes, checkpoint, seed,
chronométrage, provenance) sont écrites dans un JSON séparé.

Les archives produites ici restent **exploratoires** tant que les splits et
checkpoints officiels de ``feature/data-baseline`` (#5–#11) ne sont pas
validés : le statut est explicite dans chaque métadonnée.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SCHEMA_VERSION = 1
CANONICAL_DATASETS = {"fashion-mnist": "Fashion-MNIST", "cifar-10": "CIFAR-10"}
SPLITS = ("train", "validation", "calibration", "test")
METHODS = ("deterministic", "mc_dropout")


def canonical_dataset(dataset: str) -> str:
    """Nom canonique attendu par le contrat commun (#33)."""
    if dataset in CANONICAL_DATASETS.values():
        return dataset
    if dataset in CANONICAL_DATASETS:
        return CANONICAL_DATASETS[dataset]
    raise ValueError(f"dataset inconnu : {dataset!r}")


def sha256_file(path: str | Path) -> str:
    """Empreinte SHA-256 d'un fichier, calculée par blocs."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_sample_ids(dataset: str, split: str, indices: Iterable[int]) -> np.ndarray:
    """Identifiants stables et discriminants entre splits.

    ``indices`` sont les indices globaux dans le jeu de données : indices du
    pool d'entraînement pour train/validation/calibration, indices du test
    officiel pour test. Le préfixe inclut le split, ce qui rend un overlap
    calibration/test impossible même si un index se répète par erreur.
    """
    dataset = canonical_dataset(dataset)
    if split not in SPLITS:
        raise ValueError(f"split inconnu : {split!r}")
    ids = np.array(
        [f"{dataset}:{split}:{int(index):06d}" for index in indices], dtype=str
    )
    if len(ids) != len(set(ids.tolist())):
        raise ValueError("les identifiants doivent être uniques dans un split")
    if np.any(np.char.str_len(ids) == 0):
        raise ValueError("les identifiants ne peuvent pas être vides")
    return ids


def _check_distribution(values: np.ndarray, name: str, n: int, k: int) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.kind not in "fi":
        raise ValueError(f"{name} doit être numérique")
    if not np.isfinite(array).all() or np.any((array < 0) | (array > 1)):
        raise ValueError(f"{name} contient des probabilités invalides")
    if not np.allclose(array.sum(axis=-1), 1.0, atol=1e-6, rtol=0):
        raise ValueError(f"les probabilités de {name} doivent sommer à 1")
    if array.shape[-1] != k:
        raise ValueError(f"{name} a {array.shape[-1]} classes au lieu de {k}")
    return array


def write_archive(
    path: str | Path,
    *,
    labels: np.ndarray,
    sample_ids: np.ndarray,
    probs: np.ndarray | None = None,
    mc_probs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Écrit une archive exclusive et validée (jamais d'écrasement silencieux)."""
    if (probs is None) == (mc_probs is None):
        raise ValueError("fournir exactement une représentation : probs ou mc_probs")
    ids = np.asarray(sample_ids)
    if ids.ndim != 1 or ids.dtype.kind not in "US":
        raise ValueError("sample_ids doit être un vecteur de chaînes")
    n = len(ids)
    if n == 0 or len(np.unique(ids)) != n:
        raise ValueError("sample_ids doit être non vide et unique")
    y = np.asarray(labels)
    if y.ndim != 1 or y.shape[0] != n or y.dtype.kind not in "iu":
        raise ValueError("labels doit être un vecteur d'entiers [N]")

    if probs is not None:
        p = _check_distribution(probs, "probs", n, 1 if probs.ndim == 1 else probs.shape[-1])
        if p.ndim != 2 or p.shape[0] != n:
            raise ValueError("probs doit avoir la forme [N, K]")
        representation = {"probs": p.astype(np.float32)}
        passes = 1
        k = p.shape[1]
    else:
        p = np.asarray(mc_probs)
        if p.ndim != 3 or p.shape[0] < 1 or p.shape[1] != n:
            raise ValueError("mc_probs doit avoir la forme [T, N, K]")
        k = p.shape[2]
        p = _check_distribution(p, "mc_probs", n, k)
        representation = {"mc_probs": p.astype(np.float32)}
        passes = p.shape[0]
    if np.any(y < 0) or np.any(y >= k):
        raise ValueError("labels hors de l'intervalle [0, K)")

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as handle:
        np.savez_compressed(
            handle, sample_ids=ids, labels=y.astype(np.int64), **representation
        )
    return {
        "path": str(destination),
        "sha256": sha256_file(destination),
        "keys": sorted(("sample_ids", "labels", *representation.keys())),
        "examples": n,
        "classes": k,
        "passes": passes,
    }


def write_json_exclusive(path: str | Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Écrit un JSON avec création exclusive, pour ne jamais écraser un résultat."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return {"path": str(destination), "sha256": sha256_file(destination)}


def build_metadata(
    *,
    dataset: str,
    method: str,
    split: str,
    training_seed: int,
    split_seed: int,
    checkpoint_id: str,
    class_names: list[str],
    num_examples: int,
    num_passes: int,
    timing: dict[str, Any],
    environment: dict[str, Any],
    split_indices_sha256: str | None = None,
    data_manifest_sha256: str | None = None,
    git_commit: str | None = None,
    status: str = "exploratory_pending_dataset_validation_issue_5_11",
) -> dict[str, Any]:
    """Métadonnées d'une exécution : identité du split, classes et coût."""
    if method not in METHODS:
        raise ValueError(f"method inconnue : {method!r}")
    if split not in SPLITS:
        raise ValueError(f"split inconnu : {split!r}")
    if num_passes != (1 if method == "deterministic" else num_passes) or num_passes < 1:
        raise ValueError("nombre de passes incohérent avec la méthode")
    if not class_names or len(set(class_names)) != len(class_names):
        raise ValueError("ordre des classes absent ou ambigu")
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "dataset": canonical_dataset(dataset),
        "dataset_id": dataset,
        "split": split,
        "split_seed": int(split_seed),
        "training_seed": int(training_seed),
        "method": method,
        "checkpoint_id": checkpoint_id,
        "class_names": list(class_names),
        "num_classes": len(class_names),
        "num_examples": int(num_examples),
        "num_passes": int(num_passes),
        "timing_seconds": timing,
        "environment": environment,
        "provenance": {
            "split_indices_sha256": split_indices_sha256,
            "data_manifest_sha256": data_manifest_sha256,
            "git_commit": git_commit,
            "source": "provisional_splits_from_feature/probabilistic-models",
            "note": "Splits et checkpoints locaux, non validés par #5–#11 ; chiffres exploratoires.",
        },
    }


def build_manifest(
    runs: list[dict[str, str]],
    *,
    dataset: str,
    split_seed: int,
    status: str = "exploratory_pending_dataset_validation_issue_5_11",
) -> dict[str, Any]:
    """Manifeste ``experiment.batch`` : une paire calibration/test par run."""
    if not runs:
        raise ValueError("aucune exécution déclarée")
    keys = [(run["training_seed"], run["method"]) for run in runs]
    if len(set(keys)) != len(keys):
        raise ValueError("seeds et méthodes dupliqués dans le manifeste")
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "dataset": canonical_dataset(dataset),
        "split_seed": int(split_seed),
        "runs": runs,
        "note": "Identité des archives vérifiée par experiment.batch ; dataset et checkpoints encore à valider (#5–#11).",
    }


def load_existing_pair(
    prefix: str | Path,
    *,
    dataset: str,
    method: str,
    split: str,
    training_seed: int,
    num_passes: int,
    class_names: list[str],
    sample_ids: np.ndarray,
) -> dict[str, Any] | None:
    """Relit une paire archive + métadonnées déjà écrite, sans l'écraser.

    Utilisé pour reprendre un export interrompu : la paire est vérifiée contre
    l'export demandé (dataset, méthode, split, seed, classes, passes et
    identifiants d'exemples) avant d'être réutilisée. Une paire incomplète est
    refusée plutôt que complétée silencieusement.
    """
    archive_path = Path(f"{prefix}.npz")
    metadata_path = Path(f"{prefix}-metadata.json")
    if not archive_path.exists() and not metadata_path.exists():
        return None
    if not archive_path.exists() or not metadata_path.exists():
        raise FileExistsError(
            f"export incomplet pour {prefix} : supprimer la paire partielle avant de reprendre"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = {
        "dataset": canonical_dataset(dataset),
        "method": method,
        "split": split,
        "training_seed": training_seed,
        "num_passes": num_passes,
        "class_names": class_names,
        "num_examples": len(sample_ids),
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"{metadata_path} : {key} ne correspond pas à l'export demandé")
    with np.load(archive_path, allow_pickle=False) as archive:
        if archive["sample_ids"].tolist() != sample_ids.tolist():
            raise ValueError(f"{archive_path} : identifiants d'exemples différents")
    return {
        "archive": {"path": str(archive_path), "sha256": sha256_file(archive_path)},
        "timing": metadata["timing_seconds"],
    }


def collect_results(
    out_dir: str | Path, dataset: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reconstitue manifeste et chronométrage depuis les paires écrites."""
    directory = Path(out_dir)
    canonical = canonical_dataset(dataset)
    runs: list[dict[str, Any]] = []
    timing: dict[str, Any] = {}
    for metadata_path in sorted(directory.glob("seed-*-calibration-metadata.json")):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("dataset") != canonical:
            raise ValueError(f"dataset incohérent dans {metadata_path}")
        seed = metadata["training_seed"]
        method = metadata["method"]
        archives: dict[str, Path] = {}
        for split in ("calibration", "test"):
            archive_path = directory / f"seed-{seed}-{method}-{split}.npz"
            split_metadata_path = directory / f"seed-{seed}-{method}-{split}-metadata.json"
            if not archive_path.exists() or not split_metadata_path.exists():
                raise FileExistsError(
                    f"paire incomplète : seed {seed}, {method}, {split}"
                )
            archives[split] = archive_path
            split_metadata = json.loads(
                split_metadata_path.read_text(encoding="utf-8")
            )
            timing.setdefault(str(seed), {}).setdefault(split, {})[
                method
            ] = split_metadata["timing_seconds"]
        runs.append(
            {
                "training_seed": seed,
                "method": method,
                # experiment.batch résout les chemins depuis le dossier du manifeste.
                "calibration": archives["calibration"].name,
                "test": archives["test"].name,
                "metadata": metadata_path.name,
                "sha256": {
                    split: sha256_file(archives[split])
                    for split in ("calibration", "test")
                },
            }
        )
    runs.sort(key=lambda run: (run["training_seed"], METHODS.index(run["method"])))
    return runs, timing
