"""Exporte des archives calibration/test par seed pour la recette commune.

Produit, pour chaque seed d'entraînement et chaque méthode (déterministe,
MC Dropout), une paire d'archives NPZ et leurs métadonnées JSON, puis un
manifeste consommable par ``python -m experiment.batch`` (PR #33) et par
``python -m src.evaluation.evaluate`` (PR #35). Les identifiants sont stables,
globaux et disjoints entre calibration et test ; l'ordre des classes et
l'empreinte des indices sont enregistrés.

Sans ``--indices``, les splits générés par défaut (48 000/6 000/6 000) sont
exploratoires et non stratifiés. Pour les expériences officielles, fournir
le manifeste stratifié validé ; le reste de la chaîne le réutilise tel quel.

Exemple :
    python scripts/export_predictions.py --mc-passes 30
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.data.archives import (
    METHODS,
    build_manifest,
    build_metadata,
    canonical_dataset,
    collect_results,
    load_existing_pair,
    sha256_file,
    stable_sample_ids,
    write_archive,
    write_json_exclusive,
)
from src.data.splits import load_split_indices, make_splits
from src.data.checkpoint_compat import checkpoint_split_protocol
from src.models.cnn import build_model
from src.uncertainty.mc_dropout import (
    predict_deterministic,
    predict_mc,
    warmup_callable,
)
from src.utils import seed_everything, time_inference


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Charge un checkpoint #14 sans objets Python arbitraires."""
    torch.serialization.add_safe_globals([type(torch.__version__)])
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "config" not in checkpoint:
        raise ValueError(f"checkpoint invalide : {path}")
    return checkpoint


def assemble(
    subset: torch.utils.data.Dataset, batch_size: int, device: torch.device
) -> tuple[torch.Tensor, np.ndarray]:
    """Assemble les images hors du chronomètre, dans l'ordre du split."""
    loader = torch.utils.data.DataLoader(subset, batch_size=batch_size, shuffle=False)
    images, labels = [], []
    for batch_images, batch_labels in loader:
        images.append(batch_images)
        labels.append(batch_labels.numpy())
    # Le transfert vers le device est fait ici, hors du chronomètre.
    return torch.cat(images, dim=0).to(device), np.concatenate(labels, axis=0)


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment(device: torch.device) -> dict[str, Any]:
    import platform

    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": str(device),
        "cuda_version": torch.version.cuda,
    }


def class_names_from_manifest(dataset: str, path: str | Path) -> list[str]:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    entry = manifest.get(canonical_dataset(dataset).lower())
    names = entry.get("classes") if isinstance(entry, dict) else None
    if not isinstance(names, list) or not names:
        raise ValueError(f"ordre des classes absent du manifeste : {path}")
    return names


def main(args: argparse.Namespace) -> None:
    dataset = args.dataset
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.resume:
        raise FileExistsError(
            f"le dossier de sortie n'est pas vide : {out_dir} "
            "(choisir un nouveau --out-dir ou reprendre avec --resume)"
        )

    checkpoints = []
    for seed in args.seeds:
        checkpoint_path = Path(args.checkpoint_template.format(dataset=dataset, seed=seed))
        checkpoint = load_checkpoint(checkpoint_path)
        config = checkpoint["config"]
        protocol = checkpoint_split_protocol(checkpoint)
        checkpoint_dataset = config.get("dataset")
        if (
            not isinstance(checkpoint_dataset, str)
            or canonical_dataset(checkpoint_dataset).lower() != dataset
        ):
            raise ValueError(f"dataset du checkpoint incompatible : {checkpoint_path}")
        if config.get("seed") != seed:
            raise ValueError(f"seed d'entraînement incompatible : {checkpoint_path}")
        if protocol["split_seed"] != args.split_seed:
            raise ValueError(f"seed de split incompatible : {checkpoint_path}")
        if args.indices and protocol["exploratory"]:
            raise ValueError(
                f"checkpoint exploratoire incompatible avec le manifeste officiel : {checkpoint_path}"
            )
        checkpoints.append((seed, checkpoint_path, checkpoint, protocol))

    protocols = [protocol for _, _, _, protocol in checkpoints]
    protocol_keys = {
        (p["split_seed"], p["val_size"], p["calib_size"], p["manifest_sha256"])
        for p in protocols
    }
    if len(protocol_keys) != 1:
        raise ValueError("les checkpoints ne partagent pas le même protocole de split")
    base_protocol = protocols[0]
    checkpoint_hashes = [protocol["manifest_sha256"] for protocol in protocols]
    recorded_hashes = {value for value in checkpoint_hashes if value is not None}
    if recorded_hashes and (
        len(recorded_hashes) != 1 or any(value is None for value in checkpoint_hashes)
    ):
        raise ValueError("les checkpoints ne référencent pas tous le même manifeste")
    expected_hash = next(iter(recorded_hashes), None)
    indices_path = Path(args.indices) if args.indices else Path(
        args.indices_default.format(dataset=dataset, seed=args.split_seed)
    )
    if expected_hash is not None and not args.indices:
        raise ValueError("fournir --indices pour réutiliser le manifeste des checkpoints")
    splits = make_splits(
        dataset,
        root=args.root,
        seed=args.split_seed,
        val_size=base_protocol["val_size"],
        calib_size=base_protocol["calib_size"],
        indices_path=indices_path,
        load_indices=bool(args.indices),
        expected_indices_sha256=expected_hash,
    )
    split_indices = load_split_indices(indices_path)
    indices_sha = sha256_file(indices_path)
    for _, checkpoint_path, checkpoint, protocol in checkpoints:
        if (
            protocol["val_size"] != len(splits["validation"])
            or protocol["calib_size"] != len(splits["calibration"])
        ):
            raise ValueError(f"tailles de splits du checkpoint incompatibles : {checkpoint_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    names = class_names_from_manifest(dataset, args.data_manifest)
    data_sha = sha256_file(args.data_manifest)
    env = environment(device)
    commit = git_commit()

    for seed, checkpoint_path, checkpoint, protocol in checkpoints:
        config = checkpoint["config"]
        checkpoint_id = f"{checkpoint_path.stem}@sha256:{sha256_file(checkpoint_path)[:16]}"
        model = build_model(dataset, dropout_p=config["dropout_p"]).to(device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        created = False

        for split in ("calibration", "test"):
            subset = splits[split]
            if args.limit is not None:
                subset = torch.utils.data.Subset(
                    subset, list(range(min(args.limit, len(subset))))
                )
            images, labels = assemble(subset, args.batch_size, device)
            source_indices = (
                split_indices[split] if split != "test" else np.arange(len(splits["test"]))
            )
            source_indices = source_indices[: len(labels)]
            ids = stable_sample_ids(dataset, split, source_indices)

            existing = {
                method: (
                    load_existing_pair(
                        out_dir / f"seed-{seed}-{method}-{split}",
                        dataset=dataset,
                        method=method,
                        split=split,
                        training_seed=seed,
                        num_passes=1 if method == "deterministic" else args.mc_passes,
                        class_names=names,
                        sample_ids=ids,
                    )
                    if args.resume
                    else None
                )
                for method in METHODS
            }

            deterministic = det_timing = None
            if existing["deterministic"] is None:
                deterministic, det_timing = time_inference(
                    lambda: predict_deterministic(
                        model, images, args.batch_size, device, len(names)
                    ),
                    device=device,
                    examples=len(labels),
                    stochastic_passes=1,
                    batch_size=args.batch_size,
                    warmup=warmup_callable(model, images, device, stochastic=False),
                    seed=seed,
                )
            mc = mc_timing = None
            if existing["mc_dropout"] is None:
                mc, mc_timing = time_inference(
                    lambda: predict_mc(
                        model,
                        images,
                        args.mc_passes,
                        args.batch_size,
                        device,
                        len(names),
                    ),
                    device=device,
                    examples=len(labels),
                    stochastic_passes=args.mc_passes,
                    batch_size=args.batch_size,
                    warmup=warmup_callable(model, images, device),
                    seed=seed,
                )

            for method, values, passes, timing in (
                ("deterministic", deterministic, 1, det_timing),
                ("mc_dropout", mc, args.mc_passes, mc_timing),
            ):
                if existing[method] is not None:
                    continue
                prefix = out_dir / f"seed-{seed}-{method}-{split}"
                representation = (
                    {"probs": values} if method == "deterministic" else {"mc_probs": values}
                )
                write_archive(
                    f"{prefix}.npz", labels=labels, sample_ids=ids, **representation
                )
                metadata = build_metadata(
                    dataset=dataset,
                    method=method,
                    split=split,
                    training_seed=seed,
                    split_seed=args.split_seed,
                    checkpoint_id=checkpoint_id,
                    class_names=names,
                    num_examples=len(labels),
                    num_passes=passes,
                    timing=timing,
                    environment=env,
                    split_indices_sha256=indices_sha,
                    data_manifest_sha256=data_sha,
                    git_commit=commit,
                    status=args.status,
                )
                write_json_exclusive(f"{prefix}-metadata.json", metadata)
                created = True

        print(
            f"seed {seed} : {checkpoint_path.name} "
            f"{'exporté' if created else 'déjà présent et vérifié'} (calibration + test)"
        )

    runs, timing_rows = collect_results(out_dir, dataset)
    manifest = build_manifest(
        runs, dataset=dataset, split_seed=args.split_seed, status=args.status
    )
    for derived in ("manifest.json", "timing.json"):
        if args.resume and (out_dir / derived).exists():
            (out_dir / derived).unlink()
    write_json_exclusive(out_dir / "manifest.json", manifest)
    write_json_exclusive(out_dir / "timing.json", timing_rows)
    print(f"manifeste : {out_dir / 'manifest.json'} ({len(runs)} runs)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="fashion-mnist", choices=("fashion-mnist", "cifar-10"))
    parser.add_argument("--root", default="data/raw")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--val-size", type=int, default=6000)
    parser.add_argument("--calib-size", type=int, default=6000)
    parser.add_argument("--mc-passes", type=int, default=30)
    parser.add_argument(
        "--status",
        default="exploratory_pending_dataset_validation_issue_5_11",
        help="provenance status recorded in every archive and the export manifest",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--limit", type=int, default=None, help="taille max par split (démo/tests)")
    parser.add_argument("--indices", default=None, help="manifeste d'indices officiel (#5–#11)")
    parser.add_argument(
        "--indices-default",
        default="results/splits/{dataset}_split{seed}.json",
        help="modèle de nom du manifeste provisoire",
    )
    parser.add_argument(
        "--checkpoint-template",
        default="results/checkpoints/baseline_{dataset}_seed{seed}.pt",
    )
    parser.add_argument("--data-manifest", default="results/data_manifest.json")
    parser.add_argument("--out-dir", default="results/predictions/fashion-mnist-run")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="compléter un export interrompu : vérifie et réutilise les paires existantes, sans écraser",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
