"""Évalue un Deep Ensembles avec dropout, à budget de calcul égal au MC Dropout.

Mission GitHub : #17 — [P2] Implémentation et comparaison des Deep Ensembles.
Chaque membre (seed indépendante, split identique) fournit ``T`` passes MC ;
la décomposition utiliser les ``M × T`` passes au total, exactement comme le
MC Dropout simple avec ``T=30``. L'information mutuelle des deux méthodes est
ainsi estimée par le même estimateur et peut être comparée directement.

Exemple (3 membres × 10 passes = 30 passes, comme MC Dropout T=30) :
    python scripts/run_ensembles.py --mc-samples 10 --indices data/splits/fashion-mnist-split-seed42.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.archives import canonical_dataset, sha256_file
from src.data.splits import make_splits, split_manifest_sha256
from src.data.checkpoint_compat import checkpoint_split_protocol
from src.models.cnn import build_model
from src.uncertainty.decomposition import decompose_uncertainty
from src.uncertainty.mc_dropout import predict_mc, warmup_callable
from src.utils import TIMING_SCOPE, seed_everything, time_inference, write_json


def load_member(path: str, device: torch.device) -> tuple[torch.nn.Module, dict]:
    torch.serialization.add_safe_globals([type(torch.__version__)])
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    protocol = checkpoint_split_protocol(checkpoint)
    dataset = canonical_dataset(config["dataset"]).lower()
    model = build_model(dataset, dropout_p=config["dropout_p"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, {**config, "dataset": dataset, "_split_protocol": protocol}


def mc_summary_matches(
    summary: dict,
    *,
    dataset: str,
    split: str,
    num_examples: int,
    total_passes: int,
    split_seed: int,
    val_size: int,
    calib_size: int,
    split_indices_sha256: str | None,
    checkpoint_ids: dict[int, str],
) -> bool:
    checkpoint_seed = summary.get("checkpoint_seed")
    return (
        type(checkpoint_seed) is int
        and checkpoint_seed in checkpoint_ids
        and summary.get("dataset") == dataset
        and summary.get("split") == split
        and summary.get("num_examples") == num_examples
        and summary.get("num_samples_T") == total_passes
        and summary.get("split_seed") == split_seed
        and summary.get("val_size") == val_size
        and summary.get("calib_size") == calib_size
        and summary.get("split_indices_sha256") == split_indices_sha256
        and summary.get("checkpoint_id") == checkpoint_ids[checkpoint_seed]
    )


def main(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    members, configs, training_seconds, checkpoint_hashes = [], [], [], []
    for path in args.checkpoints:
        model, config = load_member(path, device)
        members.append(model)
        configs.append(config)
        checkpoint_hashes.append(
            f"{Path(path).stem}@sha256:{sha256_file(path)[:16]}"
        )
        checkpoint_path = Path(path)
        results_dir = checkpoint_path.parent.parent
        history_candidates = (
            results_dir / (
                checkpoint_path.stem.replace("baseline_aminata_", "aminata_train_") + ".json"
            ),
            results_dir / (
                checkpoint_path.stem.replace("baseline_", "train_baseline_") + ".json"
            ),
        )
        history_path = next((candidate for candidate in history_candidates if candidate.exists()), None)
        if history_path is not None:
            history = json.loads(history_path.read_text(encoding="utf-8"))
            elapsed = history.get("train_seconds", history.get("training_seconds"))
            if elapsed is not None:
                training_seconds.append(float(elapsed))

    seeds = [config["seed"] for config in configs]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Les seeds des membres doivent être distinctes : {seeds}")
    datasets = {config["dataset"] for config in configs}
    if len(datasets) != 1:
        raise ValueError(f"Les membres n'utilisent pas le même dataset : {datasets}")
    protocols = [config["_split_protocol"] for config in configs]
    if args.indices and any(protocol["exploratory"] for protocol in protocols):
        raise ValueError("un checkpoint exploratoire ne peut pas être associé au manifeste officiel")
    protocol_keys = {
        (p["split_seed"], p["val_size"], p["calib_size"], p["manifest_sha256"])
        for p in protocols
    }
    if len(protocol_keys) != 1:
        raise ValueError("Les membres ne partagent pas le même protocole de split")
    base_protocol = protocols[0]
    split_seed = base_protocol["split_seed"]
    manifest_hashes = {protocol["manifest_sha256"] for protocol in protocols}
    if len(manifest_hashes) != 1:
        raise ValueError("Les membres ne référencent pas le même manifeste de splits")
    if next(iter(manifest_hashes)) is not None and not args.indices:
        raise ValueError("fournir --indices pour réutiliser le manifeste des checkpoints")
    base_config = configs[0]
    split_indices_sha256 = (
        split_manifest_sha256(args.indices) if args.indices else None
    )
    splits = make_splits(
        base_config["dataset"],
        root=args.root,
        seed=split_seed,
        val_size=base_protocol["val_size"],
        calib_size=base_protocol["calib_size"],
        indices_path=args.indices,
        load_indices=bool(args.indices),
        expected_indices_sha256=base_protocol["manifest_sha256"],
    )
    if any(
        len(splits["validation"]) != base_protocol["val_size"]
        or len(splits["calibration"]) != base_protocol["calib_size"]
        for config in configs
    ):
        raise ValueError("les tailles des splits ne correspondent pas aux checkpoints")
    dataset = splits[args.split]
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    images = torch.cat([batch_images for batch_images, _ in loader], dim=0).to(device)
    labels = np.concatenate([batch_labels.numpy() for _, batch_labels in loader])

    def warmup_all() -> None:
        for member in members:
            warmup_callable(member, images, device)()

    member_probs, timing = time_inference(
        lambda: [
            predict_mc(
                model,
                images,
                num_samples=args.mc_samples,
                batch_size=args.batch_size,
                device=device,
            )
            for model in members
        ],
        device=device,
        examples=len(labels),
        stochastic_passes=len(members) * args.mc_samples,
        batch_size=args.batch_size,
        warmup=warmup_all,
        seed=args.seed,
    )
    inference_seconds = timing["seconds"]

    probs_all = np.stack(member_probs)  # [M, T, N, K]
    decomposition = decompose_uncertainty(probs_all)
    p_mean = decomposition["probs_mean"]
    predicted = decomposition["predicted_labels"]
    correct = predicted == labels
    mutual_information = decomposition["mutual_information"]
    total_passes = decomposition["total_passes"]

    result = {
        "method": "deep_ensemble_mc_dropout",
        "dataset": base_config["dataset"],
        "split": args.split,
        "split_seed": split_seed,
        "split_indices_sha256": split_indices_sha256,
        "num_examples": int(len(labels)),
        "num_members": len(members),
        "member_seeds": seeds,
        "checkpoint_ids": {
            str(seed): checkpoint_id
            for seed, checkpoint_id in zip(seeds, checkpoint_hashes)
        },
        "mc_samples_per_member": args.mc_samples,
        "total_stochastic_passes": total_passes,
        "device": str(device),
        "accuracy": float(correct.mean()),
        "nll": float(
            -np.log(np.clip(p_mean[np.arange(len(labels)), labels], 1e-12, 1.0)).mean()
        ),
        "mean_predictive_entropy": float(decomposition["predictive_entropy"].mean()),
        "mean_expected_entropy": float(decomposition["expected_entropy"].mean()),
        "mean_mutual_information": float(mutual_information.mean()),
        "mean_mi_correct": float(mutual_information[correct].mean()),
        "mean_mi_incorrect": float(mutual_information[~correct].mean()),
        "mean_between_member_mi": float(decomposition["between_member_mi"].mean()),
        "training_seconds_per_member": training_seconds,
        "training_seconds_total": float(sum(training_seconds)),
        "inference_seconds_ensemble": inference_seconds,
        "timing_scope": TIMING_SCOPE,
        "timing_seconds": {"deep_ensemble": timing},
        "archive_status": "diagnostic_only: use scripts/export_predictions.py for paired calibrated/test archives",
    }

    mc_path = Path(args.mc_summary)
    if mc_path.exists():
        mc = json.loads(mc_path.read_text(encoding="utf-8"))
        comparable = mc_summary_matches(
            mc,
            dataset=base_config["dataset"],
            split=args.split,
            num_examples=len(labels),
            total_passes=total_passes,
            split_seed=split_seed,
            val_size=base_protocol["val_size"],
            calib_size=base_protocol["calib_size"],
            split_indices_sha256=split_indices_sha256,
            checkpoint_ids=dict(zip(seeds, checkpoint_hashes)),
        )
        if comparable:
            result["comparaison_mc_dropout"] = {
                "budget_egal_passes": True,
                "mc_total_passes": mc["num_samples_T"],
                "accuracy_mc": mc["accuracy_mc"],
                "nll_mc": mc["nll_mc"],
                "mean_mutual_information_mc": mc["mean_mutual_information"],
                "inference_seconds_mc": mc["inference_seconds_mc"],
            }
        else:
            result["comparaison_mc_dropout"] = {
                "status": "skipped_incompatible_summary",
                "reason": "le résumé MC doit utiliser le même manifeste, seed de checkpoint et budget de passes",
            }

    write_json(args.output, result)
    if args.probs:
        Path(args.probs).parent.mkdir(parents=True, exist_ok=True)
        # Clé canonique attendue par #33/#35 : toutes les passes stochastiques,
        # y compris celles des membres, dans un seul tableau [M*T, N, K].
        np.savez_compressed(
            args.probs, mc_probs=probs_all.reshape(-1, *probs_all.shape[2:]), labels=labels
        )
    if args.member_probs:
        Path(args.member_probs).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.member_probs, probs_mc_per_member=probs_all, labels=labels
        )
    print(
        f"Deep Ensemble M={len(members)} x T={args.mc_samples} "
        f"({total_passes} passes) | accuracy={result['accuracy']:.4f} "
        f"| NLL={result['nll']:.4f} | MI={result['mean_mutual_information']:.5f} "
        f"| train={result['training_seconds_total']:.1f}s "
        f"| inference={inference_seconds:.1f}s"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=[
            "results/checkpoints/baseline_fashion-mnist_seed42.pt",
            "results/checkpoints/baseline_fashion-mnist_seed43.pt",
            "results/checkpoints/baseline_fashion-mnist_seed44.pt",
        ],
    )
    parser.add_argument("--root", default="data/raw")
    parser.add_argument(
        "--indices",
        default=None,
        help="manifeste officiel de splits ; obligatoire si les checkpoints le référencent",
    )
    parser.add_argument("--split", default="test", choices=["test", "calibration", "validation"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--mc-samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="results/deep_ensembles_fashion-mnist.json")
    parser.add_argument(
        "--probs", default="results/probs_ensemble_fashion-mnist_test.npz"
    )
    parser.add_argument(
        "--member-probs",
        default="results/probs_ensemble_membres_fashion-mnist_test.npz",
        help="diagnostic [M,T,N,K] séparé, non consommable par l'évaluateur commun",
    )
    parser.add_argument(
        "--mc-summary",
        default="results/mc_dropout_fashion-mnist_seed42_test_official.json",
        help="résumé MC à comparer uniquement s'il a le même protocole",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
