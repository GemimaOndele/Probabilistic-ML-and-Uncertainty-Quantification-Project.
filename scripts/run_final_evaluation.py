"""Évaluation scientifique finale des trois checkpoints SimpleCNN (issues #19 à #23).

À partir des checkpoints ``baseline_aminata_<dataset>_seed{42,43,44}.pt`` et du
manifeste de split validé (80/10/10, seed de split 42), le script :

1. calcule les prédictions déterministes et MC Dropout (T passes, 30 par défaut)
   sur la validation, la calibration, le test officiel et un jeu OOD (MNIST) ;
2. écrit les archives ``.npz`` au format de ``src.evaluation.evaluate`` et les
   évalue avec ``evaluate.run`` : Temperature Scaling ajusté sur la
   **validation**, prédiction conforme (LAC, APS) ajustée sur la **calibration**
   (split indépendant, jamais vu à l'entraînement ni à la sélection), test sur
   le test officiel, détection OOD sur MNIST ;
3. évalue un Deep Ensemble M=3 formé des trois checkpoints déterministes ;
4. mesure la robustesse aux 7 perturbations x 5 sévérités de
   ``src.evaluation.shift`` sur un sous-ensemble stratifié fixe du test ;
5. mesure les coûts (paramètres, temps d'entraînement des historiques, temps
   d'inférence par image) ;
6. agrège les seeds (moyenne et écart-type échantillonnal) et écrit tableaux
   CSV/Markdown, ``summary.json`` et figures.

Dépendances : ``src.models.cnn.build_model`` (SimpleCNN, PR #34/#36) et
``src.data.aminata_dataset`` (PR #36). Exemple ::

    python scripts/run_final_evaluation.py --campaign originaux-onedrive \
        --checkpoint-dir originaux/checkpoints \
        --manifest originaux/splits/aminata_fashion-mnist_80-10-10_seed42.json \
        --history-dir originaux/historiques --mc-passes 30 \
        --out results/final/evaluation-originaux \
        --predictions-dir results/predictions/originaux-onedrive

``--campaign`` est obligatoire ; ``--out`` et ``--predictions-dir`` doivent être neufs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
import json
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.evaluation import evaluate as ev
from src.evaluation.cost import benchmark_inference, count_parameters
from src.evaluation.metrics import uncertainty_decomposition
from src.evaluation.shift import PERTURBATIONS, SEVERITIES, perturb
from src.evaluation.metrics import evaluate_mc
from src.data.aminata_dataset import DATASET_INFO
from src.models.cnn import build_model, mc_dropout_mode

METHODS = ("deterministic", "mc_dropout")
KEY_METRICS = ("accuracy", "nll", "brier", "ece", "mce", "mean_predictive_entropy",
               "mean_mutual_information", "mean_mutual_information_correct",
               "mean_mutual_information_wrong")


# ----------------------------------------------------------------------------- données
def load_images(dataset: str, root: Path, train: bool, ood: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Images [N, 1, H, W] dans [0, 1] (avant normalisation) et étiquettes."""
    from torchvision import datasets

    cls = datasets.MNIST if ood else getattr(datasets, DATASET_INFO[dataset]["class_name"])
    ds = cls(str(root), train=train, download=True)
    x = ds.data.numpy().astype(np.float32) / 255.0
    return x[:, None], ds.targets.numpy().astype(np.int64)


def normalize(x: np.ndarray, mean, std) -> torch.Tensor:
    m = np.asarray(mean, np.float32).reshape(1, -1, 1, 1)
    s = np.asarray(std, np.float32).reshape(1, -1, 1, 1)
    return torch.from_numpy((x - m) / s)


# ----------------------------------------------------------------------------- provenance
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def accepted_manifest_hashes(path: Path) -> dict[str, str]:
    """Empreintes acceptées du manifeste : fichier tel quel, version LF et version CRLF.

    Le contenu JSON (indices compris) est identique ; seules les fins de ligne
    diffèrent entre Windows et Linux. La forme qui correspond est enregistrée.
    """
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return {"as_is": sha256_bytes(raw), "lf": sha256_bytes(lf),
            "crlf": sha256_bytes(lf.replace(b"\n", b"\r\n"))}


def validate_checkpoint(ckpt: dict, path: Path, dataset: str, seed: int, manifest: dict,
                        hashes: dict[str, str]) -> str:
    """Refuse un checkpoint sans métadonnées complètes ou d'un autre protocole.

    Renvoie la forme d'empreinte (as_is, lf ou crlf) qui correspond au manifeste."""
    cfg, meta = ckpt.get("config") or {}, ckpt.get("dataset_metadata") or {}
    problems = []
    if cfg.get("dataset") != dataset or meta.get("dataset") != dataset:
        problems.append(f"dataset {cfg.get('dataset')!r}/{meta.get('dataset')!r} != {dataset!r}")
    if cfg.get("seed") != seed:
        problems.append(f"seed {cfg.get('seed')!r} != {seed}")
    if cfg.get("split_seed") != manifest.get("split_seed"):
        problems.append(f"split_seed {cfg.get('split_seed')!r} != {manifest.get('split_seed')!r}")
    if meta.get("split_sizes") != manifest.get("split_sizes"):
        problems.append("split_sizes différents du manifeste")
    sha = meta.get("split_manifest_sha256")
    form = next((k for k, v in hashes.items() if v == sha), None)
    if sha is None:
        problems.append("split_manifest_sha256 absent")
    elif form is None:
        problems.append(f"split_manifest_sha256 {sha} ne correspond au manifeste ni en LF ni en CRLF")
    if problems:
        raise SystemExit(f"checkpoint refusé ({path}) : " + "; ".join(problems))
    return form


def git_commit() -> str | None:
    try:
        root = Path(__file__).resolve().parents[1]
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", "src", "scripts"],
                               stderr=subprocess.DEVNULL).returncode != 0
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


# ----------------------------------------------------------------------------- inférence
@torch.no_grad()
def logits_of(model, x: torch.Tensor, batch: int = 1000) -> np.ndarray:
    model.eval()
    return torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)]).numpy()


@torch.no_grad()
def mc_probs_of(model, x: torch.Tensor, passes: int, seed: int, batch: int = 1000) -> np.ndarray:
    torch.manual_seed(seed)
    out = np.empty((passes, len(x), 10), np.float32)
    with mc_dropout_mode(model):
        for t in range(passes):
            out[t] = torch.cat([torch.softmax(model(x[i:i + batch]), 1)
                                for i in range(0, len(x), batch)]).numpy()
    return out


def softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(1, keepdims=True)).astype(np.float32)


def save_npz(path: Path, *, labels, ids=None, logits=None, mc_probs=None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    if labels is not None:
        arrays["labels"] = labels
    if ids is not None:
        arrays["sample_ids"] = np.asarray(ids)
    if logits is not None:
        arrays["logits"] = logits.astype(np.float32)
    if mc_probs is not None:
        arrays["mc_probs"] = mc_probs.astype(np.float32)
    np.savez_compressed(path, **arrays)
    return path


def stratified_subset(labels: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = [rng.choice(np.flatnonzero(labels == c), per_class, replace=False)
           for c in np.unique(labels)]
    return np.sort(np.concatenate(idx))


# ----------------------------------------------------------------------------- agrégation
def mean_std(values):
    values = [float(v) for v in values]
    return {"mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "n": len(values), "values": values}


def flat_row(result: dict, key: str) -> dict:
    return {m: result[key][m] for m in KEY_METRICS if m in result[key]}


def fmt(ms: dict, digits: int = 4, pct: bool = False) -> str:
    k = 100.0 if pct else 1.0
    if ms["n"] == 1:
        return f"{k * ms['mean']:.{digits}f}"
    return f"{k * ms['mean']:.{digits}f} ± {k * ms['std']:.{digits}f}"


# ----------------------------------------------------------------------------- figures
def plot_figures(out: Path, per_seed_scores: dict, shift_rows: list[dict], ood_table: list[dict]):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    # 1. Histogramme de l'information mutuelle (MC Dropout) : test ID vs MNIST.
    mi_in, mi_out = per_seed_scores["mi_in"], per_seed_scores["mi_out"]
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(0, max(mi_in.max(), mi_out.max()), 60)
    ax.hist(mi_in, bins=bins, alpha=0.6, density=True, label="Fashion-MNIST test (ID)")
    ax.hist(mi_out, bins=bins, alpha=0.6, density=True, label="MNIST (OOD)")
    ax.set_xlabel("Information mutuelle (incertitude épistémique)")
    ax.set_ylabel("Densité")
    ax.set_title(f"MC Dropout T={per_seed_scores['T']}, seed {per_seed_scores['seed']}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs / "mi_histogram_id_vs_ood.png", dpi=150)
    plt.close(fig)

    # 2. Robustesse : accuracy, ECE et MI moyennes par sévérité.
    methods = sorted({r["method"] for r in shift_rows})
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for metric, ax in zip(("accuracy", "ece", "mean_mutual_information"), axes):
        for m in methods:
            sev = sorted({r["severity"] for r in shift_rows if r["method"] == m})
            vals = [np.mean([r[metric] for r in shift_rows
                             if r["method"] == m and r["severity"] == s]) for s in sev]
            ax.plot(sev, vals, marker="o", label=m)
        ax.set_xlabel("Sévérité (0 = propre)")
        ax.set_title(metric)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(figs / "shift_by_severity.png", dpi=150)
    plt.close(fig)

    # 3. AUROC OOD par score et par méthode.
    scores = ("max_prob", "predictive_entropy", "mutual_information")
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.8 / len(ood_table)
    for i, row in enumerate(ood_table):
        vals = [row[f"auroc_{s}"]["mean"] for s in scores]
        errs = [row[f"auroc_{s}"]["std"] for s in scores]
        ax.bar(np.arange(len(scores)) + i * width, vals, width, yerr=errs, label=row["method"])
    ax.set_xticks(np.arange(len(scores)) + width * (len(ood_table) - 1) / 2, scores)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("AUROC (Fashion-MNIST vs MNIST)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs / "ood_auroc.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="fashion-mnist", choices=("fashion-mnist",))
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--checkpoint-dir", default="results/checkpoints")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--manifest", default="results/splits/aminata_fashion-mnist_80-10-10_seed42.json")
    ap.add_argument("--history-dir", default=None,
                    help="historiques d'entraînement de CES checkpoints ; sans lui, temps d'entraînement non renseigné")
    ap.add_argument("--campaign", required=True,
                    help="nom de la campagne, ex. reentraine-omar ou originaux-onedrive (dans summary.json)")
    ap.add_argument("--mc-passes", type=int, default=30)
    ap.add_argument("--shift-per-class", type=int, default=200,
                    help="images test par classe pour la robustesse (sous-ensemble fixe)")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--out", default="results/final/evaluation")
    ap.add_argument("--predictions-dir", default=None,
                    help="dossier neuf des archives .npz ; défaut results/predictions/<campagne>")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)

    out = Path(args.out)
    pred_dir = Path(args.predictions_dir or f"results/predictions/{args.campaign}")
    for path, flag in ((out, "--out"), (pred_dir, "--predictions-dir")):
        if path.exists():
            raise SystemExit(f"{path} existe déjà : choisir un autre {flag} (aucun écrasement)")
    hashes = accepted_manifest_hashes(Path(args.manifest))
    manifest_check = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    checkpoints = {}
    for seed in args.seeds:  # validation complète avant tout calcul
        path = Path(args.checkpoint_dir) / f"baseline_aminata_{args.dataset}_seed{seed}.pt"
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        form = validate_checkpoint(ckpt, path, args.dataset, seed, manifest_check, hashes)
        checkpoints[seed] = {"path": str(path), "sha256": sha256_bytes(path.read_bytes()),
                             "manifest_hash_form": form, "checkpoint": ckpt}
        if args.history_dir is not None:
            hist = Path(args.history_dir) / f"aminata_train_{args.dataset}_seed{seed}.json"
            if not hist.exists():
                raise SystemExit(f"historique absent : {hist} (retirer --history-dir pour l'ignorer)")
            checkpoints[seed]["history"] = str(hist)
    out.mkdir(parents=True)
    pred_dir.mkdir(parents=True)
    t_start = time.perf_counter()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    norm = manifest["normalization"]
    root = Path(args.root)
    x_pool, y_pool = load_images(args.dataset, root, train=True)
    x_test, y_test = load_images(args.dataset, root, train=False)
    x_ood, y_ood = load_images(args.dataset, root, train=False, ood=True)
    splits = {}
    for name in ("validation", "calibration"):
        idx = np.asarray(manifest["indices"][name])
        splits[name] = (normalize(x_pool[idx], **norm), y_pool[idx], manifest["sample_ids"][name])
    splits["test"] = (normalize(x_test, **norm), y_test, manifest["test_sample_ids"])
    ood_ids = [f"mnist:test:{i:05d}" for i in range(len(y_ood))]
    splits["ood"] = (normalize(x_ood, **norm), None, ood_ids)
    shift_idx = stratified_subset(y_test, args.shift_per_class, seed=0)

    models, results, ens = {}, {m: {} for m in METHODS}, {k: [] for k in splits}
    costs, shift_rows, per_seed_scores = {}, [], None
    for seed in args.seeds:
        ckpt = checkpoints[seed].pop("checkpoint")
        model = build_model(args.dataset, dropout_p=ckpt["config"].get("dropout_p", 0.25))
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        models[seed] = model

        logits = {k: logits_of(model, v[0]) for k, v in splits.items()}
        mc = {k: mc_probs_of(model, v[0], args.mc_passes, seed=1000 + seed) for k, v in splits.items()}
        for k in splits:
            ens[k].append(softmax_np(logits[k]))
        for method in METHODS:
            paths = {}
            for k, (_, y, ids) in splits.items():
                payload = {"logits": logits[k]} if method == "deterministic" else {"mc_probs": mc[k]}
                paths[k] = save_npz(pred_dir / f"seed-{seed}" / f"{method}-{k}.npz",
                                    labels=y, ids=ids if k != "ood" else None, **payload)
            results[method][seed] = ev.run(
                method, args.dataset, seed, cal_path=paths["validation"], test_path=paths["test"],
                ood_path=paths["ood"], conformal_path=paths["calibration"],
                out_dir=out / "per_seed" / f"seed-{seed}" / method, alpha=args.alpha, plots=True)
        if per_seed_scores is None:
            per_seed_scores = {
                "seed": seed, "T": args.mc_passes,
                "mi_in": uncertainty_decomposition(mc["test"])["mutual_information"],
                "mi_out": uncertainty_decomposition(mc["ood"])["mutual_information"]}

        # Coûts d'inférence sur les 10 000 images test (CPU).
        xt = splits["test"][0]
        train_s = None
        if "history" in checkpoints[seed]:
            hist = Path(checkpoints[seed]["history"])
            train_s = json.loads(hist.read_text(encoding="utf-8"))["training_seconds"]
        costs[seed] = {
            "parameters": count_parameters(model), "train_time_s": train_s,
            "deterministic": benchmark_inference(lambda x: logits_of(model, x), xt, n_repeats=3),
            "mc_dropout": benchmark_inference(
                lambda x: mc_probs_of(model, x, args.mc_passes, seed=seed), xt,
                n_repeats=1, warmup=0, n_mc_samples=args.mc_passes),
        }

        # Robustesse : même sous-ensemble et mêmes perturbations pour toutes les méthodes.
        xs, ys = x_test[shift_idx], y_test[shift_idx]
        for kind, sev in [("clean", 0)] + [(p, s) for p in PERTURBATIONS for s in SEVERITIES]:
            xp = xs if kind == "clean" else perturb(xs, kind, sev, seed=sev)
            xn = normalize(xp.astype(np.float32), **norm)
            for method, probs in (
                    ("deterministic", softmax_np(logits_of(model, xn))[None]),
                    ("mc_dropout", mc_probs_of(model, xn, args.mc_passes, seed=2000 + seed))):
                row = evaluate_mc(probs, ys)
                shift_rows.append({"method": method, "seed": seed, "perturbation": kind,
                                   "severity": sev, **{k: row[k] for k in KEY_METRICS if k in row}})
        print(f"seed {seed} terminée ({time.perf_counter() - t_start:.0f} s)", flush=True)

    # Deep Ensemble M = len(seeds) : moyenne des softmax déterministes.
    epaths = {}
    for k, (_, y, ids) in splits.items():
        epaths[k] = save_npz(pred_dir / "deep_ensemble" / f"deep_ensemble-{k}.npz", labels=y,
                             ids=ids if k != "ood" else None, mc_probs=np.stack(ens[k]))
    ens_result = ev.run("deep_ensemble", args.dataset, 0, cal_path=epaths["validation"],
                        test_path=epaths["test"], ood_path=epaths["ood"],
                        conformal_path=epaths["calibration"],
                        out_dir=out / "deep_ensemble", alpha=args.alpha, plots=True)
    xt = splits["test"][0]
    ens_cost = benchmark_inference(
        lambda x: np.stack([softmax_np(logits_of(m, x)) for m in models.values()]), xt,
        n_repeats=3, n_mc_samples=len(models))
    xs, ys = x_test[shift_idx], y_test[shift_idx]
    for kind, sev in [("clean", 0)] + [(p, s) for p in PERTURBATIONS for s in SEVERITIES]:
        xp = xs if kind == "clean" else perturb(xs, kind, sev, seed=sev)
        xn = normalize(xp.astype(np.float32), **norm)
        probs = np.stack([softmax_np(logits_of(m, xn)) for m in models.values()])
        row = evaluate_mc(probs, ys)
        shift_rows.append({"method": "deep_ensemble", "seed": 0, "perturbation": kind,
                           "severity": sev, **{k: row[k] for k in KEY_METRICS if k in row}})

    # ------------------------------------------------------------------ tableaux
    variants = []  # (nom, [résultats par seed], clé de test, clé OOD)
    for method in METHODS:
        variants.append((method, list(results[method].values()), "test", "raw"))
        variants.append((f"{method}+TS", list(results[method].values()),
                         "test_temperature_scaled", "temperature_scaled"))
    ens_name = f"deep_ensemble (M={len(models)})"
    variants.append((ens_name, [ens_result], "test", "raw"))
    variants.append((f"{ens_name}+TS", [ens_result], "test_temperature_scaled",
                     "temperature_scaled"))

    main_table, ood_table, conf_table = [], [], []
    for name, res, tkey, okey in variants:
        row = {"method": name}
        for m in KEY_METRICS:
            row[m] = mean_std([r[tkey][m] for r in res])
        if "+TS" in name:
            row["temperature"] = mean_std([r["temperature_scaling"]["temperature"] for r in res])
        main_table.append(row)
        orow = {"method": name}
        for s in ("max_prob", "predictive_entropy", "mutual_information"):
            for k in ("auroc", "aupr", "fpr95"):
                orow[f"{k}_{s}"] = mean_std([r["ood"][okey][s][k] for r in res])
        ood_table.append(orow)
        if "+TS" in name:
            crow = {"method": name}
            for cm in ("lac", "aps"):
                for k in ("coverage", "mean_set_size", "min_class_coverage"):
                    crow[f"{cm}_{k}"] = mean_std([r["conformal"][cm][k] for r in res])
            conf_table.append(crow)

    shift_summary = []
    for method in ("deterministic", "mc_dropout", "deep_ensemble"):
        for sev in (0,) + SEVERITIES:
            sel = [r for r in shift_rows if r["method"] == method and r["severity"] == sev]
            seeds = sorted({r["seed"] for r in sel})
            row = {"method": method, "severity": sev}
            for m in ("accuracy", "nll", "ece", "mean_predictive_entropy", "mean_mutual_information"):
                row[m] = mean_std([np.mean([r[m] for r in sel if r["seed"] == s]) for s in seeds])
            shift_summary.append(row)

    cost_table = []
    for method in ("deterministic", "mc_dropout"):
        cost_table.append({
            "method": method,
            "parameters": costs[args.seeds[0]]["parameters"],
            "train_time_s": (mean_std([c["train_time_s"] for c in costs.values()])
                             if all(c["train_time_s"] is not None for c in costs.values()) else None),
            "forward_passes": 1 if method == "deterministic" else args.mc_passes,
            "ms_per_image": mean_std([c[method]["ms_per_image"] for c in costs.values()]),
        })
    cost_table.append({
        "method": f"deep_ensemble (M={len(models)})",
        "parameters": costs[args.seeds[0]]["parameters"] * len(models),
        "train_time_s": ({"mean": sum(c["train_time_s"] for c in costs.values()), "std": 0.0, "n": 1}
                         if all(c["train_time_s"] is not None for c in costs.values()) else None),
        "forward_passes": len(models),
        "ms_per_image": {"mean": ens_cost["ms_per_image"], "std": 0.0, "n": 1},
    })

    plot_figures(out, per_seed_scores,
                 [r for r in shift_rows if r["seed"] in (args.seeds[0], 0)], ood_table)

    # ------------------------------------------------------------------ exports
    def write_csv(rows, path):
        flat = []
        for r in rows:
            f = {}
            for k, v in r.items():
                if isinstance(v, dict):
                    f[f"{k}_mean"], f[f"{k}_std"] = v["mean"], v["std"]
                else:
                    f[k] = v
            flat.append(f)
        fields = list(dict.fromkeys(k for f in flat for k in f))
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(flat)

    tables = out / "tables"
    tables.mkdir()
    write_csv(main_table, tables / "comparaison_methodes.csv")
    write_csv(ood_table, tables / "ood_mnist.csv")
    write_csv(conf_table, tables / "prediction_conforme.csv")
    write_csv(shift_summary, tables / "robustesse_par_severite.csv")
    write_csv(cost_table, tables / "couts.csv")
    with open(tables / "robustesse_detail.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(shift_rows[0]))
        w.writeheader()
        w.writerows(shift_rows)

    lines = ["# Résultats de l'évaluation finale", "",
             f"Campagne : **{args.campaign}** (commit `{git_commit()}`), checkpoints : "
             + ", ".join(f"seed {s} `{c['sha256'][:12]}`" for s, c in checkpoints.items()) + ".", "",
             f"Fashion-MNIST, SimpleCNN, seeds {args.seeds}, split 80/10/10 (seed 42), "
             f"test officiel 10 000 images, MC Dropout T={args.mc_passes}. "
             "Moyenne ± écart-type échantillonnal sur les seeds (Deep Ensemble : une seule valeur).", "",
             "## Performance et calibration (test officiel)", "",
             "| Méthode | Accuracy (%) | NLL | Brier | ECE | MI moy. | MI correctes | MI erreurs | T |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in main_table:
        lines.append(f"| {r['method']} | {fmt(r['accuracy'], 2, pct=True)} | {fmt(r['nll'])} | "
                     f"{fmt(r['brier'])} | {fmt(r['ece'])} | {fmt(r['mean_mutual_information'])} | "
                     f"{fmt(r['mean_mutual_information_correct'])} | {fmt(r['mean_mutual_information_wrong'])} | "
                     f"{fmt(r['temperature'], 3) if 'temperature' in r else '1'} |")
    lines += ["", "## Détection OOD (Fashion-MNIST test vs MNIST test)", "",
              "| Méthode | AUROC 1-max p | AUROC entropie | AUROC MI | FPR95 entropie |",
              "|---|---|---|---|---|"]
    for r in ood_table:
        lines.append(f"| {r['method']} | {fmt(r['auroc_max_prob'])} | {fmt(r['auroc_predictive_entropy'])} | "
                     f"{fmt(r['auroc_mutual_information'])} | {fmt(r['fpr95_predictive_entropy'])} |")
    lines += ["", f"## Prédiction conforme (alpha = {args.alpha}, calibration indépendante 6 000 images)", "",
              "| Méthode | Couverture LAC | Taille LAC | Couverture APS | Taille APS | Couverture min. classe (APS) |",
              "|---|---|---|---|---|---|"]
    for r in conf_table:
        lines.append(f"| {r['method']} | {fmt(r['lac_coverage'])} | {fmt(r['lac_mean_set_size'], 3)} | "
                     f"{fmt(r['aps_coverage'])} | {fmt(r['aps_mean_set_size'], 3)} | "
                     f"{fmt(r['aps_min_class_coverage'])} |")
    lines += ["", f"## Robustesse (7 perturbations, moyenne par sévérité, {len(shift_idx)} images test)", "",
              "| Méthode | Sévérité | Accuracy (%) | NLL | ECE | MI moy. |", "|---|---|---|---|---|---|"]
    for r in shift_summary:
        lines.append(f"| {r['method']} | {r['severity']} | {fmt(r['accuracy'], 2, pct=True)} | "
                     f"{fmt(r['nll'])} | {fmt(r['ece'])} | {fmt(r['mean_mutual_information'])} |")
    lines += ["", "## Coûts (CPU)", "",
              "| Méthode | Paramètres | Passes | Entraînement (s) | Inférence (ms/image) |",
              "|---|---|---|---|---|"]
    for r in cost_table:
        lines.append(f"| {r['method']} | {r['parameters']:,} | {r['forward_passes']} | "
                     f"{fmt(r['train_time_s'], 1) if r['train_time_s'] else 'non renseigné'} | {fmt(r['ms_per_image'], 4)} |")
    (out / "RESULTATS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "campaign": args.campaign, "code_commit": git_commit(),
        "script_sha256": sha256_bytes(Path(__file__).read_bytes()),
        "dataset": args.dataset, "seeds": args.seeds, "mc_passes": args.mc_passes,
        "manifest": str(args.manifest), "manifest_sha256": hashes,
        "checkpoints": checkpoints, "predictions_dir": str(pred_dir),
        "protocol": {
            "temperature_scaling_fit": "validation (6 000)",
            "conformal_fit": "calibration (6 000), indépendante",
            "test": "test officiel (10 000)", "ood": "MNIST test (10 000)",
            "shift_subset": f"{len(shift_idx)} images test stratifiées (seed 0)",
            "deep_ensemble": f"moyenne des softmax des {len(models)} checkpoints déterministes",
        },
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__, "threads": torch.get_num_threads()},
        "main_table": main_table, "ood_table": ood_table, "conformal_table": conf_table,
        "shift_summary": shift_summary, "costs_per_seed": costs, "cost_table": cost_table,
        "elapsed_s": time.perf_counter() - t_start,
    }
    ev.save_json(summary, out / "summary.json")
    print((out / "RESULTATS.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
