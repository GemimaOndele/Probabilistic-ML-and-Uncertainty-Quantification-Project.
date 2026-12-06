"""Pipeline d'évaluation à partir de prédictions sauvegardées.

Format d'entrée (``.npz``), un fichier par split et par méthode :
- ``labels`` : ``[N]`` entiers (absent autorisé pour un jeu OOD) ;
- et **un** des tableaux : ``logits`` ``[N, C]``, ``probs`` ``[N, C]`` ou
  ``mc_probs`` ``[T, N, C]``.

Optionnel : ``sample_ids`` ``[N]`` (chaînes uniques), obligatoires sur tous les
splits dès que ``--conformal-cal`` est fourni.

Exemple ::

    python -m src.evaluation.evaluate --method mc_dropout --dataset cifar10 --seed 42 \
        --cal results/predictions/mc_dropout_validation_temperature.npz \
        --conformal-cal results/predictions/mc_dropout_calibration_conformal.npz \
        --test results/predictions/mc_dropout_test.npz \
        --ood results/predictions/mc_dropout_svhn.npz \
        --out results/evaluation/mc_dropout-seed42 --plots

Produit ``<method>_metrics.json``, ``<method>_metrics.csv`` et, avec ``--plots``,
les diagrammes de fiabilité avant/après Temperature Scaling. Le CSV contient une
ligne brute et une ligne ``+TS`` ; les colonnes ``ood_*`` y sont calculées sur les
probabilités correspondantes, et les colonnes ``conformal_*`` (calculées sur les
probabilités après TS) figurent sur la ligne ``+TS``. Le dossier de sortie ne doit
pas exister.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ._utils import check_mc_probs, check_probs, softmax
from .calibration import TemperatureScaler, plot_reliability_diagram
from .conformal import SplitConformalClassifier
from .metrics import evaluate_mc
from .ood import ood_detection_metrics
from .report import comparison_table, make_record, save_csv, save_json


def load_predictions(path) -> dict:
    """Charge un ``.npz`` et renvoie ``{"mc_probs": [T,N,C], "labels", "logits"?}``."""
    with np.load(path, allow_pickle=False) as archive:
        keys = [key for key in ("mc_probs", "probs_mc", "probs", "logits") if key in archive]
        if len(keys) != 1:
            raise ValueError(f"{path}: exactly one prediction representation is required")
        key = keys[0]
        values = archive[key]
        if key == "logits":
            if values.ndim != 2:
                raise ValueError("logits must have shape [N,C]")
            mc = softmax(values)[None]
        elif key == "probs":
            check_probs(values)
            mc = values[None]
        else:
            mc = check_mc_probs(values)
        mc = check_mc_probs(mc)
        labels = archive["labels"] if "labels" in archive else None
        if labels is not None:
            _, labels = check_probs(mc.mean(0), labels)
        out = {"mc_probs": mc, "labels": labels}
        if key == "logits":
            out["logits"] = values.copy()
        if "sample_ids" in archive:
            ids = archive["sample_ids"]
            if (ids.shape != (mc.shape[1],) or ids.dtype.kind not in "US"
                    or len(np.unique(ids)) != len(ids)):
                raise ValueError("sample_ids must be unique strings [N]")
            if np.any(np.char.str_len(ids.astype(str)) == 0):
                raise ValueError("sample_ids must be nonempty")
            out["sample_ids"] = ids.astype(str)
        return out


def _check_independent_splits(splits, *, require_ids=False):
    classes = {data["mc_probs"].shape[-1] for data in splits}
    representations = {"logits" in data for data in splits}
    if len(classes) != 1 or len(representations) != 1:
        raise ValueError("split class counts and representations must match")
    if any(data["labels"] is None for data in splits):
        raise ValueError("calibration, test and conformal splits require labels")
    has_ids = ["sample_ids" in data for data in splits]
    if require_ids and not all(has_ids):
        raise ValueError("independent conformal calibration requires globally stable sample_ids on every split")
    if any(has_ids) and not all(has_ids):
        raise ValueError("sample_ids must be supplied on every split or none")
    if all(has_ids):
        seen = set()
        for data in splits:
            ids = set(data["sample_ids"])
            if seen & ids:
                raise ValueError("calibration/test/conformal sample overlap detected")
            seen.update(ids)
    return all(has_ids)



def _flatten(prefix: str, metrics: dict, keys) -> dict:
    """Aplatit ``{score: {metric: v}}`` ou ``{metric: v}`` en colonnes CSV."""
    if all(isinstance(v, dict) for v in metrics.values()):
        return {f"{prefix}_{name}_{k}": sub[k] for name, sub in metrics.items()
                for k in keys if k in sub}
    return {f"{prefix}_{k}": metrics[k] for k in keys if k in metrics}


def _fit_scaler(cal: dict) -> tuple[TemperatureScaler, bool]:
    """Ajuste T sur le split fourni (validation dans le protocole final)."""
    if "logits" in cal:
        return TemperatureScaler().fit(cal["logits"], cal["labels"]), False
    return TemperatureScaler().fit(cal["mc_probs"], cal["labels"], from_probs=True), True


def run(method: str, dataset: str, seed: int, cal_path, test_path, ood_path=None,
        out_dir="results/evaluation", alpha: float = 0.1, n_bins: int = 15,
        plots: bool = False, conformal_path=None) -> dict:
    cal, test = load_predictions(cal_path), load_predictions(test_path)
    cp_cal = load_predictions(conformal_path) if conformal_path is not None else None
    splits = [cal, test] + ([cp_cal] if cp_cal is not None else [])
    identity_checked = _check_independent_splits(splits, require_ids=cp_cal is not None)
    out_dir = Path(out_dir)
    common = {"method": method, "dataset": dataset, "seed": seed}

    scaler, from_probs = _fit_scaler(cal)
    test_scaled_mc = (scaler.transform_mc(test["mc_probs"]) if from_probs
                      else softmax(test["logits"] / scaler.temperature)[None])

    raw = evaluate_mc(test["mc_probs"], test["labels"], n_bins)
    ts = evaluate_mc(test_scaled_mc, test["labels"], n_bins)
    records = [
        make_record(method, dataset, "test", seed, raw, calibration="none"),
        make_record(f"{method}+TS", dataset, "test", seed, ts, calibration="temperature",
                    temperature=scaler.temperature),
    ]
    result = {**common, "temperature_scaling": scaler.to_dict(),
              "test": raw, "test_temperature_scaled": ts}

    test_scaled = test_scaled_mc.mean(axis=0)
    result["sample_identity_checked"] = identity_checked
    result["conformal"] = None
    result["conformal_status"] = "disabled: independent --conformal-cal archive required"
    if cp_cal is not None:
        cp_scaled = (scaler.transform(cp_cal["mc_probs"]) if from_probs
                     else scaler.transform(cp_cal["logits"]))
        result["conformal"] = {
            m: SplitConformalClassifier(alpha=alpha, method=m, seed=seed)
            .fit(cp_scaled, cp_cal["labels"]).evaluate(test_scaled, test["labels"])
            for m in ("lac", "aps")
        }
        result["conformal_status"] = "evaluated on independent calibration"
    result["provenance_note"] = "Check class order, dataset, training independence and checkpoint against producer manifests."

    if ood_path is not None:
        ood = load_predictions(ood_path)
        if ood["mc_probs"].shape[-1] != test["mc_probs"].shape[-1] or (
                ("logits" in ood) != ("logits" in test)):
            raise ValueError("OOD archive must match test class count and representation")
        ood_scaled_mc = (scaler.transform_mc(ood["mc_probs"]) if from_probs
                         else softmax(ood["logits"] / scaler.temperature)[None])
        # Scores OOD rapportés avant ET après Temperature Scaling : le TS change
        # 1 - max p et l'entropie, et donc potentiellement l'AUROC.
        result["ood"] = {
            "raw": ood_detection_metrics(test["mc_probs"], ood["mc_probs"]),
            "temperature_scaled": ood_detection_metrics(test_scaled_mc, ood_scaled_mc),
        }
        for rec, key in ((records[0], "raw"), (records[1], "temperature_scaled")):
            rec.update(_flatten("ood", result["ood"][key], ("auroc", "aupr", "fpr95")))
    if result["conformal"] is not None:
        for m, res in result["conformal"].items():
            records[1].update(_flatten(f"conformal_{m}", res,
                                       ("coverage", "mean_set_size", "empty_set_rate",
                                        "min_class_coverage", "qhat")))

    # Reserve a distinct directory per dataset/seed/checkpoint run.
    # Do this only after all input checks and numerical computations succeed.
    out_dir.mkdir(parents=True, exist_ok=False)
    if plots:
        plot_reliability_diagram(test["mc_probs"].mean(0), test["labels"], n_bins,
                                 title=f"{method}", path=out_dir / f"{method}_reliability.png")
        plot_reliability_diagram(test_scaled, test["labels"], n_bins, title=f"{method} + TS",
                                 path=out_dir / f"{method}_reliability_ts.png")

    save_json(result, out_dir / f"{method}_metrics.json")
    save_csv(records, out_dir / f"{method}_metrics.csv")
    result["table"] = comparison_table(records)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--method", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cal", required=True, help="prédictions du split d'ajustement de T (validation dans le protocole final) (.npz)")
    ap.add_argument("--test", required=True, help="prédictions du split test (.npz)")
    ap.add_argument("--conformal-cal", help="independent conformal calibration archive; sample_ids required on all splits")
    ap.add_argument("--ood", help="prédictions sur un jeu hors distribution (.npz)")
    ap.add_argument("--out", default="results/evaluation")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--n-bins", type=int, default=15)
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args(argv)
    res = run(a.method, a.dataset, a.seed, a.cal, a.test, a.ood, a.out, a.alpha, a.n_bins,
              a.plots, conformal_path=a.conformal_cal)
    print(res["table"])


if __name__ == "__main__":
    main()
