"""Evaluate a complete paired experiment from explicitly supplied prediction archives."""
import argparse
import hashlib
import re
import json
import math
from pathlib import Path
import statistics
import numpy as np
from .artifacts import read_predictions, validate_pair
from .config import validate_config
from .evaluate import evaluate_archives

METHODS = ("deterministic", "mc_dropout")
METRICS = ("accuracy", "nll", "brier", "ece")

def prepare(config, manifest_path):
    validate_config(config, require_dataset=True)
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1 or not isinstance(manifest.get("runs"), list):
        raise ValueError("manifest schema_version=1 and runs list required")
    if "dataset" in manifest and manifest["dataset"] != config["dataset"]:
        raise ValueError("manifest dataset mismatch")
    if "split_seed" in manifest and manifest["split_seed"] != config["split_seed"]:
        raise ValueError("manifest split seed mismatch")
    expected = {(seed, method) for seed in config["training_seeds"] for method in METHODS}
    seen, jobs, checkpoints = set(), [], {}
    reference = {}
    class_names = None
    for run in manifest["runs"]:
        if not isinstance(run, dict) or any(not isinstance(run.get(k), str) or not run[k] for k in ("calibration", "test", "metadata")):
            raise ValueError("each run requires calibration, test, metadata paths")
        paths = {k: (manifest_path.parent / run[k]).resolve() for k in ("calibration", "test", "metadata")}
        meta = json.loads(paths["metadata"].read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or type(meta.get("training_seed")) is not int:
            raise ValueError("invalid run metadata")
        key = (meta["training_seed"], meta.get("method"))
        if key not in expected or key in seen:
            raise ValueError("unexpected or duplicate seed/method")
        if meta.get("dataset") != config["dataset"] or meta.get("split_seed") != config["split_seed"]:
            raise ValueError("dataset/split seed mismatch")
        names = meta.get("class_names")
        if not isinstance(names, list) or not names or any(not isinstance(x, str) or not x for x in names) or len(set(names)) != len(names):
            raise ValueError("ordered class_names required")
        if class_names is None:
            class_names = names
        if names != class_names:
            raise ValueError("class order mismatch")
        checkpoint = meta.get("checkpoint_id")
        if not isinstance(checkpoint, str) or not checkpoint.strip():
            raise ValueError("checkpoint_id required")
        if key[0] in checkpoints and checkpoints[key[0]] != checkpoint:
            raise ValueError("paired checkpoint mismatch")
        if any(s != key[0] and c == checkpoint for s,c in checkpoints.items()):
            raise ValueError("checkpoint reused across independent seeds")
        checkpoints[key[0]] = checkpoint
        if "sha256" in run:
            hashes = run["sha256"]
            if not isinstance(hashes, dict) or set(hashes) != {"calibration", "test"}:
                raise ValueError("invalid archive SHA-256 manifest")
            for split, expected_hash in hashes.items():
                if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
                    raise ValueError("invalid archive SHA-256")
                digest = hashlib.sha256()
                with paths[split].open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024*1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != expected_hash:
                    raise ValueError("archive SHA-256 mismatch")
        validate_pair(paths["calibration"], paths["test"])
        for split in ("calibration", "test"):
            archive = read_predictions(paths[split])
            pred = next(archive[k] for k in ("logits", "probs", "mc_probs") if k in archive)
            passes = pred.shape[0] if pred.ndim == 3 else 1
            if pred.shape[-1] != len(names) or passes != (config["mc_passes"] if key[1] == "mc_dropout" else 1):
                raise ValueError("class count or pass count mismatch")
            ids, labels = archive["sample_ids"], archive["labels"]
            if split not in reference:
                reference[split] = (ids, labels)
            if not all(np.array_equal(a,b) for a,b in zip(reference[split], (ids, labels))):
                raise ValueError("sample IDs or labels differ across runs")
        seen.add(key)
        jobs.append((key, paths))
    if seen != expected:
        raise ValueError("incomplete paired experiment")
    return sorted(jobs)

def summarize(rows, seeds):
    def stats(values):
        if any(not math.isfinite(v) for v in values):
            raise ValueError("nonfinite scalar metric")
        return {"mean": statistics.mean(values), "sample_std": statistics.stdev(values) if len(values)>1 else None}
    summary = {}
    for variant in ("test_raw", "test_calibrated"):
        summary[variant] = {}
        for metric in METRICS:
            det = [float(rows[s, "deterministic"][variant][metric]) for s in seeds]
            mc = [float(rows[s, "mc_dropout"][variant][metric]) for s in seeds]
            summary[variant][metric] = {"deterministic":stats(det), "mc_dropout":stats(mc),
                                        "paired_delta_mc_minus_det":stats([b-a for a,b in zip(det,mc)])}
    return summary

def run_batch(config, manifest, output):
    jobs = prepare(config, manifest)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = {}
    for key, paths in jobs:
        rows[key] = evaluate_archives(paths["calibration"], paths["test"], paths["metadata"],
                                     output / f"seed-{key[0]}-{key[1]}")
    source_manifest = json.loads(Path(manifest).read_text(encoding="utf-8"))
    report = {"scientific_status": "not_validated", "source_manifest_status": source_manifest.get("status", "unspecified"),
              "schema_version":1, "status":"complete_archive_evaluation", "dataset":config["dataset"],
              "seeds":config["training_seeds"], "runs":len(rows),
              "summary":summarize(rows,config["training_seeds"]),
              "limitations":["Archive evaluation only; training and inference costs not measured.",
                             "IDs, checkpoint declarations and supplied archive hashes checked; not independently authenticated.",
                             "Dataset approval and scientific interpretation require team review."]}
    with (output/"summary.json").open("x", encoding="utf-8") as handle:
        json.dump(report,handle,indent=2,allow_nan=False)
        handle.write("\n")
    return report

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/experiment.json")
    parser.add_argument("--manifest",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args(argv)
    try:
        config=json.loads(Path(args.config).read_text(encoding="utf-8"))
        result=run_batch(config,args.manifest,args.output)
    except (ValueError,OSError,RuntimeError) as exc:
        parser.exit(2,f"error: {exc}\n")
    print(json.dumps({"status":result["status"],"runs":result["runs"]}))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
