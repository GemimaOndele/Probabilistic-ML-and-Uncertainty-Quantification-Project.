"""Evaluate a complete paired experiment from explicitly supplied prediction archives."""
import argparse
import hashlib
import re
import json
import math
from pathlib import Path, PureWindowsPath
import os
import tempfile
import statistics
import numpy as np
from .artifacts import read_predictions, validate_pair
from .config import validate_config
from .evaluate import evaluate_archives

METHODS = ("deterministic", "mc_dropout")
METRICS = ("accuracy", "nll", "brier", "ece")

def confined_path(directory, value):
    relative = Path(value)
    windows = PureWindowsPath(value)
    if relative.is_absolute() or windows.drive or windows.root or ".." in relative.parts or ".." in windows.parts:
        raise ValueError("archive path must stay inside manifest directory")
    root = directory.resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError("archive path must reference a file inside manifest directory")
    return target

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
        paths = {k: confined_path(manifest_path.parent, run[k]) for k in ("calibration", "test", "metadata")}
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

def stats(values):
    if not values:
        return {"mean": None, "sample_std": None}
    if any(not math.isfinite(v) for v in values):
        raise ValueError("nonfinite scalar metric")
    return {"mean": statistics.mean(values), "sample_std": statistics.stdev(values) if len(values)>1 else None}

def summarize(rows, seeds):
    summary = {}
    for variant in ("test_raw", "test_calibrated"):
        summary[variant] = {}
        for metric in METRICS:
            det = [float(rows[s, "deterministic"][variant][metric]) for s in seeds]
            mc = [float(rows[s, "mc_dropout"][variant][metric]) for s in seeds]
            summary[variant][metric] = {"deterministic":stats(det), "mc_dropout":stats(mc),
                                        "paired_delta_mc_minus_det":stats([b-a for a,b in zip(det,mc)])}
    return summary

def summarize_uncertainty(rows, seeds):
    """MI is not estimated by the deterministic model; empty subgroups stay undefined."""
    output = {}
    for variant in ("test_raw", "test_calibrated"):
        output[variant] = {}
        for metric in ("mean_mutual_information", "mean_mutual_information_correct", "mean_mutual_information_wrong"):
            values = []
            for seed in seeds:
                value = rows[seed, "mc_dropout"][variant].get(metric)
                if value is not None and math.isfinite(float(value)):
                    values.append(float(value))
            output[variant][metric] = {**stats(values), "seeds_defined": len(values), "seeds_total": len(seeds)}
    return {"unit": "nat", "deterministic": "not_estimated", "mc_dropout": output}

def summarize_timing(timing, config, jobs):
    """Summarize producer-reported test timings, never pretend to measure them."""
    scope = "model_forward_only_excludes_loading_batching_transfer_and_warmup"
    seeds = config["training_seeds"]
    if not isinstance(timing, dict) or set(timing) != {str(s) for s in seeds}:
        raise ValueError("timing seeds mismatch")
    context = None
    samples = {}
    for (seed, method), paths in jobs:
        samples[seed, method] = len(read_predictions(paths["test"])["labels"])
    data = {}
    for seed in seeds:
        block = timing[str(seed)]
        if not isinstance(block, dict) or not isinstance(block.get("test"), dict) or set(block["test"]) != set(METHODS):
            raise ValueError("timing test methods mismatch")
        data[seed] = {}
        for method in METHODS:
            row = block["test"][method]
            if not isinstance(row, dict):
                raise ValueError("invalid timing row")
            seconds, examples, passes, batch = (row.get(k) for k in ("seconds", "examples", "stochastic_passes", "batch_size"))
            if (type(seconds) not in (int,float) or not math.isfinite(seconds) or seconds <= 0
                or type(examples) is not int or examples != samples[seed,method]
                or type(passes) is not int or passes != (config["mc_passes"] if method == "mc_dropout" else 1)
                or type(batch) is not int or batch < 1
                or row.get("scope") != scope or row.get("device") != config["device"]
                or row.get("warmup_excluded") is not True):
                raise ValueError("incompatible timing protocol")
            ctx = (row["scope"], row["device"], batch, examples)
            if context is not None and ctx != context:
                raise ValueError("timing context differs across runs")
            context = ctx
            data[seed][method] = float(seconds) / examples
    return {"status": "producer_reported_not_independently_measured", "unit": "seconds_per_example",
            "scope": scope, "device": context[1], "batch_size": context[2], "test_examples": context[3],
            "deterministic": stats([data[s]["deterministic"] for s in seeds]),
            "mc_dropout": stats([data[s]["mc_dropout"] for s in seeds]),
            "paired_ratio_mc_over_det": stats([data[s]["mc_dropout"]/data[s]["deterministic"] for s in seeds]),
            "limitations": "Hardware identity and measurement implementation are not independently verified; training cost is excluded."}

def run_batch(config, manifest, output, timing_path=None):
    jobs = prepare(config, manifest)
    timing_summary = {"status": "not_provided"}
    if timing_path is not None:
        timing_summary = summarize_timing(json.loads(Path(timing_path).read_text(encoding="utf-8")), config, jobs)
        timing_summary["source_sha256"] = hashlib.sha256(Path(timing_path).read_bytes()).hexdigest()
    output = Path(output)
    if os.path.lexists(output):
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pml-batch-", dir=output.parent) as temp:
        staging = Path(temp) / "complete"
        staging.mkdir()
        rows = {}
        for key, paths in jobs:
            rows[key] = evaluate_archives(paths["calibration"], paths["test"], paths["metadata"],
                                         staging / f"seed-{key[0]}-{key[1]}")
        source_manifest = json.loads(Path(manifest).read_text(encoding="utf-8"))
        report = {"scientific_status": "not_validated", "source_manifest_status": source_manifest.get("status", "unspecified"),
                  "schema_version":1, "status":"complete_archive_evaluation", "dataset":config["dataset"],
                  "seeds":config["training_seeds"], "runs":len(rows),
                  "summary":summarize(rows,config["training_seeds"]),
                  "uncertainty":summarize_uncertainty(rows,config["training_seeds"]), "timing":timing_summary,
                  "limitations":["Archive evaluation only; optional timing summary is producer-reported, not measured here.",
                                 "IDs, checkpoint declarations and supplied archive hashes checked; not independently authenticated.",
                                 "Dataset approval and scientific interpretation require team review."]}
        with (staging/"summary.json").open("x", encoding="utf-8") as handle:
            json.dump(report,handle,indent=2,allow_nan=False)
            handle.write("\n")
        if os.path.lexists(output):
            raise FileExistsError(output)
        staging.rename(output)
    return report

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/experiment.json")
    parser.add_argument("--manifest",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--timing",help="optional producer-reported timing.json")
    args=parser.parse_args(argv)
    try:
        config=json.loads(Path(args.config).read_text(encoding="utf-8"))
        result=run_batch(config,args.manifest,args.output,args.timing)
    except (ValueError,OSError,RuntimeError) as exc:
        parser.exit(2,f"error: {exc}\n")
    print(json.dumps({"status":result["status"],"runs":result["runs"]}))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
