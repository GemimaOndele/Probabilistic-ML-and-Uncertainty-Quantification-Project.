"""Read-only preflight for the proposed Fashion-MNIST 80/10/10 protocol."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .artifacts import read_predictions
from .batch import prepare

SIZES = {"train": 48000, "validation": 6000, "calibration": 6000, "test": 10000}
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal",
           "Shirt", "Sneaker", "Bag", "Ankle boot"]


def load_indices(path):
    raw = Path(path).read_bytes()
    obj = json.loads(raw)
    if not isinstance(obj, dict) or obj.get("dataset") not in ("fashion-mnist", "Fashion-MNIST"):
        raise ValueError("Fashion-MNIST manifest required")
    if obj.get("seed", obj.get("split_seed")) != 42 or ("seed" in obj and "split_seed" in obj and obj["seed"] != obj["split_seed"]):
        raise ValueError("split seed must be 42")
    source = obj.get("indices")
    if not isinstance(source, dict):
        raise ValueError("missing indices")
    result = {}
    for split in ("train", "validation", "calibration"):
        values = source.get(split)
        if not isinstance(values, list) or len(values) != SIZES[split]:
            raise ValueError(f"{split}: incorrect size")
        if any(type(x) is not int or not 0 <= x < 60000 for x in values):
            raise ValueError(f"{split}: noninteger or out-of-range index")
        arr = np.asarray(values, dtype=np.int64)
        if len(np.unique(arr)) != len(arr):
            raise ValueError(f"{split}: duplicate indices")
        result[split] = arr
    if len(np.unique(np.concatenate(list(result.values())))) != 60000:
        raise ValueError("overlapping or incomplete training pool")
    if "test" in source:
        values = source["test"]
        if (not isinstance(values, list) or any(type(x) is not int for x in values)
                or values != list(range(10000))):
            raise ValueError("test must preserve official order")
    if "sizes" in obj and obj["sizes"] != SIZES:
        raise ValueError("declared split sizes mismatch")
    result["test"] = np.arange(10000, dtype=np.int64)
    return result, hashlib.sha256(raw).hexdigest()


def check_targets(indices, train_targets, test_targets):
    """Check declared stratification against labels obtained from the local dataset."""
    for labels, length, per_class in ((train_targets,60000,6000),(test_targets,10000,1000)):
        if (labels.shape != (length,) or labels.dtype.kind not in "iu"
                or np.any((labels < 0) | (labels >= 10))
                or not np.all(np.bincount(labels.astype(np.int64), minlength=10) == per_class)):
            raise ValueError("invalid Fashion-MNIST target vector")
    counts = {}
    for split, ids in indices.items():
        labels = (test_targets if split == "test" else train_targets)[ids]
        counts[split] = np.bincount(labels.astype(np.int64), minlength=10).tolist()
        if counts[split] != [SIZES[split] // 10] * 10:
            raise ValueError(f"{split}: class stratification mismatch")
    return counts


def check_archives(config, manifest, indices, digest, train_targets, test_targets):
    if (config.get("dataset") != "Fashion-MNIST" or config.get("split_seed") != 42
            or config.get("training_seeds") != [42,43,44] or config.get("mc_passes") != 30
            or config.get("train_pool_fractions") != {"train":.8,"validation":.1,"calibration":.1}
            or config.get("preserve_official_test") is not True):
        raise ValueError("configuration differs from proposed protocol")
    jobs = prepare(config, manifest)
    for (seed, method), paths in jobs:
        meta = json.loads(paths["metadata"].read_text(encoding="utf-8"))
        if (meta.get("class_names") != CLASSES or
                meta.get("provenance", {}).get("split_indices_sha256") != digest):
            raise ValueError("class order or split manifest hash mismatch")
        for split in ("calibration", "test"):
            archive = read_predictions(paths[split])
            idx = indices[split]
            # Exporter #34 encodes actual indices, not just row numbers.
            expected_ids = np.array([f"Fashion-MNIST:{split}:{i:06d}" for i in idx])
            targets = train_targets if split == "calibration" else test_targets
            if (not np.array_equal(archive["sample_ids"], expected_ids)
                    or not np.array_equal(archive["labels"], targets[idx])):
                raise ValueError(f"{seed}/{method}/{split}: archive identity or labels mismatch")
    return len(jobs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indices", required=True)
    parser.add_argument("--root", help="local torchvision dataset root; no automatic download")
    parser.add_argument("--manifest", help="optional prediction manifest; requires --root and --config")
    parser.add_argument("--config", default="configs/experiment.json")
    args = parser.parse_args(argv)
    try:
        indices, digest = load_indices(args.indices)
        report = {"status":"index_structure_checked", "scientific_status":"not_validated",
                  "split_indices_sha256":digest,"sizes":SIZES, "stratification":"not_checked",
                  "archive_runs_checked":0}
        if args.root:
            from torchvision.datasets import FashionMNIST
            train = np.asarray(FashionMNIST(args.root, train=True, download=False).targets)
            test = np.asarray(FashionMNIST(args.root, train=False, download=False).targets)
            report["class_counts"] = check_targets(indices, train, test)
            report["stratification"] = "checked_against_local_targets"
            if args.manifest:
                config = json.loads(Path(args.config).read_text(encoding="utf-8"))
                report["archive_runs_checked"] = check_archives(config,args.manifest,indices,digest,train,test)
        elif args.manifest:
            raise ValueError("--manifest requires --root")
        report["limitations"] = "Does not authenticate the dataset bytes, checkpoints, training or team approval."
        print(json.dumps(report,indent=2,allow_nan=False))
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
