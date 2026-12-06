"""MC Dropout OOD / distribution-shift evaluation on Fashion-MNIST.

ID: official Fashion-MNIST test. Controlled shifts: Gaussian noise, rotation,
contrast and blur at three severities. Semantic OOD: MNIST test. MNIST labels
are deliberately not compared with Fashion-MNIST's clothing classes.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF
from src.data.checkpoint_compat import checkpoint_split_protocol
from src.models.cnn import build_model, mc_dropout_mode
from src.uncertainty.mc_dropout import entropy

MEAN, STD = (0.2860,), (0.3530,)

class FashionCondition(Dataset):
    def __init__(self, base, condition="clean", severity=0, seed=42):
        self.base, self.condition, self.severity, self.seed = base, condition, severity, seed
        self.norm = transforms.Normalize(MEAN, STD)
    def __len__(self): return len(self.base)
    def __getitem__(self, i):
        image, label = self.base[i]
        if self.condition == "rotation":
            image = TF.rotate(image, [10, 20, 30][self.severity-1], fill=0)
        elif self.condition == "contrast":
            image = TF.adjust_contrast(image, [0.8, 0.6, 0.4][self.severity-1])
        elif self.condition == "blur":
            sigma = [0.5, 1.0, 1.5][self.severity-1]
            image = TF.gaussian_blur(image, [3, 3], [sigma, sigma])
        x = TF.to_tensor(image)
        if self.condition == "gaussian_noise":
            sigma = [0.08, 0.16, 0.24][self.severity-1]
            g = torch.Generator().manual_seed(self.seed * 1_000_003 + int(i))
            x = (x + sigma * torch.randn(x.shape, generator=g)).clamp(0, 1)
        return self.norm(x), int(label)

class OODDataset(Dataset):
    def __init__(self, base):
        self.base, self.norm = base, transforms.Normalize(MEAN, STD)
    def __len__(self): return len(self.base)
    def __getitem__(self, i):
        image, _ = self.base[i]
        return self.norm(TF.to_tensor(image)), -1

def collect(ds, batch, limit):
    if limit: ds = torch.utils.data.Subset(ds, range(min(limit, len(ds))))
    xs, ys = [], []
    for x, y in DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0):
        xs.append(x); ys.append(y.numpy())
    return torch.cat(xs), np.concatenate(ys).astype(np.int64)

def mc(model, x, t, batch, seed):
    """Vectorized MC Dropout: T independent input copies share one batched forward.

    SimpleCNN has dropout only in its classifier and BatchNorm is absent, so
    batching the T copies preserves independent dropout masks per example while
    avoiding T Python-level forward loops. Outputs retain the [T, N, K] contract.
    """
    torch.manual_seed(seed)
    start = time.perf_counter()
    model.to("cpu").eval()
    n = len(x)
    linear_layers = [module for module in model.modules() if isinstance(module, torch.nn.Linear)]
    if not linear_layers:
        raise ValueError("model must expose a final Linear layer")
    num_classes = int(linear_layers[-1].out_features)
    probs = np.empty((t, n, num_classes), dtype=np.float32)
    with torch.no_grad(), mc_dropout_mode(model):
        for offset in range(0, n, batch):
            xb = x[offset:offset + batch]
            b = len(xb)
            repeated = xb.unsqueeze(0).expand(t, *xb.shape).reshape(t * b, *xb.shape[1:])
            logits = model(repeated)
            probs[:, offset:offset + b, :] = torch.softmax(logits, dim=-1).reshape(t, b, num_classes).cpu().numpy()
    return probs, time.perf_counter() - start

def summarize(p, y):
    mean = p.mean(0); pred = mean.argmax(1); n = len(y)
    h = entropy(mean); eh = entropy(p).mean(0); mi = np.maximum(h-eh, 0)
    conf = mean.max(1); correct = (pred == y)
    ece = 0.0
    edges = np.linspace(0, 1, 16)
    for i in range(15):
        mask = (conf >= edges[i]) & ((conf <= edges[i+1]) if i == 14 else (conf < edges[i+1]))
        if mask.any(): ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    onehot = np.eye(mean.shape[1])[y]
    return {
        "n": int(n), "accuracy": float(correct.mean()),
        "nll": float(-np.log(np.clip(mean[np.arange(n), y], 1e-12, 1)).mean()),
        "brier": float(np.square(mean-onehot).sum(1).mean()), "ece_15_bins": float(ece),
        "mean_predictive_entropy_nats": float(h.mean()),
        "mean_expected_entropy_nats": float(eh.mean()),
        "mean_mutual_information_nats": float(mi.mean()),
        "mean_max_probability": float(conf.mean()),
        "scores": {"predictive_entropy": h, "mutual_information": mi,
                   "one_minus_max_probability": 1-conf},
        "probs_mean": mean,
    }

def auc(id_s, ood_s):
    s = np.r_[id_s, ood_s].astype(float); y = np.r_[np.zeros(len(id_s)), np.ones(len(ood_s))]
    order = np.argsort(s, kind="mergesort"); ranks = np.empty(len(s)); i = 0
    while i < len(order):
        j = i+1
        while j < len(order) and s[order[j]] == s[order[i]]: j += 1
        ranks[order[i:j]] = (i+1+j)/2; i = j
    n1, n0 = len(ood_s), len(id_s)
    return float((ranks[y == 1].sum() - n1*(n1+1)/2)/(n1*n0))

def average_precision(id_s, ood_s):
    y = np.r_[np.zeros(len(id_s), dtype=int), np.ones(len(ood_s), dtype=int)]
    order = np.argsort(-np.r_[id_s, ood_s], kind="mergesort")
    ys = y[order]; return float(((np.cumsum(ys)/np.arange(1, len(ys)+1))*ys).sum()/ys.sum())

def detection(id_s, ood_s):
    threshold = float(np.quantile(ood_s, 0.05))
    return {"auroc_ood_positive": auc(id_s, ood_s),
            "average_precision_ood_positive": average_precision(id_s, ood_s),
            "fpr_at_95_tpr": float((id_s >= threshold).mean()),
            "id_score_mean": float(id_s.mean()), "ood_score_mean": float(ood_s.mean()),
            "threshold_at_95_tpr": threshold}

def run_seed(args, seed, manifest_sha, fashion_raw, mnist_raw):
    ckpt_path = Path(args.checkpoint_template.format(dataset="fashion-mnist", seed=seed))
    torch.serialization.add_safe_globals([type(torch.__version__)])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {}); protocol = checkpoint_split_protocol(ckpt)
    if cfg.get("dataset", "").casefold() not in {"fashion-mnist", "fashionmnist"} or cfg.get("seed") != seed:
        raise ValueError(f"checkpoint dataset/seed incorrect: {ckpt_path}")
    if protocol["split_seed"] != 42 or protocol["val_size"] != 6000 or protocol["calib_size"] != 6000:
        raise ValueError(f"checkpoint split incorrect: {ckpt_path}")
    if protocol["manifest_sha256"] != manifest_sha:
        raise ValueError(f"checkpoint manifest SHA mismatch: {ckpt_path}")
    model = build_model("fashion-mnist", dropout_p=cfg["dropout_p"])
    model.load_state_dict(ckpt["model_state_dict"], strict=True); model.eval()
    out = Path(args.out_dir); conditions = {}; score_id = None
    specs = [("clean", 0)] + [(c, s) for c in ("gaussian_noise","rotation","contrast","blur") for s in (1,2,3)]
    for name, severity in specs:
        x, y = collect(FashionCondition(fashion_raw, name, severity, seed), args.batch_size, args.limit)
        p, seconds = mc(model, x, args.mc_passes, args.batch_size, seed)
        m = summarize(p, y); scores = m.pop("scores"); mean = m.pop("probs_mean")
        m["mc_forward_seconds"] = seconds; m["severity"] = severity
        key = name if severity == 0 else f"{name}_severity_{severity}"
        conditions[key] = m
        # Persist partial evidence after each completed condition so a runner
        # interruption never discards all previously computed OOD/shift metrics.
        partial = {"seed": seed, "mc_passes": args.mc_passes,
                   "checkpoint_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
                   "split_manifest_sha256": manifest_sha, "conditions": conditions}
        (out / f"seed-{seed}-ood-shift-progress.json").write_text(
            json.dumps(partial, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[seed {seed}] completed {key}: accuracy={m['accuracy']:.5f}, "
              f"NLL={m['nll']:.5f}, ECE15={m['ece_15_bins']:.5f}, "
              f"MI={m['mean_mutual_information_nats']:.5f}", flush=True)
        if name == "clean":
            score_id = scores
            np.savez_compressed(out/f"seed-{seed}-id-test-scores.npz",
                labels=y, probs_mean=mean, predictive_entropy=scores["predictive_entropy"],
                mutual_information=scores["mutual_information"])
    x_ood, _ = collect(OODDataset(mnist_raw), args.batch_size, args.limit)
    p_ood, seconds = mc(model, x_ood, args.mc_passes, args.batch_size, seed)
    mean_ood = p_ood.mean(0); h_ood = entropy(mean_ood)
    mi_ood = np.maximum(h_ood-entropy(p_ood).mean(0), 0)
    scores_ood = {"predictive_entropy": h_ood, "mutual_information": mi_ood,
                  "one_minus_max_probability": 1-mean_ood.max(1)}
    np.savez_compressed(out/f"seed-{seed}-mnist-ood-scores.npz",
        probs_mean=mean_ood, predictive_entropy=h_ood, mutual_information=mi_ood)
    conditions["mnist_ood"] = {
        "n": int(len(x_ood)), "mc_forward_seconds": seconds,
        "detection": {k: detection(score_id[k], scores_ood[k]) for k in score_id},
        "note": "MNIST labels are not compared to Fashion-MNIST classes; OOD detection only."
    }
    return {"seed": seed, "checkpoint": str(ckpt_path),
            "checkpoint_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
            "split_manifest_sha256": manifest_sha, "mc_passes": args.mc_passes,
            "architecture": "SimpleCNN", "conditions": conditions}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/raw"))
    p.add_argument("--indices", type=Path, required=True)
    p.add_argument("--checkpoint-template", default="results/checkpoints/baseline_aminata_{dataset}_seed{seed}.pt")
    p.add_argument("--seeds", type=int, nargs="+", default=[42,43,44])
    p.add_argument("--mc-passes", type=int, default=30)
    p.add_argument(
        "--campaign",
        default="originals-onedrive",
        choices=("originals-onedrive", "retrained-github"),
        help="identifie explicitement la provenance de la campagne",
    )
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--limit", type=int, default=None, help="smoke test only; not final")
    p.add_argument("--out-dir", type=Path, default=Path("results/ood-shift"))
    a = p.parse_args()
    # Keep CPU execution predictable on the two-vCPU GitHub-hosted runner.
    torch.set_num_threads(2)
    if a.mc_passes != 30: raise ValueError("final protocol requires exactly T=30")
    if a.limit is not None and a.limit <= 0: raise ValueError("--limit must be positive")
    manifest = json.loads(a.indices.read_text(encoding="utf-8"))
    if manifest.get("dataset","").casefold() != "fashion-mnist" or manifest.get("split_seed") != 42:
        raise ValueError("Fashion-MNIST split seed 42 manifest required")
    if manifest.get("split_sizes") != {"train":48000,"validation":6000,"calibration":6000}:
        raise ValueError("expected 48k/6k/6k stratified split")
    manifest_sha = hashlib.sha256(a.indices.read_bytes()).hexdigest()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    fashion = datasets.FashionMNIST(root=str(a.root), train=False, download=True, transform=None)
    mnist = datasets.MNIST(root=str(a.root), train=False, download=True, transform=None)
    rows = [run_seed(a,s,manifest_sha,fashion,mnist) for s in a.seeds]
    campaign_status = (
      "pending_seed42_provenance_confirmation"
      if a.campaign == "originals-onedrive"
      else "retrained_campaign_not_originals"
    )
    result = {"schema_version":1, "campaign":a.campaign, "status":campaign_status,
      "protocol":{"id":"Fashion-MNIST official test",
        "ood":"MNIST official test (semantic OOD; labels not compared)",
        "shifts":{"gaussian_noise_sigma":[0.08,0.16,0.24],"rotation_degrees":[10,20,30],
          "contrast_factor":[0.8,0.6,0.4],"gaussian_blur_sigma":[0.5,1.0,1.5]},
        "mc_passes":30,"ece_bins":15,"ood_scores":["predictive_entropy","mutual_information","one_minus_max_probability"]},
      "per_seed":rows,
      "warning":"A limited smoke test is not a final result. Confirm seed-42 original/derived checkpoint provenance."}
    path=a.out_dir/"ood_shift_summary.json"
    path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(f"OOD/shift summary: {path}")

if __name__ == "__main__": main()
