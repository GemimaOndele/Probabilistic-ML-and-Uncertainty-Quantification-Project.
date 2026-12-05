"""Plot train/validation loss and accuracy from an Aminata training history JSON."""
import argparse, json
from pathlib import Path
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument("history", help="results/aminata_train_<dataset>_seed42.json")
p.add_argument("--out", default="results/aminata_training_curves.png")
a=p.parse_args()
h=json.loads(Path(a.history).read_text(encoding="utf-8"))
epochs=[x["epoch"] for x in h["epochs"]]
for metric, ylabel in (("loss","Loss"),("accuracy","Accuracy")):
    fig,ax=plt.subplots(figsize=(7,4))
    ax.plot(epochs,[x["train"][metric] for x in h["epochs"]],marker="o",label="Train")
    ax.plot(epochs,[x["validation"][metric] for x in h["epochs"]],marker="o",label="Validation")
    ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel); ax.set_title(f"{ylabel}: train vs validation")
    ax.legend(); ax.grid(alpha=0.25); fig.tight_layout()
    suffix=metric
    out=Path(a.out)
    target=out.with_name(f"{out.stem}_{suffix}{out.suffix}")
    target.parent.mkdir(parents=True,exist_ok=True); fig.savefig(target,dpi=160); plt.close(fig)
    print(target)
