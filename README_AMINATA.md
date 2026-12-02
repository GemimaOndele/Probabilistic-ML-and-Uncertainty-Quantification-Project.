# Aminata — Dataset & CNN baseline contribution

This is a **merge-ready contribution draft** for issues #5–#11. It does not replace
existing files in the repository. It adds a dataset module, EDA script, baseline
training script, tests, and a short methodology note.

## Before running
1. Confirm with the group that Fashion-MNIST is the final dataset.
2. Make sure the project has the model module from PR #34 (`src.models.cnn.build_model`).
3. Install project requirements, including PyTorch and torchvision.

## Run (PowerShell)
```powershell
python scripts/download_datasets.py --datasets fashion-mnist
python scripts/aminata_eda.py --dataset fashion-mnist
python -m pytest tests/test_aminata_splits.py -q
python scripts/aminata_train_baseline.py --dataset fashion-mnist --seed 42 --split-seed 42 --epochs 3
python scripts/aminata_train_baseline.py --dataset fashion-mnist --seed 43 --split-seed 42 --epochs 3
python scripts/aminata_train_baseline.py --dataset fashion-mnist --seed 44 --split-seed 42 --epochs 3
python scripts/plot_aminata_training.py results/aminata_train_fashion-mnist_seed42.json
foreach ($seed in 42,43,44) { python scripts/aminata_evaluate_baseline.py --dataset fashion-mnist --seed $seed --split-seed 42 }
python scripts/export_predictions.py --dataset fashion-mnist --indices results/splits/aminata_fashion-mnist_80-10-10_seed42.json --checkpoint-template 'results/checkpoints/baseline_aminata_{dataset}_seed{seed}.pt' --mc-passes 30
```

## Split protocol
Fashion-MNIST official training pool: 60,000 -> 48,000 train / 6,000 validation /
6,000 calibration, stratified by class. Official test: 10,000, untouched.
CIFAR-10 official training pool: 50,000 -> 40,000 / 5,000 / 5,000; official
test: 10,000. Split seed: 42.

**Important:** this contribution writes a new manifest with an exclusive-create
policy. If a manifest already exists with different content, choose a new path
rather than overwriting it. Final dataset/split choice must be team-approved.
