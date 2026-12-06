import numpy as np
import torch
from torch import nn
from scripts.run_ood_shift import auc, average_precision, detection, mc


def test_perfect_ood_separation():
    id_scores = np.array([0.1, 0.2, 0.3])
    ood_scores = np.array([0.7, 0.8, 0.9])
    assert auc(id_scores, ood_scores) == 1.0
    assert average_precision(id_scores, ood_scores) == 1.0
    assert detection(id_scores, ood_scores)["fpr_at_95_tpr"] == 0.0


def test_ood_auc_ties_are_half():
    assert auc(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == 0.5


def test_vectorized_mc_dropout_shape_and_probabilities():
    torch.manual_seed(7)
    model = nn.Sequential(
        nn.Flatten(), nn.Linear(4, 8), nn.ReLU(), nn.Dropout(p=0.5), nn.Linear(8, 3)
    )
    x = torch.rand(5, 1, 2, 2)
    probs, _ = mc(model, x, t=4, batch=2, seed=13)
    assert probs.shape == (4, 5, 3)
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-6)
    assert np.isfinite(probs).all()
