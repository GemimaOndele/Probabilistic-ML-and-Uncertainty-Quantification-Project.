import numpy as np
from scripts.run_ood_shift import auc, average_precision, detection


def test_perfect_ood_separation():
    id_scores = np.array([0.1, 0.2, 0.3])
    ood_scores = np.array([0.7, 0.8, 0.9])
    assert auc(id_scores, ood_scores) == 1.0
    assert average_precision(id_scores, ood_scores) == 1.0
    assert detection(id_scores, ood_scores)["fpr_at_95_tpr"] == 0.0


def test_ood_auc_ties_are_half():
    assert auc(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == 0.5
