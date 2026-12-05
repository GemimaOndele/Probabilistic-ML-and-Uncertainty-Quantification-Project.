import numpy as np
import pytest

from scripts.visualiser_incertitude import load_mc_archive


@pytest.mark.parametrize("probability_key", ["mc_probs", "probs_mc"])
def test_visualisation_lit_les_archives_mc_des_deux_contrats(
    tmp_path, probability_key
):
    path = tmp_path / "predictions.npz"
    probabilities = np.full((2, 3, 10), 0.1, dtype=np.float32)
    np.savez(path, **{probability_key: probabilities}, labels=np.array([0, 1, 2]))

    loaded, labels = load_mc_archive(path)

    np.testing.assert_array_equal(loaded, probabilities)
    np.testing.assert_array_equal(labels, [0, 1, 2])


def test_visualisation_refuse_les_cles_de_probabilites_ambigues(tmp_path):
    path = tmp_path / "predictions.npz"
    probabilities = np.full((2, 3, 10), 0.1, dtype=np.float32)
    np.savez(path, mc_probs=probabilities, probs_mc=probabilities, labels=[0, 1, 2])

    with pytest.raises(ValueError, match="archive MC invalide"):
        load_mc_archive(path)
