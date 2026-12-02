"""Regression cases found while reviewing PR #35."""
import numpy as np
import pytest
from src.evaluation._utils import check_mc_probs, check_probs
from src.evaluation.calibration import TemperatureScaler
from src.evaluation.conformal import SplitConformalClassifier
from src.evaluation.evaluate import load_predictions, run


@pytest.mark.parametrize('method', ['lac','aps'])
def test_tiny_calibration_requires_all_classes(method):
    model = SplitConformalClassifier(alpha=.01, method=method).fit([[.6,.4],[.7,.3],[.8,.2]],[0,0,0])
    assert np.isinf(model.qhat)
    assert model.predict_sets([[.01,.99],[.99,.01]]).all()


def test_exact_conformal_rank():
    p = np.array([[.9,.1],[.8,.2],[.7,.3],[.6,.4],[.5,.5]])
    cp = SplitConformalClassifier(alpha=.5).fit(p, [0]*5)
    assert cp.qhat == pytest.approx(.3)  # ceil((5+1)*.5) = third score


@pytest.mark.parametrize('p', [
    [[[-.1,1.1]]], [[[float('nan'),.5]]], [[[float('inf'),0]]],
    np.empty((0,2,2)), np.empty((1,0,2)), [[[1.]]], [[[.2,.2]]],
])
def test_invalid_mc_probabilities_rejected_without_clipping(p):
    with pytest.raises(ValueError):
        check_mc_probs(p)


@pytest.mark.parametrize('labels', [[.5,1.0], [[0],[1]], [True,False]])
def test_noninteger_or_nonvector_labels_rejected(labels):
    with pytest.raises(ValueError):
        check_probs([[.6,.4],[.4,.6]], labels)
    with pytest.raises(ValueError):
        TemperatureScaler().fit([[2.,0.],[0.,2.]], labels)


def test_producer_legacy_key_and_ambiguous_keys(tmp_path):
    path=tmp_path/'legacy.npz'
    p=np.array([[[.6,.4],[.2,.8]]])
    np.savez(path,probs_mc=p,labels=[0,1])
    np.testing.assert_array_equal(load_predictions(path)['mc_probs'],p)
    np.savez(path,probs_mc=p,mc_probs=p,labels=[0,1])
    with pytest.raises(ValueError,match='exactly one'):
        load_predictions(path)


def _archives(tmp_path):
    paths=[]
    for name,offset in [('temperature',0),('test',10),('conformal',20)]:
        path=tmp_path/f'{name}.npz'
        np.savez(path,probs=[[.7,.3],[.2,.8],[.6,.4],[.3,.7]],labels=[0,1,1,0],
                 sample_ids=[f'sample:{i+offset}' for i in range(4)])
        paths.append(path)
    return paths


def test_independent_conformal_is_explicit_and_temperature_frozen(tmp_path):
    cal,test,cp=_archives(tmp_path)
    default=run('baseline','synthetic',42,cal,test,out_dir=tmp_path/'default')
    assert default['conformal'] is None
    first=run('baseline','synthetic',42,cal,test,out_dir=tmp_path/'enabled',conformal_path=cp)
    assert set(first['conformal'])=={'lac','aps'}
    assert first['sample_identity_checked'] is True
    assert first['temperature_scaling']==default['temperature_scaling']
    # Neither conformal-calibration labels nor test labels can refit temperature.
    np.savez(cp,probs=[[.7,.3],[.2,.8],[.6,.4],[.3,.7]],labels=[1,0,0,1],
             sample_ids=[f'sample:{i+20}' for i in range(4)])
    second=run('baseline','synthetic',42,cal,test,out_dir=tmp_path/'changed',conformal_path=cp)
    assert first['temperature_scaling']==second['temperature_scaling']


def test_overlapping_conformal_calibration_rejected_before_outputs(tmp_path):
    cal,test,_=_archives(tmp_path)
    with pytest.raises(ValueError,match='overlap'):
        run('baseline','synthetic',42,cal,test,out_dir=tmp_path/'bad',conformal_path=cal)
    assert not (tmp_path/'bad').exists()


def test_missing_identities_cannot_claim_independent_conformal(tmp_path):
    cal,test,cp=_archives(tmp_path)
    np.savez(cp,probs=[[.7,.3]],labels=[0])
    with pytest.raises(ValueError,match='sample_ids'):
        run('baseline','synthetic',42,cal,test,out_dir=tmp_path/'bad',conformal_path=cp)
    assert not (tmp_path/'bad').exists()


def test_no_output_overwrite_between_runs(tmp_path):
    cal,test,_=_archives(tmp_path)
    output=tmp_path/'shared'
    run('baseline','synthetic',42,cal,test,out_dir=output)
    original=(output/'baseline_metrics.json').read_bytes()
    with pytest.raises(FileExistsError):
        run('baseline','synthetic',43,cal,test,out_dir=output)
    assert (output/'baseline_metrics.json').read_bytes()==original


@pytest.mark.parametrize('n_bins',[0,-1,True,2.5])
def test_invalid_bin_counts_rejected(n_bins):
    from src.evaluation.metrics import expected_calibration_error
    with pytest.raises(ValueError,match='n_bins'):
        expected_calibration_error([[.5,.5]],[0],n_bins)


# --- Revue d'Elias (PR #35) -------------------------------------------------
def test_shift_rejects_float_labels_instead_of_truncating():
    import numpy as np
    import pytest
    from src.evaluation.shift import evaluate_under_shift

    x = np.zeros((2, 1, 4, 4))
    with pytest.raises(ValueError):
        evaluate_under_shift(lambda im: np.full((len(im), 2), 0.5), x,
                             np.array([0.5, 1.9]), perturbations=(), severities=())


def test_variation_ratio_counts_mode_votes():
    import numpy as np
    from src.evaluation.metrics import uncertainty_decomposition, variation_ratio

    a, b = [0.6, 0.4], [0.4, 0.6]
    mc = np.array([[a], [a], [a], [b]])  # 3 votes classe 0, 1 vote classe 1
    np.testing.assert_allclose(variation_ratio(mc), [0.25])
    dec = uncertainty_decomposition(mc)
    np.testing.assert_allclose(dec["variation_ratio"], [0.25])
    assert not np.isclose(dec["variation_ratio"][0], 1 - dec["max_prob"][0])
    np.testing.assert_allclose(variation_ratio(np.array([a, b])), [0.0, 0.0])  # déterministe


def test_infinite_threshold_exported_explicitly(tmp_path):
    import json
    from src.evaluation.report import save_json

    js = save_json({"qhat": float("inf"), "neg": float("-inf")}, tmp_path / "x.json")
    assert json.loads(js.read_text()) == {"qhat": "inf", "neg": "-inf"}


def test_empty_inputs_rejected():
    import numpy as np
    import pytest
    from src.evaluation import cost, ood

    with pytest.raises(ValueError):
        ood.auroc([], [0.5])
    with pytest.raises(ValueError):
        cost.benchmark_inference(lambda x: x, np.ones(0))


def test_pipeline_exports_ood_raw_and_ts_and_conformal_in_csv(tmp_path):
    import csv
    import numpy as np
    from src.evaluation._utils import softmax
    from src.evaluation.evaluate import run

    def split(n, seed, prefix):
        r = np.random.default_rng(seed)
        z = r.normal(0, 1.5, (n, 4))
        y = np.array([r.choice(4, p=row) for row in softmax(z)])
        mc = np.stack([softmax(3 * z + r.normal(0, 0.5, z.shape)) for _ in range(3)])
        ids = np.array([f"{prefix}{i}" for i in range(n)])
        return mc, y, ids

    for name, (n, seed) in {"cal": (300, 1), "cp": (300, 2), "test": (300, 3)}.items():
        mc, y, ids = split(n, seed, name)
        np.savez(tmp_path / f"{name}.npz", mc_probs=mc, labels=y, sample_ids=ids)
    rng = np.random.default_rng(4)
    np.savez(tmp_path / "ood.npz", mc_probs=rng.dirichlet(np.ones(4), size=(3, 100)))
    res = run("mc", "toy", 0, tmp_path / "cal.npz", tmp_path / "test.npz",
              tmp_path / "ood.npz", tmp_path / "out", conformal_path=tmp_path / "cp.npz")
    assert set(res["ood"]) == {"raw", "temperature_scaled"}
    with open(tmp_path / "out" / "mc_metrics.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["ood_mutual_information_auroc"] and rows[1]["ood_mutual_information_auroc"]
    assert rows[1]["conformal_lac_coverage"] and rows[1]["conformal_aps_mean_set_size"]
    assert rows[0]["conformal_lac_coverage"] == ""


def test_comparison_table_shows_ood_and_conformal_columns(tmp_path):
    """Revue d'Elias (PR #35, 2e passe) : le tableau Markdown doit montrer ood_* et conformal_*."""
    import numpy as np
    from src.evaluation._utils import softmax
    from src.evaluation.evaluate import run
    from src.evaluation.report import comparison_table

    def split(n, seed, prefix):
        r = np.random.default_rng(seed)
        z = r.normal(0, 1.5, (n, 4))
        y = np.array([r.choice(4, p=row) for row in softmax(z)])
        mc = np.stack([softmax(3 * z + r.normal(0, 0.5, z.shape)) for _ in range(3)])
        return mc, y, np.array([f"{prefix}{i}" for i in range(n)])

    for name, seed in {"cal": 1, "cp": 2, "test": 3}.items():
        mc, y, ids = split(200, seed, name)
        np.savez(tmp_path / f"{name}.npz", mc_probs=mc, labels=y, sample_ids=ids)
    np.savez(tmp_path / "ood.npz",
             mc_probs=np.random.default_rng(4).dirichlet(np.ones(4), size=(3, 80)))
    res = run("mc", "toy", 0, tmp_path / "cal.npz", tmp_path / "test.npz",
              tmp_path / "ood.npz", tmp_path / "out", conformal_path=tmp_path / "cp.npz")
    header = res["table"].splitlines()[0]
    for col in ("ood_mutual_information_auroc", "ood_max_prob_fpr95",
                "conformal_lac_coverage", "conformal_aps_mean_set_size"):
        assert col in header

    rec = {"method": "m", "split": "test", "accuracy": 0.9, "ood_x_auroc": 0.8,
           "conformal_lac_qhat": float("inf")}
    full = comparison_table([rec])
    assert "ood_x_auroc" in full and "| inf |" in full
    assert "ood_x_auroc" not in comparison_table([rec], extra_prefixes=())
