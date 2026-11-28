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
