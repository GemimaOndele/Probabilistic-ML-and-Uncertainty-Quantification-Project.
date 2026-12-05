"""Executed by check_cross_branch.py inside a temporary combination of sources."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from src.models.cnn import build_model
from src.uncertainty.mc_dropout import predict_mc
from src.evaluation.metrics import evaluate_mc
from experiment.artifacts import validate_pair
from experiment.evaluate import evaluate_archives


def test_cnn_mc_to_metrics_and_calibration(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = build_model('fashion-mnist')
    model.eval()
    x = torch.randn(12, 1, 28, 28)
    original_modes = {name: m.training for name, m in model.named_modules()}
    batchnorm = {name: m.running_mean.clone() for name, m in model.named_modules()
                 if isinstance(m, torch.nn.BatchNorm2d)}
    mc = predict_mc(model, x, num_samples=3, batch_size=4)
    assert mc.shape == (3, 12, 10)
    assert original_modes == {name: m.training for name, m in model.named_modules()}
    for name, m in model.named_modules():
        if name in batchnorm:
            torch.testing.assert_close(m.running_mean, batchnorm[name])
    assert not np.allclose(mc[0], mc[1])
    with torch.no_grad():
        labels = model(x).argmax(-1).numpy()
    for split, sl in [('cal', slice(0,6)), ('test', slice(6,12))]:
        np.savez_compressed(tmp_path/f'{split}.npz', probs_mc=mc[:,sl], labels=labels[sl],
                            sample_ids=np.array([f'synthetic:{i}' for i in range(12)])[sl])
    cal, test = tmp_path/'cal.npz', tmp_path/'test.npz'
    assert validate_pair(cal, test)['overlap'] == 0
    meta = {'dataset':'Fashion-MNIST', 'method':'mc_dropout', 'class_names':[str(i) for i in range(10)],
            'checkpoint_id':'synthetic-untrained-fixture', 'training_seed':42, 'split_seed':42}
    path = tmp_path/'metadata.json'; path.write_text(json.dumps(meta))
    output = tmp_path/'evaluation'
    result = evaluate_archives(cal, test, path, output)
    assert result['conformal']['enabled'] is False
    assert result['test_raw']['accuracy'] == evaluate_mc(mc[:,6:], labels[6:])['accuracy']
    assert result['temperature_scaling']['temperature'] > 0
    assert json.loads((output/'metrics.json').read_text())['status'] == 'evaluated_predictions'
    assert (output/'metrics.csv').exists() and (output/'comparison.md').exists()
    with pytest.raises(FileExistsError):
        evaluate_archives(cal, test, path, output)
    np.savez_compressed(test, probs_mc=mc[:,6:], labels=labels[6:],
                        sample_ids=np.array([f'synthetic:{i}' for i in range(6)]))
    with pytest.raises(ValueError, match='overlap'):
        evaluate_archives(cal, test, path, tmp_path/'bad')
    assert not (tmp_path/'bad').exists()


def test_temperature_depends_on_calibration_only(tmp_path):
    cal = tmp_path/'cal.npz'; test = tmp_path/'test.npz'
    np.savez_compressed(cal, logits=[[3.,0.],[0.,3.],[1.,0.],[0.,1.]], labels=[0,1,1,0],
                        sample_ids=['train:1','train:2','train:3','train:4'])
    np.savez_compressed(test, logits=[[2.,0.],[0.,2.]], labels=[0,1], sample_ids=['test:1','test:2'])
    meta={'dataset':'Fashion-MNIST','method':'deterministic','class_names':['a','b'],
          'checkpoint_id':'synthetic-fixture','training_seed':42,'split_seed':42}
    metadata = tmp_path/'metadata.json'; metadata.write_text(json.dumps(meta))
    first = evaluate_archives(cal,test,metadata,tmp_path/'first')
    np.savez_compressed(test, logits=[[2.,0.],[0.,2.]], labels=[1,0], sample_ids=['test:1','test:2'])
    second = evaluate_archives(cal,test,metadata,tmp_path/'second')
    assert first['temperature_scaling'] == second['temperature_scaling']
    assert first['test_raw']['accuracy'] == 1
    assert second['test_raw']['accuracy'] == 0
    assert first['test_raw']['mean_mutual_information'] is None


def test_real_batch_evaluation_on_synthetic_archives(tmp_path):
    from experiment.batch import run_batch
    cfg={'schema_version':1,'dataset':'Fashion-MNIST','split_seed':42,'training_seeds':[42],
         'train_pool_fractions':{'train':.8,'validation':.1,'calibration':.1},
         'preserve_official_test':True,'mc_passes':2,'ece_bins':15,'device':'cpu'}
    runs=[]
    for method in ('deterministic','mc_dropout'):
        meta={'dataset':cfg['dataset'],'split_seed':42,'training_seed':42,'method':method,
              'class_names':['a','b'],'checkpoint_id':'synthetic-common'}
        path=tmp_path/(method+'.json'); path.write_text(json.dumps(meta))
        run={'metadata':path.name}
        p=np.array([[.9,.1],[.2,.8],[.8,.2],[.4,.6]])
        for split in ('calibration','test'):
            path=tmp_path/(method+'-'+split+'.npz')
            args={'probs':p} if method=='deterministic' else {'mc_probs':np.stack([p,p])}
            np.savez(path,**args,labels=[0,1,1,1],sample_ids=[split+':'+str(i) for i in range(4)])
            run[split]=path.name
        runs.append(run)
    manifest=tmp_path/'manifest.json'; manifest.write_text(json.dumps({'schema_version':1,'runs':runs}))
    output=tmp_path/'batch'
    result=run_batch(cfg,manifest,output)
    assert result['runs']==2
    assert result['summary']['test_raw']['accuracy']['paired_delta_mc_minus_det']['mean']==0
    assert (output/'seed-42-mc_dropout'/'metrics.json').exists()
    assert (output/'summary.json').exists()
    assert result['uncertainty']['mc_dropout']['test_raw']['mean_mutual_information']['mean'] == 0
    assert result['timing']['status'] == 'not_provided'


def test_single_pass_stochastic_archive_rejected(tmp_path):
    p=np.array([[[.7,.3],[.2,.8]]])
    for split in ("cal","test"):
        np.savez(tmp_path/f"{split}.npz",mc_probs=p,labels=[0,1],sample_ids=[split+":0",split+":1"])
    meta={"dataset":"Fashion-MNIST","class_names":["a","b"],"checkpoint_id":"synthetic","training_seed":42,"split_seed":42,"method":"mc_dropout"}
    path=tmp_path/"meta.json"; path.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match="pass counts"):
        evaluate_archives(tmp_path/"cal.npz",tmp_path/"test.npz",path,tmp_path/"out")
