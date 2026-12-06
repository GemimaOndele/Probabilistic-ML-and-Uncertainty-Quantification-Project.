import json
import numpy as np
import pytest
from experiment.demo import build_demo, prediction_summary


def test_summary_disagreement_and_one_pass():
    p=np.array([[[.9,.1]],[[.1,.9]]])
    mean,entropy,mi,passes=prediction_summary({'mc_probs':p})
    assert passes==2
    np.testing.assert_allclose(mean,[[.5,.5]])
    assert entropy[0]==pytest.approx(np.log(2))
    assert mi[0]>.3
    assert prediction_summary({'probs':mean})[2] is None


def test_demo_marks_synthetic_and_escapes_class_names(tmp_path):
    source=tmp_path/'predictions.npz'
    np.savez(source,probs=[[.9,.1]],labels=[1],sample_ids=['<img onerror="alert(1)">'])
    metadata=tmp_path/'metadata.json'
    metadata.write_text(json.dumps({'class_names':['<script>alert(1)</script>','B'], 'dataset':'__ROWS__'}))
    output=tmp_path/'demo.html'
    build_demo(source,output,metadata=metadata,synthetic=True)
    html=output.read_text()
    assert 'Données synthétiques' in html
    assert '<script>alert(1)</script>' not in html
    assert '&lt;script&gt;' in html
    assert 'data-wrong="1"' in html
    assert 'Non estimée' in html
    with pytest.raises(FileExistsError):
        build_demo(source,output)


def test_image_identity_mismatch_fails_before_output(tmp_path):
    pytest.importorskip('PIL')
    predictions=tmp_path/'predictions.npz';images=tmp_path/'images.npz';output=tmp_path/'demo.html'
    np.savez(predictions,probs=[[.7,.3]],sample_ids=['test:1'])
    np.savez(images,images=np.zeros((1,4,4)),sample_ids=['test:2'])
    with pytest.raises(ValueError,match='order'):
        build_demo(predictions,output,images=images)
    assert not output.exists()
