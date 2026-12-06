import json
import numpy as np
import pytest
from experiment import preflight


@pytest.fixture
def split_fixture(tmp_path):
    # Synthetic balanced targets and full-size index lists; not downloaded images.
    train = np.tile(np.arange(10,dtype=np.int64),6000)
    test = np.tile(np.arange(10,dtype=np.int64),1000)
    obj = {"dataset":"fashion-mnist","seed":42,"sizes":dict(preflight.SIZES),
           "indices":{"train":list(range(48000)),"validation":list(range(48000,54000)),
                      "calibration":list(range(54000,60000))}}
    path=tmp_path/"indices.json"
    path.write_text(json.dumps(obj))
    return path,obj,train,test


def test_full_size_balanced_structure(split_fixture):
    path,obj,train,test=split_fixture
    indices,digest=preflight.load_indices(path)
    assert len(digest)==64
    counts=preflight.check_targets(indices,train,test)
    assert counts["train"]==[4800]*10
    assert counts["calibration"]==[600]*10
    assert counts["test"]==[1000]*10


@pytest.mark.parametrize("kind",["size","duplicate","overlap","range","fractional","seed","test"])
def test_invalid_indices(split_fixture,kind):
    path,obj,_,_=split_fixture
    v=obj["indices"]["validation"]
    if kind=="size": v.pop()
    elif kind=="duplicate": v[0]=v[1]
    elif kind=="overlap": v[0]=0
    elif kind=="range": v[0]=60000
    elif kind=="fractional": v[0]=48000.5
    elif kind=="seed": obj["seed"]=43
    elif kind=="test": obj["indices"]["test"]=list(reversed(range(10000)))
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        preflight.load_indices(path)


def test_wrong_stratification(split_fixture):
    path,obj,train,test=split_fixture
    indices,_=preflight.load_indices(path)
    # Swap labels across splits; global class totals remain unchanged.
    train[0],train[48001]=train[48001],train[0]
    with pytest.raises(ValueError,match="stratification"):
        preflight.check_targets(indices,train,test)


def test_indices_only_cli(split_fixture,capsys):
    path,*_=split_fixture
    assert preflight.main(["--indices",str(path)])==0
    result=json.loads(capsys.readouterr().out)
    assert result["stratification"]=="not_checked"
    assert result["scientific_status"]=="not_validated"


def test_reject_provisional_configuration(split_fixture):
    path,obj,train,test=split_fixture
    indices,digest=preflight.load_indices(path)
    with pytest.raises(ValueError,match="configuration"):
        preflight.check_archives({"dataset":None},"missing",indices,digest,train,test)


def test_archive_identity_and_provenance(split_fixture,tmp_path,monkeypatch):
    path,obj,train,test=split_fixture
    indices,digest=preflight.load_indices(path)
    cfg={"dataset":"Fashion-MNIST","split_seed":42,"training_seeds":[42,43,44],
         "mc_passes":30,"train_pool_fractions":{"train":.8,"validation":.1,"calibration":.1},
         "preserve_official_test":True}
    meta=tmp_path/"meta.json"
    payload={"class_names":preflight.CLASSES,"provenance":{"split_indices_sha256":digest}}
    meta.write_text(json.dumps(payload))
    monkeypatch.setattr(preflight,"prepare",lambda c,m:[((42,"deterministic"),{"metadata":meta,"calibration":"calibration","test":"test"})])
    def read(split):
        ix=indices[split]
        return {"sample_ids":np.array([f"Fashion-MNIST:{split}:{i:06d}" for i in ix]),
                "labels":(train if split=="calibration" else test)[ix]}
    monkeypatch.setattr(preflight,"read_predictions",read)
    assert preflight.check_archives(cfg,"unused",indices,digest,train,test)==1
    def wrong(split):
        row=read(split); row["sample_ids"]=row["sample_ids"][::-1]; return row
    monkeypatch.setattr(preflight,"read_predictions",wrong)
    with pytest.raises(ValueError,match="identity"):
        preflight.check_archives(cfg,"unused",indices,digest,train,test)
    payload["provenance"]["split_indices_sha256"]="0"*64
    meta.write_text(json.dumps(payload))
    with pytest.raises(ValueError,match="hash"):
        preflight.check_archives(cfg,"unused",indices,digest,train,test)
