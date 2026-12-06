import json
from pathlib import Path
import numpy as np
import pytest
from experiment import batch

def fixture(tmp_path):
    cfg={"schema_version":1,"dataset":"Fashion-MNIST","split_seed":42,"training_seeds":[42,43],
         "train_pool_fractions":{"train":.8,"validation":.1,"calibration":.1},
         "preserve_official_test":True,"mc_passes":2,"ece_bins":15,"device":"cpu"}
    runs=[]
    for seed in cfg["training_seeds"]:
        for method in batch.METHODS:
            prefix=f"{seed}-{method}"
            meta={"dataset":cfg["dataset"],"split_seed":42,"training_seed":seed,
                  "method":method,"class_names":["a","b"],"checkpoint_id":f"checkpoint-{seed}"}
            m=tmp_path/f"{prefix}.json"; m.write_text(json.dumps(meta))
            row={"metadata":m.name}
            for split in ("calibration","test"):
                p=tmp_path/f"{prefix}-{split}.npz"
                probs=np.array([[.7,.3],[.2,.8]])
                if method=="mc_dropout":
                    np.savez(p,mc_probs=np.stack([probs,probs]),labels=[0,1],sample_ids=[split+":0",split+":1"])
                else:
                    np.savez(p,probs=probs,labels=[0,1],sample_ids=[split+":0",split+":1"])
                row[split]=p.name
            runs.append(row)
    path=tmp_path/"manifest.json"
    path.write_text(json.dumps({"schema_version":1,"runs":runs}))
    return cfg,path,runs

def test_complete_batch(tmp_path,monkeypatch):
    cfg,path,runs=fixture(tmp_path)
    def evaluate(cal,test,meta,output):
        method=json.loads(meta.read_text())["method"]
        v=.8 if method=="deterministic" else .9
        return {k:{m:v for m in batch.METRICS} for k in ("test_raw","test_calibrated")}
    monkeypatch.setattr(batch,"evaluate_archives",evaluate)
    result=batch.run_batch(cfg,path,tmp_path/"out")
    assert result["runs"]==4
    assert result["summary"]["test_raw"]["accuracy"]["paired_delta_mc_minus_det"]["mean"]==pytest.approx(.1)
    assert (tmp_path/"out/summary.json").exists()
    with pytest.raises(FileExistsError):
        batch.run_batch(cfg,path,tmp_path/"out")

def test_incomplete_and_duplicate(tmp_path):
    cfg,path,runs=fixture(tmp_path)
    for invalid in (runs[:-1],runs+[runs[0]]):
        path.write_text(json.dumps({"schema_version":1,"runs":invalid}))
        with pytest.raises(ValueError):
            batch.prepare(cfg,path)

def test_checkpoint_mismatch(tmp_path):
    cfg,path,runs=fixture(tmp_path)
    m=tmp_path/runs[1]["metadata"]; meta=json.loads(m.read_text())
    meta["checkpoint_id"]="other"; m.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match="checkpoint"):
        batch.prepare(cfg,path)

def test_wrong_ids(tmp_path):
    cfg,path,runs=fixture(tmp_path)
    np.savez(tmp_path/runs[1]["test"],mc_probs=np.array([[[.7,.3],[.2,.8]]]*2),
             labels=[0,1],sample_ids=["other:0","other:1"])
    with pytest.raises(ValueError,match="sample IDs"):
        batch.prepare(cfg,path)

def test_dataset_pending(tmp_path):
    cfg,path,runs=fixture(tmp_path); cfg["dataset"]=None
    with pytest.raises(ValueError,match="dataset"):
        batch.prepare(cfg,path)


def test_checkpoint_reused_between_seeds(tmp_path):
    cfg,path,runs=fixture(tmp_path)
    for row in runs[2:]:
        p=tmp_path/row["metadata"]
        meta=json.loads(p.read_text()); meta["checkpoint_id"]="checkpoint-42"; p.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match="reused"):
        batch.prepare(cfg,path)

def test_manifest_hash_verification(tmp_path):
    import hashlib
    cfg,path,runs=fixture(tmp_path)
    for row in runs:
        row["sha256"]={split:hashlib.sha256((tmp_path/row[split]).read_bytes()).hexdigest() for split in ("calibration","test")}
    path.write_text(json.dumps({"schema_version":1,"runs":runs}))
    assert len(batch.prepare(cfg,path))==4
    runs[0]["sha256"]["test"]="0"*64
    path.write_text(json.dumps({"schema_version":1,"runs":runs}))
    with pytest.raises(ValueError,match="SHA-256 mismatch"):
        batch.prepare(cfg,path)

def test_mc_passes_must_exceed_one(tmp_path):
    cfg,path,_=fixture(tmp_path); cfg["mc_passes"]=1
    with pytest.raises(ValueError,match="mc_passes"):
        batch.prepare(cfg,path)


def test_uncertainty_undefined_groups_not_zero():
    rows = {}
    for seed,wrong in ((42,.3),(43,float("nan"))):
        rows[seed,"mc_dropout"]={v:{"mean_mutual_information":.1,"mean_mutual_information_correct":.05,
          "mean_mutual_information_wrong":wrong} for v in ("test_raw","test_calibrated")}
    res=batch.summarize_uncertainty(rows,[42,43])
    assert res["deterministic"]=="not_estimated"
    wrong=res["mc_dropout"]["test_raw"]["mean_mutual_information_wrong"]
    assert wrong=={"mean":.3,"sample_std":None,"seeds_defined":1,"seeds_total":2}

def test_timing_validation_and_pairing(tmp_path):
    cfg,path,runs=fixture(tmp_path)
    jobs=batch.prepare(cfg,path)
    timing={}
    for seed in cfg["training_seeds"]:
        timing[str(seed)]={"test":{method:{"seconds":2. if method=="deterministic" else 6.,
            "examples":2,"stochastic_passes":1 if method=="deterministic" else 2,"batch_size":2,
            "scope":"model_forward_only_excludes_loading_batching_transfer_and_warmup",
            "device":"cpu","warmup_excluded":True} for method in batch.METHODS}}
    result=batch.summarize_timing(timing,cfg,jobs)
    assert result["paired_ratio_mc_over_det"]["mean"]==3
    assert result["deterministic"]["mean"]==1
    assert result["status"].startswith("producer_reported")
    timing["43"]["test"]["mc_dropout"]["batch_size"]=4
    with pytest.raises(ValueError,match="context"):
        batch.summarize_timing(timing,cfg,jobs)
    timing["43"]["test"]["mc_dropout"]["batch_size"]=2
    timing["43"]["test"]["mc_dropout"]["stochastic_passes"]=3
    with pytest.raises(ValueError,match="protocol"):
        batch.summarize_timing(timing,cfg,jobs)


@pytest.mark.parametrize("kind", ["parent", "absolute", "symlink"])
def test_archive_paths_confined(tmp_path, kind):
    folder = tmp_path / "manifest"; folder.mkdir()
    cfg,path,runs = fixture(folder)
    outside = tmp_path / "outside.json"
    outside.write_bytes((folder/runs[0]["metadata"]).read_bytes())
    if kind == "parent":
        runs[0]["metadata"] = "../outside.json"
    elif kind == "absolute":
        runs[0]["metadata"] = str(outside)
    else:
        (folder/"link.json").symlink_to(outside)
        runs[0]["metadata"] = "link.json"
    path.write_text(json.dumps({"schema_version":1,"runs":runs}))
    with pytest.raises(ValueError,match="inside manifest"):
        batch.prepare(cfg,path)

def test_failed_batch_is_not_published_and_can_retry(tmp_path, monkeypatch):
    cfg,path,runs = fixture(tmp_path)
    output = tmp_path/"out"
    calls = []
    def evaluate(cal,test,meta,target):
        target.mkdir()
        (target/"partial.txt").write_text("test")
        calls.append(target)
        if len(calls)==2:
            raise RuntimeError("injected failure")
        return {k:{m:.8 for m in batch.METRICS} for k in ("test_raw","test_calibrated")}
    monkeypatch.setattr(batch,"evaluate_archives",evaluate)
    with pytest.raises(RuntimeError,match="injected"):
        batch.run_batch(cfg,path,output)
    assert not output.exists()
    assert not list(tmp_path.glob(".pml-batch-*"))
    assert batch.run_batch(cfg,path,output)["runs"]==4
    assert (output/"summary.json").is_file()
    assert not list(tmp_path.glob(".pml-batch-*"))
