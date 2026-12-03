"""Cross-team contract check, executed only in the scientific overlay."""
import numpy as np
import pytest
import torch
from torch.utils.data import Dataset
from torchvision import datasets
from src.data.aminata_dataset import build_datasets, manifest_sha256
from src.data.splits import make_splits
from src.models.cnn import build_model
from src.models.aminata_legacy_cnn import build_model as legacy_model
from experiment.preflight import load_indices, check_targets

def test_baseline_manifest_to_probabilistic_and_preflight(tmp_path,monkeypatch):
    class FakeFashion(Dataset):
        def __init__(self,root,train,download=False,transform=None):
            self.targets=np.repeat(np.arange(10,dtype=np.int64),6000 if train else 1000)
        def __len__(self): return len(self.targets)
        def __getitem__(self,index): return torch.zeros(1,28,28),int(self.targets[index])
    monkeypatch.setattr(datasets,"FashionMNIST",FakeFashion)
    path=tmp_path/"indices.json"
    produced,_=build_datasets("fashion-mnist",root=tmp_path,download=False,manifest_path=path)
    indices,digest=load_indices(path)
    assert digest==manifest_sha256(path)
    counts=check_targets(indices,np.asarray(produced["train"].dataset.targets),np.asarray(produced["test"].targets))
    assert counts["calibration"]==[600]*10
    consumed=make_splits("fashion-mnist",root=str(tmp_path),indices_path=path,load_indices=True,expected_indices_sha256=digest)
    for name in ("train","validation","calibration"):
        assert consumed[name].indices==produced[name].indices
    common=build_model("fashion-mnist")
    common.load_state_dict(build_model("fashion-mnist").state_dict(),strict=True)
    with pytest.raises(RuntimeError):
        common.load_state_dict(legacy_model("fashion-mnist").state_dict(),strict=True)
