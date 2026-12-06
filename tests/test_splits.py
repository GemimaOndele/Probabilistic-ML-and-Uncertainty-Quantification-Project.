import json

import numpy as np
import pytest
from torch.utils.data import Dataset

from src.data import splits


class LabelledDataset(Dataset):
    def __init__(self, targets):
        self.targets = targets

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return index, int(self.targets[index])


def _official_manifest(path):
    targets = np.repeat(np.arange(10, dtype=np.int64), 6000)
    test_targets = np.repeat(np.arange(10, dtype=np.int64), 1000)
    indices = {"train": [], "validation": [], "calibration": []}
    for label in range(10):
        base = label * 6000
        indices["train"].extend(range(base, base + 4800))
        indices["validation"].extend(range(base + 4800, base + 5400))
        indices["calibration"].extend(range(base + 5400, base + 6000))
    indices["test"] = list(range(10000))
    payload = {
        "dataset": "Fashion-MNIST",
        "seed": 42,
        "sizes": {
            "train": 48000,
            "validation": 6000,
            "calibration": 6000,
            "test": 10000,
        },
        "indices": indices,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload, targets, test_targets


def test_official_manifest_reuses_stratified_splits_and_checks_checkpoint_hash(
    tmp_path, monkeypatch
):
    path = tmp_path / "fashion-mnist-splits.json"
    payload, targets, test_targets = _official_manifest(path)
    train = LabelledDataset(targets)
    test = LabelledDataset(test_targets)
    monkeypatch.setattr(splits, "_torchvision_datasets", lambda dataset, root: (train, test))

    result = splits.make_splits(
        "fashion-mnist",
        root=str(tmp_path),
        seed=42,
        indices_path=path,
        load_indices=True,
        expected_indices_sha256=splits.split_manifest_sha256(path),
    )

    assert [len(result[name]) for name in ("train", "validation", "calibration", "test")] == [
        48000,
        6000,
        6000,
        10000,
    ]
    assert result["train"].indices == payload["indices"]["train"]
    assert result["validation"].indices == payload["indices"]["validation"]

    with pytest.raises(ValueError, match="empreinte"):
        splits.make_splits(
            "fashion-mnist",
            root=str(tmp_path),
            seed=42,
            indices_path=path,
            load_indices=True,
            expected_indices_sha256="0" * 64,
        )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda payload: payload.update(seed=43), "seed de split"),
        (lambda payload: payload["indices"]["validation"].__setitem__(0, 0), "chevauchement"),
        (lambda payload: payload["indices"]["test"].reverse(), "ordre officiel"),
    ],
)
def test_official_manifest_rejects_protocol_mismatches(
    tmp_path, monkeypatch, change, message
):
    path = tmp_path / "fashion-mnist-splits.json"
    payload, targets, test_targets = _official_manifest(path)
    change(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    train = LabelledDataset(targets)
    test = LabelledDataset(test_targets)
    monkeypatch.setattr(splits, "_torchvision_datasets", lambda dataset, root: (train, test))

    with pytest.raises(ValueError, match=message):
        splits.make_splits(
            "fashion-mnist",
            root=str(tmp_path),
            seed=42,
            indices_path=path,
            load_indices=True,
        )


def test_official_manifest_rejects_non_stratified_labels(tmp_path, monkeypatch):
    path = tmp_path / "fashion-mnist-splits.json"
    payload, targets, test_targets = _official_manifest(path)
    train_indices = payload["indices"]["train"]
    train_indices[0], payload["indices"]["validation"][600] = (
        payload["indices"]["validation"][600],
        train_indices[0],
    )
    path.write_text(json.dumps(payload), encoding="utf-8")
    train = LabelledDataset(targets)
    test = LabelledDataset(test_targets)
    monkeypatch.setattr(splits, "_torchvision_datasets", lambda dataset, root: (train, test))

    with pytest.raises(ValueError, match="stratifié"):
        splits.make_splits(
            "fashion-mnist",
            root=str(tmp_path),
            seed=42,
            indices_path=path,
            load_indices=True,
        )
