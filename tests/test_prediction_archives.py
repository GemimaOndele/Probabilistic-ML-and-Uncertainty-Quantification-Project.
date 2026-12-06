"""Contrats des archives par seed et du chronométrage homogène (#14, #15, #24)."""

import json

import numpy as np
import pytest
import torch
from torch import nn

from src.data.archives import (
    build_manifest,
    build_metadata,
    canonical_dataset,
    collect_results,
    load_existing_pair,
    stable_sample_ids,
    write_archive,
    write_json_exclusive,
)
from src.data.splits import load_split_indices
from src.uncertainty.mc_dropout import predict_deterministic, predict_mc, warmup_callable
from src.utils import TIMING_SCOPE, time_inference


class SpyModel(nn.Module):
    """Petit modèle dont on compte les passes pour vérifier le budget MC."""

    def __init__(self) -> None:
        super().__init__()
        self.classifier = nn.Linear(2, 3)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return self.classifier(x)


def test_nom_canonique_et_identifiants_stables():
    assert canonical_dataset("fashion-mnist") == "Fashion-MNIST"
    assert canonical_dataset("Fashion-MNIST") == "Fashion-MNIST"
    with pytest.raises(ValueError):
        canonical_dataset("mnist")

    calibration = stable_sample_ids("fashion-mnist", "calibration", [3, 7, 11])
    test = stable_sample_ids("fashion-mnist", "test", [3, 7, 11])
    assert calibration.tolist() == [
        "Fashion-MNIST:calibration:000003",
        "Fashion-MNIST:calibration:000007",
        "Fashion-MNIST:calibration:000011",
    ]
    assert not set(calibration.tolist()) & set(test.tolist())
    assert calibration.tolist() == stable_sample_ids(
        "fashion-mnist", "calibration", [3, 7, 11]
    ).tolist()
    with pytest.raises(ValueError):
        stable_sample_ids("fashion-mnist", "test", [1, 1])


def test_archive_validee_et_non_ecrasable(tmp_path):
    ids = stable_sample_ids("fashion-mnist", "test", [0, 1])
    probs = np.array([[0.7, 0.3], [0.2, 0.8]], dtype=np.float32)
    path = tmp_path / "deterministic.npz"
    info = write_archive(path, labels=np.array([0, 1]), sample_ids=ids, probs=probs)
    assert info["keys"] == ["labels", "probs", "sample_ids"]
    assert info["passes"] == 1
    with np.load(path, allow_pickle=False) as archive:
        assert sorted(archive.files) == info["keys"]
        assert archive["labels"].dtype == np.int64
    with pytest.raises(FileExistsError):
        write_archive(path, labels=np.array([0, 1]), sample_ids=ids, probs=probs)

    mc_probs = np.stack([probs, probs[::-1]])
    mc_info = write_archive(
        tmp_path / "mc.npz", labels=np.array([0, 1]), sample_ids=ids, mc_probs=mc_probs
    )
    assert mc_info["passes"] == 2

    with pytest.raises(ValueError):
        write_archive(tmp_path / "bad.npz", labels=[0, 1], sample_ids=ids, probs=None)
    with pytest.raises(ValueError):
        write_archive(
            tmp_path / "bad.npz",
            labels=[0, 2],
            sample_ids=ids,
            probs=probs,
        )
    with pytest.raises(ValueError):
        write_archive(
            tmp_path / "bad.npz",
            labels=[0, 1],
            sample_ids=ids,
            probs=np.array([[0.6, 0.3], [0.2, 0.8]]),
        )


def test_metadata_et_manifeste(tmp_path):
    metadata = build_metadata(
        dataset="fashion-mnist",
        method="mc_dropout",
        split="calibration",
        training_seed=42,
        split_seed=42,
        checkpoint_id="baseline-seed42@sha256:abcdef",
        class_names=["A", "B"],
        num_examples=2,
        num_passes=30,
        timing={"seconds": 1.0, "scope": TIMING_SCOPE},
        environment={"device": "cpu"},
    )
    assert metadata["dataset"] == "Fashion-MNIST"
    assert metadata["status"].startswith("exploratory")
    assert metadata["class_names"] == ["A", "B"]
    written = write_json_exclusive(tmp_path / "meta.json", metadata)
    assert written["sha256"]
    with pytest.raises(FileExistsError):
        write_json_exclusive(tmp_path / "meta.json", metadata)
    assert json.loads((tmp_path / "meta.json").read_text(encoding="utf-8")) == metadata

    run = {
        "training_seed": 42,
        "method": "mc_dropout",
        "calibration": "a.npz",
        "test": "b.npz",
        "metadata": "meta.json",
    }
    manifest = build_manifest([run], dataset="fashion-mnist", split_seed=42)
    assert manifest["runs"] == [run]
    with pytest.raises(ValueError):
        build_manifest([run, run], dataset="fashion-mnist", split_seed=42)


def test_manifest_indices_refuse_chevauchement(tmp_path):
    path = tmp_path / "indices.json"
    path.write_text(
        json.dumps(
            {
                "dataset": "fashion-mnist",
                "indices": {
                    "train": [10, 11],
                    "validation": [12],
                    "calibration": [12],
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="chevauchement"):
        load_split_indices(path)


def test_predict_mc_compte_exactement_les_passes():
    torch.manual_seed(0)
    model = SpyModel()
    x = torch.randn(4, 2)
    probs = predict_mc(model, x, num_samples=3, batch_size=2)
    assert probs.shape == (3, 4, 3)
    # Une passe par batch et par échantillon MC, sans passe de détection de K.
    assert model.calls == 6
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-6)

    model.calls = 0
    deterministic = predict_deterministic(model, x, batch_size=2)
    assert deterministic.shape == (4, 3)
    assert model.calls == 2


def test_warmup_hors_mesure_et_scope_unique():
    torch.manual_seed(0)
    model = SpyModel()
    x = torch.randn(2, 2)
    warmup = warmup_callable(model, x)
    warmup()
    assert model.calls == 1

    calls = []

    def work():
        calls.append(1)
        return np.ones((1, 2), dtype=np.float32)

    value, timing = time_inference(
        work,
        device=torch.device("cpu"),
        examples=1,
        stochastic_passes=1,
        batch_size=1,
        warmup=lambda: calls.append(0),
        seed=42,
    )
    assert value.shape == (1, 2)
    assert calls == [0, 1]
    assert timing["scope"] == TIMING_SCOPE
    assert timing["seconds"] >= 0.0
    assert timing["warmup_excluded"] is True
    assert timing["seconds_per_example"] == timing["seconds"]


def _write_pair(directory, seed, method, split, ids, labels, probs):
    prefix = directory / f"seed-{seed}-{method}-{split}"
    repository = {"probs": probs} if method == "deterministic" else {"mc_probs": probs}
    write_archive(f"{prefix}.npz", labels=labels, sample_ids=ids, **repository)
    metadata = build_metadata(
        dataset="fashion-mnist",
        method=method,
        split=split,
        training_seed=seed,
        split_seed=42,
        checkpoint_id=f"baseline-seed{seed}@sha256:abcdef",
        class_names=["A", "B"],
        num_examples=len(ids),
        num_passes=1 if method == "deterministic" else probs.shape[0],
        timing={"seconds": 0.5, "scope": TIMING_SCOPE},
        environment={"device": "cpu"},
    )
    write_json_exclusive(f"{prefix}-metadata.json", metadata)
    return prefix


def test_reprise_verifie_les_paires_existantes(tmp_path):
    ids = stable_sample_ids("fashion-mnist", "test", [0, 1])
    labels = np.array([0, 1])
    probs = np.array([[0.7, 0.3], [0.2, 0.8]], dtype=np.float32)
    kwargs = dict(
        dataset="fashion-mnist",
        method="deterministic",
        split="test",
        training_seed=42,
        num_passes=1,
        class_names=["A", "B"],
        sample_ids=ids,
    )
    prefix = tmp_path / "seed-42-deterministic-test"
    assert load_existing_pair(prefix, **kwargs) is None

    _write_pair(tmp_path, 42, "deterministic", "test", ids, labels, probs)
    loaded = load_existing_pair(prefix, **kwargs)
    assert loaded["timing"] == {"seconds": 0.5, "scope": TIMING_SCOPE}
    assert loaded["archive"]["sha256"]

    with pytest.raises(ValueError, match="identifiants"):
        load_existing_pair(
            prefix,
            **{**kwargs, "sample_ids": stable_sample_ids("fashion-mnist", "test", [2, 1])},
        )
    with pytest.raises(ValueError, match="num_passes"):
        load_existing_pair(prefix, **{**kwargs, "num_passes": 30})

    partial = tmp_path / "seed-43-deterministic-test"
    write_archive(f"{partial}.npz", labels=labels, sample_ids=ids, probs=probs)
    with pytest.raises(FileExistsError, match="incomplet"):
        load_existing_pair(partial, **{**kwargs, "training_seed": 43})


def test_collect_results_reconstruit_manifeste_et_chronometrage(tmp_path):
    ids = stable_sample_ids("fashion-mnist", "test", [0, 1])
    labels = np.array([0, 1])
    probs = np.array([[0.7, 0.3], [0.2, 0.8]], dtype=np.float32)
    mc_probs = np.stack([probs, probs[::-1]])
    for split in ("test", "calibration"):
        _write_pair(tmp_path, 42, "mc_dropout", split, ids, labels, mc_probs)
        _write_pair(tmp_path, 42, "deterministic", split, ids, labels, probs)

    runs, timing = collect_results(tmp_path, "fashion-mnist")
    assert [run["method"] for run in runs] == ["deterministic", "mc_dropout"]
    assert all(run["sha256"]["calibration"] for run in runs)
    assert timing["42"]["test"]["mc_dropout"]["seconds"] == 0.5
    assert len(timing["42"]["calibration"]) == 2

    (tmp_path / "seed-42-mc_dropout-test.npz").unlink()
    with pytest.raises(FileExistsError, match="incomplète"):
        collect_results(tmp_path, "fashion-mnist")
