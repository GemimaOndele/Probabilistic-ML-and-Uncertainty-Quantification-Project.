"""Contrat de SimpleCNN commun : logits et mode MC Dropout."""

import torch
from torch import nn

from src.models.cnn import build_model, dropout_modules, mc_dropout_mode


def test_simplecnn_sortie_logits_fashion_mnist_et_cifar10():
    fashion = build_model("fashion-mnist", dropout_p=0.25)
    cifar = build_model("cifar-10", dropout_p=0.25)
    assert fashion(torch.randn(4, 1, 28, 28)).shape == (4, 10)
    assert cifar(torch.randn(4, 3, 32, 32)).shape == (4, 10)


def test_architecture_commune_sans_batchnorm():
    model = build_model("fashion-mnist")
    assert not any(isinstance(module, nn.BatchNorm2d) for module in model.modules())
    assert len(dropout_modules(model)) == 1


def test_mode_mc_dropout_active_uniquement_sur_dropout_et_restaure():
    model = build_model("fashion-mnist", dropout_p=0.3)
    model.eval()
    with mc_dropout_mode(model):
        assert all(layer.training for layer in dropout_modules(model))
        assert all(
            not module.training
            for module in model.modules()
            if not isinstance(module, nn.Dropout)
        )
    assert not any(module.training for module in model.modules())


def test_dataset_inconnu():
    import pytest
    with pytest.raises(ValueError):
        build_model("mnist")
