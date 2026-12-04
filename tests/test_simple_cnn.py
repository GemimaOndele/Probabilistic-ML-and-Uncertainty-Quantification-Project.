"""Contract tests for the shared SimpleCNN architecture and MC inference."""

import torch
from torch import nn

from src.models.cnn import build_model, dropout_modules, mc_dropout_mode


def test_simplecnn_output_shape_for_both_datasets():
    fashion = build_model("fashion-mnist")
    cifar = build_model("cifar-10")
    assert fashion(torch.randn(2, 1, 28, 28)).shape == (2, 10)
    assert cifar(torch.randn(2, 3, 32, 32)).shape == (2, 10)


def test_simplecnn_has_one_classifier_dropout_and_no_batchnorm():
    model = build_model("fashion-mnist")
    assert len(dropout_modules(model)) == 1
    assert not any(isinstance(layer, nn.BatchNorm2d) for layer in model.modules())


def test_mc_mode_only_enables_dropout_and_restores_eval_mode():
    model = build_model("fashion-mnist")
    model.eval()
    with mc_dropout_mode(model):
        assert all(layer.training for layer in dropout_modules(model))
        assert all(
            not layer.training
            for layer in model.modules()
            if not isinstance(layer, nn.Dropout)
        )
    assert all(not layer.training for layer in model.modules())
