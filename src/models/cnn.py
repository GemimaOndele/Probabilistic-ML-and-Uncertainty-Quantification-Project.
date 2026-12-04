"""CNN commun SimpleCNN : logits [N, 10] et dropout compatible MC.

L'architecture reste volontairement identique pour la baseline déterministe,
MC Dropout et chaque membre des Deep Ensembles. En mode MC, seul le dropout
du classifieur est réactivé ; les autres couches restent en mode évaluation.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from torch import Tensor, nn


class SimpleCNN(nn.Module):
    """Deux convolutions (32/64), pooling et tête dense (128, dropout)."""

    def __init__(self, in_channels: int, dropout_p: float = 0.25) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Identité pour Fashion-MNIST (7x7), adaptation sans paramètres
            # pour CIFAR-10 (8x8) afin de conserver une tête commune.
            nn.AdaptiveAvgPool2d((7, 7)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(128, 10),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self.features(x))


def build_model(dataset: str, dropout_p: float = 0.25) -> SimpleCNN:
    """Construit SimpleCNN pour l'un des datasets du projet."""
    if dataset == "fashion-mnist":
        in_channels = 1
    elif dataset == "cifar-10":
        in_channels = 3
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return SimpleCNN(in_channels=in_channels, dropout_p=dropout_p)


def dropout_modules(model: nn.Module) -> list[nn.Dropout]:
    """Retourne les couches Dropout du SimpleCNN commun."""
    return [module for module in model.modules() if isinstance(module, nn.Dropout)]


@contextmanager
def mc_dropout_mode(model: nn.Module) -> Iterator[nn.Module]:
    """Active uniquement Dropout pour l'inférence MC puis restaure les modes."""
    previous = {module: module.training for module in model.modules()}
    model.eval()
    for layer in dropout_modules(model):
        layer.train()
    try:
        yield model
    finally:
        # Les modules enfants sont restaurés après leurs parents.
        for module, was_training in previous.items():
            module.train(was_training)
