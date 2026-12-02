
import torch
from torch import nn


class SimpleCNN(nn.Module):
    """CNN baseline for Fashion-MNIST and CIFAR-10."""

    def __init__(self, in_channels: int, dropout_p: float = 0.25):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def build_model(dataset: str, dropout_p: float = 0.25):
    """Build the CNN for the selected dataset."""

    if dataset == "fashion-mnist":
        in_channels = 1
    elif dataset == "cifar-10":
        in_channels = 3
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    return SimpleCNN(
        in_channels=in_channels,
        dropout_p=dropout_p,
    )
