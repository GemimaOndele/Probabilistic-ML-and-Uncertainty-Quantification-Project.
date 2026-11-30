"""Utilitaires communs : seeds, horodatage et sérialisation JSON."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
import torch

T = TypeVar("T")

# Périmètre unique pour toutes les branches : seules les passes forward sont
# chronométrées. Chargement des données, assemblage des batchs, transfert
# éventuel vers le device et échauffement sont exclus de la mesure.
TIMING_SCOPE = "model_forward_only_excludes_loading_batching_transfer_and_warmup"


def seed_everything(seed: int) -> None:
    """Fixe les générateurs Python, NumPy et PyTorch pour la reproductibilité."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def write_json(path: str | Path, payload: dict) -> None:
    """Écrit un JSON lisible, avec création automatique du dossier parent."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


class Timer:
    """Chronomètre simple pour les coûts d'entraînement / d'inférence."""

    def __init__(self) -> None:
        self.start = time.perf_counter()

    def elapsed(self) -> float:
        return time.perf_counter() - self.start


def synchronize(device: torch.device | str | None = None) -> None:
    """Bloque jusqu'à la fin des opérations CUDA, si un GPU est utilisé."""
    if device is not None and torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def time_inference(
    function: Callable[[], T],
    *,
    device: torch.device | str,
    examples: int,
    stochastic_passes: int,
    batch_size: int,
    warmup: Callable[[], Any] | None = None,
    seed: int | None = None,
) -> tuple[T, dict[str, Any]]:
    """Mesure uniquement les passes forward, avec le même périmètre partout.

    ``warmup`` est exécuté hors mesure ; le générateur aléatoire est ensuite
    remis à ``seed`` pour que l'échauffement ne modifie pas les passes MC.
    """
    if examples < 1 or stochastic_passes < 1 or batch_size < 1:
        raise ValueError("examples, stochastic_passes et batch_size doivent etre >= 1")
    if warmup is not None:
        warmup()
    if seed is not None:
        seed_everything(seed)
    synchronize(device)
    timer = Timer()
    value = function()
    synchronize(device)
    seconds = timer.elapsed()
    details = {
        "seconds": float(seconds),
        "scope": TIMING_SCOPE,
        "examples": int(examples),
        "stochastic_passes": int(stochastic_passes),
        "batch_size": int(batch_size),
        "seconds_per_example": float(seconds / examples),
        "device": str(device),
        "warmup_excluded": warmup is not None,
    }
    return value, details
