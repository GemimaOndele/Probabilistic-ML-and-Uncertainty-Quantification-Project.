"""Utilitaires internes : conversion des entrées et validations de forme."""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def to_numpy(x) -> np.ndarray:
    """Convertit un tableau NumPy, une liste ou un tenseur PyTorch en ``np.ndarray``.

    PyTorch n'est pas importé : on se contente de détecter ``detach``/``cpu``.
    """
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        x = x.numpy()
    return np.asarray(x)


def softmax(logits, axis: int = -1) -> np.ndarray:
    """Softmax numériquement stable."""
    z = to_numpy(logits).astype(np.float64)
    if not z.size or not np.isfinite(z).all():
        raise ValueError("logits must be nonempty and finite")
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def check_probs(probs, labels=None) -> tuple[np.ndarray, np.ndarray | None]:
    """Valide des probabilités ``[N, C]`` et des étiquettes entières ``[N]``."""
    p = to_numpy(probs).astype(np.float64)
    if p.ndim != 2 or p.shape[0] < 1 or p.shape[1] < 2:
        raise ValueError(f"probabilités attendues de forme [N, C], N>0 et C>=2, reçu {p.shape}")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("probabilités non finies ou hors de [0,1]")
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-6, rtol=0):
        raise ValueError("les lignes de probabilités doivent sommer à 1")
    y = None
    if labels is not None:
        y = check_labels(labels, n_classes=p.shape[1])
        if y.shape[0] != p.shape[0]:
            raise ValueError(f"{p.shape[0]} prédictions mais {y.shape[0]} étiquettes")
    return p, y


def check_labels(labels, n_classes: int | None = None) -> np.ndarray:
    """Valide un vecteur d'entiers ``[N]`` non vide (refuse les flottants, sans troncature)."""
    raw = to_numpy(labels)
    if raw.ndim != 1 or raw.shape[0] < 1 or raw.dtype.kind not in "iu":
        raise ValueError("étiquettes attendues : vecteur d'entiers [N] non vide")
    if np.any(raw < 0) or (n_classes is not None and np.any(raw >= n_classes)):
        raise ValueError("étiquettes hors de l'intervalle [0, C)")
    return raw.astype(np.int64)



def check_mc_probs(mc_probs) -> np.ndarray:
    """Valide des probabilités Monte Carlo ``[T, N, C]`` (une passe stochastique par T)."""
    p = to_numpy(mc_probs).astype(np.float64)
    if p.ndim == 2:
        p = p[None]
    if p.ndim != 3 or min(p.shape) < 1 or p.shape[-1] < 2:
        raise ValueError(f"probabilités MC attendues de forme [T, N, C], reçu {p.shape}")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("probabilités MC non finies ou hors de [0,1]")
    if not np.allclose(p.sum(axis=2), 1.0, atol=1e-6, rtol=0):
        raise ValueError("chaque passe MC doit fournir des probabilités qui somment à 1")
    return p
