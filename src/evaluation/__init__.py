"""Évaluation, calibration et robustesse (branche ``feature/evaluation-robustness``).

Entrées attendues (contrat technique) : probabilités ``[N, C]`` ou passes MC
``[T, N, C]`` et étiquettes ``[N]`` ; tableaux NumPy ou tenseurs PyTorch.

Les imports sont paresseux : ``import src.evaluation.contracts`` (sans
dépendance, cf. #33) ne charge pas NumPy ; ``from src.evaluation import nll``
charge le sous-module concerné à la demande.
"""
from importlib import import_module

_EXPORTS = {
    "calibration": ("TemperatureScaler", "plot_reliability_diagram"),
    "conformal": ("SplitConformalClassifier",),
    "cost": ("benchmark_inference", "count_parameters", "timer"),
    "metrics": ("accuracy", "brier_score", "classification_metrics", "evaluate_mc",
                "expected_calibration_error", "maximum_calibration_error", "nll",
                "reliability_bins", "uncertainty_decomposition", "variation_ratio"),
    "ood": ("auroc", "aupr", "fpr_at_tpr", "ood_detection_metrics", "uncertainty_scores"),
    "report": ("comparison_table", "make_record", "save_csv", "save_json"),
    "shift": ("PERTURBATIONS", "evaluate_under_shift", "perturb", "summarize_shift"),
}
_INDEX = {name: module for module, names in _EXPORTS.items() for name in names}
__all__ = sorted(_INDEX)


def __getattr__(name):
    if name in _INDEX:
        value = getattr(import_module(f".{_INDEX[name]}", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
