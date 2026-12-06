"""Normalisation des métadonnées de checkpoints des branches scientifiques.

Aminata et Elias sauvegardent le même SimpleCNN, mais leurs métadonnées de
split n'ont pas le même schéma. Ce module lit les deux formats sans réécrire
les checkpoints historiques.
"""
from __future__ import annotations

from typing import Any


def checkpoint_split_protocol(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Retourne le protocole de split canonique pour un checkpoint.

    Formats pris en charge :
    - Elias : config.val_size / calib_size / split_indices_sha256 ;
    - Aminata : dataset_metadata.split_sizes / split_manifest_sha256.
    Si les deux formats sont présents, les valeurs doivent être cohérentes.
    """
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint doit être un dictionnaire")
    config = checkpoint.get("config")
    metadata = checkpoint.get("dataset_metadata", {})
    if not isinstance(config, dict) or not isinstance(metadata, dict):
        raise ValueError("métadonnées de checkpoint invalides")
    sizes = metadata.get("split_sizes", {})
    if not isinstance(sizes, dict):
        raise ValueError("dataset_metadata.split_sizes doit être un objet")

    split_seed = config.get("split_seed", config.get("seed"))
    val_size = config.get("val_size", sizes.get("validation"))
    calib_size = config.get("calib_size", sizes.get("calibration"))
    if type(split_seed) is not int or split_seed < 0:
        raise ValueError("seed de split absente ou invalide dans le checkpoint")
    if type(val_size) is not int or val_size <= 0:
        raise ValueError("taille du split validation absente ou invalide")
    if type(calib_size) is not int or calib_size <= 0:
        raise ValueError("taille du split calibration absente ou invalide")

    config_hash = config.get("split_indices_sha256")
    metadata_hash = metadata.get("split_manifest_sha256")
    if config_hash and metadata_hash and config_hash != metadata_hash:
        raise ValueError("les empreintes de manifeste du checkpoint sont incohérentes")
    manifest_hash = config_hash or metadata_hash
    if manifest_hash is not None and (
        not isinstance(manifest_hash, str) or len(manifest_hash) != 64
        or any(char not in "0123456789abcdef" for char in manifest_hash.lower())
    ):
        raise ValueError("empreinte SHA-256 du manifeste invalide")

    return {
        "split_seed": split_seed,
        "val_size": val_size,
        "calib_size": calib_size,
        "manifest_sha256": manifest_hash,
        "exploratory": config.get("split_indices_source") == "generated_exploratory",
    }
