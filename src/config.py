"""Chargement de la configuration et résolution des chemins (Colab ou local).

Pourquoi un module dédié : tous les paramètres vivent dans configs/default.yaml.
Les notebooks et src/ passent par ce module, ce qui garantit que tout le monde
(les trois membres, chacun dans sa session Colab) utilise exactement les mêmes valeurs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Racine du dépôt : deux niveaux au-dessus de ce fichier (src/config.py).
REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH: Path = REPO_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Lit le fichier YAML de configuration.

    Paramètres
    ----------
    path : chemin du fichier YAML. Par défaut, configs/default.yaml.

    Retour
    ------
    Dictionnaire imbriqué des paramètres (sections : paths, audio, baseline...).
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with config_path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def is_colab() -> bool:
    """Indique si le code tourne sur un serveur Google Colab.

    Pourquoi : les chemins par défaut (/content, Drive monté) n'existent que sur Colab ;
    en local (tests), on les remplace par un dossier du dépôt ignoré par git.
    """
    return "COLAB_RELEASE_TAG" in os.environ or Path("/content").is_dir()


@dataclass(frozen=True)
class ProjectPaths:
    """Chemins absolus utilisés par le pipeline.

    raw : données brutes téléchargées (disque éphémère du serveur Colab).
    drive : racine du dossier Drive partagé.
    prepared, manifests, models, results : sous-dossiers du Drive partagé.
    """

    raw: Path
    drive: Path
    prepared: Path
    manifests: Path
    models: Path
    results: Path


def resolve_paths(config: dict[str, Any], drive_root: str | Path | None = None) -> ProjectPaths:
    """Construit les chemins du projet à partir de la configuration.

    Paramètres
    ----------
    config : configuration chargée par load_config.
    drive_root : racine du Drive partagé ; remplace celle de la config si fournie
        (c'est la variable DRIVE_ROOT en haut de chaque notebook).

    Retour
    ------
    ProjectPaths. Hors Colab, raw et drive pointent vers <dépôt>/data/raw et
    <dépôt>/data/drive, sauf si drive_root est donné explicitement.
    """
    cfg_paths = config["paths"]
    if is_colab():
        raw = Path(cfg_paths["raw_root"])
        drive = Path(drive_root) if drive_root is not None else Path(cfg_paths["drive_root"])
    else:
        local_root = REPO_ROOT / cfg_paths["local_root"]
        raw = local_root / "raw"
        drive = Path(drive_root) if drive_root is not None else local_root / "drive"
    return ProjectPaths(
        raw=raw,
        drive=drive,
        prepared=drive / cfg_paths["prepared_subdir"],
        manifests=drive / cfg_paths["manifests_subdir"],
        models=drive / cfg_paths["models_subdir"],
        results=drive / cfg_paths["results_subdir"],
    )


def check_drive_root(paths: ProjectPaths) -> None:
    """Vérifie que le dossier Drive partagé est visible depuis cette session.

    Pourquoi : si un membre n'a pas ajouté le raccourci du dossier partagé dans
    « Mon Drive », le chemin n'existe pas ; sans cette vérification, ensure_dirs
    créerait un dossier vide homonyme dans SON Drive, et chacun travaillerait
    sur des données différentes sans s'en rendre compte.

    Paramètres
    ----------
    paths : chemins renvoyés par resolve_paths.

    Lève
    ----
    FileNotFoundError si paths.drive n'existe pas.
    """
    if not paths.drive.is_dir():
        raise FileNotFoundError(
            f"Dossier Drive partagé introuvable : {paths.drive}. "
            "Vérifiez que Drive est monté et qu'un raccourci vers le dossier partagé "
            "existe dans « Mon Drive » (clic droit > Organiser > Ajouter un raccourci)."
        )


def ensure_dirs(paths: ProjectPaths, create_drive_root: bool = False) -> None:
    """Crée les dossiers du projet s'ils n'existent pas (sans rien effacer).

    Paramètres
    ----------
    paths : chemins renvoyés par resolve_paths.
    create_drive_root : créer aussi la racine du Drive partagé. False sur Colab
        (elle doit déjà exister, voir check_drive_root) ; True pour les tests locaux.
    """
    if not create_drive_root:
        check_drive_root(paths)
    for directory in (
        paths.raw,
        paths.drive,
        paths.prepared,
        paths.manifests,
        paths.models,
        paths.results,
    ):
        directory.mkdir(parents=True, exist_ok=True)
