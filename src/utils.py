"""Utilitaires transverses : graine aléatoire, logging, horodatage, chronométrage."""

from __future__ import annotations

import logging
import os
import platform
import random
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib import metadata

import numpy as np
import torch

LOG_FORMAT: str = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
LOG_DATE_FORMAT: str = "%H:%M:%S"

# Librairies dont on journalise la version (mêmes noms que dans requirements.txt).
TRACKED_PACKAGES: tuple[str, ...] = (
    "numpy",
    "scipy",
    "librosa",
    "soundfile",
    "torch",
    "torchaudio",
    "scikit-learn",
    "pandas",
    "matplotlib",
    "datasets",
    "remotezip",
    "PyYAML",
)


def set_seed(seed: int) -> None:
    """Fixe la graine de tous les générateurs aléatoires utilisés.

    Pourquoi : rendre les découpages, l'augmentation et l'entraînement reproductibles
    d'une session Colab à l'autre et d'un membre du groupe à l'autre.
    Remarque : sur GPU, certaines opérations restent légèrement non déterministes ;
    les résultats sont reproductibles à de petites variations près.

    Paramètres
    ----------
    seed : graine (entier), lue dans configs/default.yaml.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Renvoie un logger qui écrit des lignes horodatées (étapes, tailles, durées).

    Pourquoi : un journal lisible dans la sortie des notebooks plutôt que des print épars.

    Paramètres
    ----------
    name : nom du logger (en pratique __name__ du module appelant).
    level : niveau minimal affiché (logging.INFO par défaut).
    """
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT))
        root.addHandler(handler)
    root.setLevel(level)
    return logging.getLogger(name)


def timestamp() -> str:
    """Horodatage UTC compact (ex. 20261203T154210Z), pour nommer des fichiers de sortie."""
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def describe_environment() -> dict[str, str]:
    """Rassemble les versions de Python, des librairies et le GPU disponible.

    Pourquoi : les notebooks tournent sur Colab, dont les versions changent sans
    prévenir ; imprimer ces versions dans chaque notebook permet de reproduire
    un résultat et de figer requirements.txt sur ce qu'utilise vraiment Colab.

    Retour
    ------
    Dictionnaire {nom: version}, avec les clés "python" et "gpu" en plus des librairies.
    """
    environment = {"python": platform.python_version()}
    for package in TRACKED_PACKAGES:
        try:
            environment[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            environment[package] = "absent"
    environment["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "aucun"
    return environment


@contextmanager
def log_duration(logger: logging.Logger, step: str) -> Iterator[None]:
    """Chronomètre un bloc de code et journalise sa durée (s).

    Exemple : `with log_duration(log, "téléchargement DADS"): ...`

    Paramètres
    ----------
    logger : logger utilisé pour les messages de début et de fin.
    step : description de l'étape chronométrée.
    """
    logger.info("Début : %s", step)
    start = time.perf_counter()
    try:
        yield
    finally:
        logger.info("Fin : %s (%.1f s)", step, time.perf_counter() - start)
