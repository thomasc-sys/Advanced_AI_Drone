"""Téléchargement des données brutes vers le disque du serveur Colab (/content/raw).

Pourquoi un téléchargement « reprenable » : le zip DDL fait 12,6 Go ; si la connexion
coupe au milieu, on reprend là où on s'était arrêté (requête HTTP Range) au lieu de tout
recommencer.
"""

from __future__ import annotations

import logging
import shutil
import time
import urllib.request
from pathlib import Path

from src.utils import get_logger

log: logging.Logger = get_logger(__name__)

# Taille des blocs lus sur le réseau (octets) : 8 Mo, compromis mémoire / nombre d'appels.
CHUNK_BYTES: int = 8 * 1024 * 1024
# Intervalle entre deux messages de progression (s).
PROGRESS_EVERY_S: float = 30.0


def download_file(url: str, destination: str | Path, expected_bytes: int | None = None) -> Path:
    """Télécharge un fichier, en reprenant un téléchargement partiel s'il existe.

    Paramètres
    ----------
    url : adresse HTTP(S) du fichier.
    destination : chemin du fichier à écrire (le dossier parent est créé).
    expected_bytes : taille attendue en octets ; si elle est donnée et déjà atteinte,
        rien n'est retéléchargé, et une taille finale différente lève une erreur.

    Retour
    ------
    Chemin du fichier complet.

    Lève
    ----
    OSError si la taille finale ne correspond pas à `expected_bytes`, ou si le disque
    n'a pas assez de place libre.
    """
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = path.stat().st_size if path.exists() else 0
    if expected_bytes is not None and done == expected_bytes:
        log.info("Déjà téléchargé : %s (%.2f Go)", path, done / 1e9)
        return path
    if expected_bytes is not None:
        free = shutil.disk_usage(path.parent).free
        if free < expected_bytes - done:
            raise OSError(
                f"Place insuffisante sur {path.parent} : {free / 1e9:.1f} Go libres, "
                f"{(expected_bytes - done) / 1e9:.1f} Go nécessaires."
            )

    request = urllib.request.Request(url)
    if done:
        request.add_header("Range", f"bytes={done}-")
        log.info("Reprise du téléchargement à %.2f Go", done / 1e9)
    with urllib.request.urlopen(request) as response:
        # 206 = le serveur accepte la reprise ; 200 = il renvoie tout, on repart de zéro.
        mode = "ab" if done and response.status == 206 else "wb"
        if mode == "wb":
            done = 0
        start = last_report = time.perf_counter()
        with path.open(mode) as handle:
            while chunk := response.read(CHUNK_BYTES):
                handle.write(chunk)
                done += len(chunk)
                if time.perf_counter() - last_report > PROGRESS_EVERY_S:
                    speed = done / max(time.perf_counter() - start, 1e-6) / 1e6
                    log.info("%.2f Go téléchargés (%.0f Mo/s)", done / 1e9, speed)
                    last_report = time.perf_counter()

    final_size = path.stat().st_size
    if expected_bytes is not None and final_size != expected_bytes:
        raise OSError(
            f"Taille inattendue pour {path} : {final_size} octets au lieu de {expected_bytes}. "
            "Relancez la cellule : le téléchargement reprendra où il s'est arrêté."
        )
    log.info("Téléchargement terminé : %s (%.2f Go)", path, final_size / 1e9)
    return path
