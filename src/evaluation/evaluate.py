"""Point d'entrée unique de l'évaluation des deux méthodes (étape 4).

Lit les CSV de scores par fenêtre (id, score, label, distance, source) produits par
chaque méthode, applique au test DDL les réglages figés sur la validation, puis calcule
les métriques et les figures (voir metrics.py et plots.py).

Règle du test : il n'est calculé qu'UNE fois. `score_test_once` écrit les scores du test
sur le Drive ; si le fichier existe déjà, il est relu tel quel, sans rien recalculer.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.data.window_store import NpyWindowStore
from src.models import baseline as bl
from src.utils import get_logger

log: logging.Logger = get_logger(__name__)
SCORE_COLUMNS: tuple[str, ...] = ("id", "score", "label", "distance", "source")


def read_scores(path: str | Path) -> pd.DataFrame:
    """Lit un CSV de scores et vérifie le format commun.

    Paramètres
    ----------
    path : CSV `id, score, label, distance, source` (colonnes en plus acceptées).

    Retour
    ------
    Table avec `label` entier et `score` réel.

    Lève
    ----
    FileNotFoundError si le fichier manque ; ValueError si le format est invalide.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Fichier de scores introuvable : {path}")
    table = pd.read_csv(path)
    missing = set(SCORE_COLUMNS) - set(table.columns)
    if missing:
        raise ValueError(f"{path.name} : colonnes manquantes {sorted(missing)}")
    if table["id"].duplicated().any():
        raise ValueError(f"{path.name} : identifiants de fenêtre en double.")
    labels = pd.to_numeric(table["label"], errors="coerce")
    if labels.isna().any() or not labels.isin((0, 1)).all():
        raise ValueError(f"{path.name} : label doit valoir 0 ou 1.")
    scores = pd.to_numeric(table["score"], errors="coerce")
    if scores.isna().any() or not np.isfinite(scores.to_numpy()).all():
        raise ValueError(f"{path.name} : scores manquants ou non finis.")
    table["label"] = labels.astype(int)
    table["score"] = scores.astype(float)
    return table


def load_baseline_tuning(path: str | Path) -> dict[str, float]:
    """Relit τ et le seuil de la baseline, figés par 02_baseline.ipynb.

    Paramètres
    ----------
    path : `models/baseline_reglage.json` du Drive partagé.

    Retour
    ------
    {"tau_db": ..., "threshold": ...}.
    """
    with Path(path).open(encoding="utf-8") as handle:
        tuning = json.load(handle)
    for key in ("tau_db", "threshold"):
        if tuning.get(key) is None:
            raise ValueError(f"{path} : valeur `{key}` absente.")
    return {"tau_db": float(tuning["tau_db"]), "threshold": float(tuning["threshold"])}


def load_cnn_threshold(model_path: str | Path) -> float:
    """Relit le seuil du CNN enregistré dans son checkpoint (choisi sur la validation).

    Paramètres
    ----------
    model_path : `models/cnn_best.pt` produit par 03_cnn.ipynb.

    Retour
    ------
    Seuil sur P(drone).
    """
    import torch

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    if "threshold" not in checkpoint:
        raise ValueError(f"{model_path} : le checkpoint ne contient pas de seuil.")
    return float(checkpoint["threshold"])


def score_baseline(
    manifest: pd.DataFrame,
    store: NpyWindowStore,
    sample_rate_hz: float,
    baseline_cfg: Mapping[str, Any],
    tau_db: float,
    default_source: str,
) -> pd.DataFrame:
    """Applique la baseline, avec τ figé, aux fenêtres d'un manifeste.

    Paramètres
    ----------
    manifest : lignes à scorer (`window_id`, `audio_path`, `audio_index`, `label`...).
    store : lecteur des tableaux `.npy` préparés.
    sample_rate_hz : fréquence d'échantillonnage (Hz).
    baseline_cfg : section `baseline` de la configuration.
    tau_db : τ choisi sur la validation (baseline_reglage.json).
    default_source : source si le manifeste n'a pas de colonne `source`.

    Retour
    ------
    Table au format commun, plus les indicateurs d'explication de la baseline.
    """
    features = bl.manifest_features(manifest, store, sample_rate_hz, baseline_cfg)
    scores, indicators = bl.aggregate(features, tau_db, baseline_cfg)
    return bl.score_table(manifest, scores, indicators, default_source=default_source)


def score_test_once(path: str | Path, compute: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    """Calcule les scores du test une seule fois, puis les relit sans recalcul.

    Pourquoi : le test ne doit servir qu'une fois. Relancer le notebook ne doit ni
    recalculer ni écraser les scores déjà produits (ce qui pourrait inciter à retoucher
    un réglage après avoir vu le test).

    Paramètres
    ----------
    path : CSV de destination sur le Drive (results/…_test_scores.csv).
    compute : fonction sans argument qui calcule et renvoie la table de scores.

    Retour
    ------
    Table de scores du test.
    """
    path = Path(path)
    if path.is_file():
        log.info("Scores du test déjà calculés, relus sans recalcul : %s", path)
        return read_scores(path)
    table = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    log.info("Scores du test écrits : %d fenêtres -> %s", len(table), path)
    return read_scores(path)


def attach_columns(
    table: pd.DataFrame, manifest: pd.DataFrame, columns: Sequence[str]
) -> pd.DataFrame:
    """Ajoute à une table de scores des colonnes du manifeste (jointure id = window_id).

    Paramètres
    ----------
    table : scores au format commun.
    manifest : manifeste d'origine (colonne `window_id`).
    columns : colonnes à recopier, par exemple `["drone_model", "session"]`.

    Retour
    ------
    Copie de `table` avec les colonnes demandées, dans le même ordre de lignes.
    """
    missing = [column for column in columns if column not in manifest.columns]
    if missing:
        raise ValueError(f"Colonnes absentes du manifeste : {missing}")
    extra = manifest[["window_id", *columns]].rename(columns={"window_id": "id"})
    merged = table.drop(columns=[c for c in columns if c in table.columns]).merge(
        extra, on="id", how="left", validate="one_to_one"
    )
    if merged[list(columns)].isna().all(axis=1).any():
        raise ValueError("Certaines fenêtres scorées sont absentes du manifeste.")
    return merged


def time_baseline(
    waveforms: Sequence[NDArray[np.float32]],
    sample_rate_hz: float,
    baseline_cfg: Mapping[str, Any],
    tau_db: float,
) -> float:
    """Temps moyen de la baseline par fenêtre (ms), fenêtre par fenêtre, sur le CPU.

    Paramètres
    ----------
    waveforms : fenêtres mono de même longueur.
    sample_rate_hz : fréquence d'échantillonnage (Hz).
    baseline_cfg : section `baseline`.
    tau_db : τ figé.

    Retour
    ------
    Millisecondes par fenêtre de 0,5 s (calcul des 5 étapes + agrégation).
    """
    if not waveforms:
        raise ValueError("Il faut au moins une fenêtre pour mesurer le temps.")
    window_samples = int(np.asarray(waveforms[0]).shape[0])
    started = time.perf_counter()
    for waveform in waveforms:
        features = bl.compute_features([waveform], sample_rate_hz, window_samples, baseline_cfg)
        bl.aggregate(features, tau_db, baseline_cfg)
    return 1000.0 * (time.perf_counter() - started) / len(waveforms)


def time_cnn(
    waveforms: Sequence[NDArray[np.float32]],
    model_path: str | Path,
    n_threads: int | None = None,
) -> float:
    """Temps moyen du CNN par fenêtre (ms), fenêtre par fenêtre, sur le CPU.

    Pourquoi une fenêtre à la fois et sur le CPU : c'est la situation d'un capteur bas
    coût qui écoute en continu, sans carte graphique ni regroupement en lots. La mesure
    comprend le log-mel, la normalisation et le réseau, comme pour la baseline.

    Paramètres
    ----------
    waveforms : fenêtres mono de même longueur.
    model_path : checkpoint du CNN (`cnn_best.pt`).
    n_threads : nombre de fils de calcul PyTorch (None = réglage par défaut).

    Retour
    ------
    Millisecondes par fenêtre de 0,5 s.
    """
    import torch

    from src.features.logmel import FeatureNormalization, LogMelExtractor, normalize_log_mel
    from src.models.cnn import DroneCNN

    if not waveforms:
        raise ValueError("Il faut au moins une fenêtre pour mesurer le temps.")
    if n_threads is not None:
        torch.set_num_threads(n_threads)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = DroneCNN(checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    extractor = LogMelExtractor(int(checkpoint["sample_rate_hz"]), checkpoint["feature_config"])
    extractor.eval()
    stats = FeatureNormalization(
        mean=float(checkpoint["feature_mean"]), std=float(checkpoint["feature_std"])
    )
    batches = [torch.from_numpy(np.asarray(w, dtype=np.float32)).unsqueeze(0) for w in waveforms]
    with torch.no_grad():
        model(normalize_log_mel(extractor(batches[0]), stats))  # échauffement, non mesuré
        started = time.perf_counter()
        for batch in batches:
            torch.softmax(model(normalize_log_mel(extractor(batch), stats)), dim=1)
        elapsed = time.perf_counter() - started
    return 1000.0 * elapsed / len(waveforms)


def to_jsonable(value: object) -> object:
    """Convertit récursivement tables, tableaux et NaN en objets JSON lisibles."""
    if isinstance(value, pd.DataFrame):
        return [to_jsonable(row) for row in value.to_dict(orient="records")]
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_json(content: Mapping[str, Any], path: str | Path) -> None:
    """Enregistre un dictionnaire de résultats en JSON (NaN remplacés par null).

    Paramètres
    ----------
    content : résultats (tables, nombres, textes).
    path : fichier JSON de destination.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(to_jsonable(content), handle, ensure_ascii=False, indent=2)
