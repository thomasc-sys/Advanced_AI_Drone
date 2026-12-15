"""Entraînement du CNN qui estime la distance du drone (en mètres) à partir de 0,5 s de son.

Ce qui est repris du CNN de Louis, sans modification : le log-mel (`LogMelExtractor`), la
normalisation apprise sur le train, l'architecture (`DroneCNN`) et SpecAugment. Ce qui
change : la dernière couche donne UNE valeur (la distance) au lieu de deux classes, et la
perte est l'erreur absolue (L1), c'est-à-dire directement l'erreur en mètres.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from src.features.logmel import (
    FeatureNormalization,
    LogMelExtractor,
    compute_feature_normalization,
    normalize_log_mel,
)
from src.models.cnn import DroneCNN
from src.training.augment import spec_augment
from src.utils import get_logger, set_seed

log: logging.Logger = get_logger(__name__)
# Colonnes recopiées dans les fichiers de prédictions (pour l'analyse par session / modèle).
PREDICTION_COLUMNS: tuple[str, ...] = ("window_id", "session", "drone_model", "distance", "split")


@dataclass(frozen=True)
class DistanceTrainingResult:
    """Résumé de l'entraînement et chemins des fichiers produits."""

    model_path: Path
    validation_predictions_path: Path
    best_validation_mae_m: float
    epochs_completed: int
    history: tuple[dict[str, float], ...]


# ---------------------------------------------------------------------------
# 1. Données
# ---------------------------------------------------------------------------
def load_windows(manifest: pd.DataFrame, prepared_root: str | Path) -> NDArray[np.float32]:
    """Charge en mémoire les fenêtres d'un manifeste, dans l'ordre de ses lignes.

    Pourquoi tout charger : DDL ne fait que 11 610 fenêtres (environ 370 Mo en float32) ;
    une lecture unique depuis le Drive est bien plus rapide que des milliers d'accès.

    Paramètres
    ----------
    manifest : lignes avec `audio_path` (relatif à `prepared_root`) et `audio_index`.
    prepared_root : dossier `prepared` du Drive partagé.

    Retour
    ------
    Tableau float32 de forme `(n_fenetres, 8000)`, amplitudes dans [-1, 1].
    """
    out: NDArray[np.float32] | None = None
    for audio_path, rows in manifest.reset_index(drop=True).groupby("audio_path"):
        array = np.load(Path(prepared_root) / str(audio_path), mmap_mode="r")
        if out is None:
            out = np.zeros((len(manifest), array.shape[1]), dtype=np.float32)
        out[rows.index.to_numpy()] = array[rows["audio_index"].to_numpy()] / np.float32(32768.0)
    if out is None:
        raise ValueError("Le manifeste est vide.")
    return out


def normalize_level(waves: NDArray[np.float32], target_dbfs: float) -> NDArray[np.float32]:
    """Ramène chaque fenêtre au même niveau RMS.

    Pourquoi : dans DDL, le niveau dépend surtout du bruit ambiant du vol, pas de la
    distance. Sans cette étape, le CNN pourrait apprendre « fort = tel vol » plutôt que la
    signature du drone (équilibre des harmoniques, part de bruit).

    Paramètres
    ----------
    waves : fenêtres de forme `(n, échantillons)`.
    target_dbfs : niveau RMS visé (dB pleine échelle).

    Retour
    ------
    Fenêtres remises à l'échelle, même forme.
    """
    rms = np.sqrt(np.mean(np.square(waves, dtype=np.float64), axis=1, keepdims=True))
    gain = 10 ** (target_dbfs / 20) / np.maximum(rms, 1e-9)
    return (waves * gain).astype(np.float32)


def prepare_inputs(
    manifest: pd.DataFrame, prepared_root: str | Path, config: Mapping[str, Any]
) -> NDArray[np.float32]:
    """Charge les fenêtres et applique, si demandé, la normalisation de niveau."""
    waves = load_windows(manifest, prepared_root)
    cfg = config["distance"]
    if bool(cfg["normalize_level"]):
        waves = normalize_level(waves, float(cfg["target_level_dbfs"]))
    return waves


# ---------------------------------------------------------------------------
# 2. Modèle
# ---------------------------------------------------------------------------
def build_distance_cnn(cnn_config: Mapping[str, Any]) -> DroneCNN:
    """CNN de Louis avec une sortie unique (régression de la distance).

    Paramètres
    ----------
    cnn_config : section `cnn` de la configuration (mêmes blocs que le classifieur).

    Retour
    ------
    Réseau dont `forward` renvoie un tenseur `(lot, 1)`.
    """
    model = DroneCNN(cnn_config)
    last = model.classifier[-1]
    model.classifier[-1] = nn.Linear(last.in_features, 1)
    return model


def _features(
    extractor: LogMelExtractor, waves: Tensor, stats: FeatureNormalization | None
) -> Tensor:
    """Log-mel (lot, bandes, trames), normalisés si les statistiques sont connues."""
    features = extractor(waves)
    return features if stats is None else normalize_log_mel(features, stats)


def encode_target(distance_m: NDArray[np.floating], cfg: Mapping[str, Any]) -> NDArray[np.float64]:
    """Distance (m) -> valeur que le réseau apprend à prédire.

    - `linear` (v1, v2) : distance / `target_scale_m` ; la perte L1 est alors une erreur en
      mètres, la même à 20 m et à 200 m ;
    - `log` (v3) : log(1 + distance) ; la perte L1 devient une erreur RELATIVE (se tromper de
      10 m à 20 m coûte autant que de 100 m à 200 m), plus proche de la physique : le son
      s'atténue en fonction du logarithme de la distance (environ -6 dB par doublement).

    Paramètres
    ----------
    distance_m : distances en mètres.
    cfg : section `distance` de la configuration (`target_transform`, `target_scale_m`).

    Retour
    ------
    Cibles du réseau, même forme.
    """
    distance_m = np.asarray(distance_m, dtype=np.float64)
    if cfg.get("target_transform", "linear") == "log":
        return np.log1p(distance_m)
    return distance_m / float(cfg["target_scale_m"])


def decode_target(output: NDArray[np.floating], cfg: Mapping[str, Any]) -> NDArray[np.float64]:
    """Sortie du réseau -> distance en mètres (inverse de `encode_target`)."""
    output = np.asarray(output, dtype=np.float64)
    if cfg.get("target_transform", "linear") == "log":
        return np.expm1(output)
    return output * float(cfg["target_scale_m"])


@torch.no_grad()
def _predict(
    model: nn.Module,
    extractor: LogMelExtractor,
    stats: FeatureNormalization,
    waves: NDArray[np.float32],
    cfg: Mapping[str, Any],
    device: torch.device,
) -> NDArray[np.float64]:
    """Distances prédites (m) pour un tableau de fenêtres."""
    model.eval()
    out = []
    batch_size = int(cfg["batch_size"])
    for start in range(0, len(waves), batch_size):
        batch = torch.from_numpy(waves[start : start + batch_size]).to(device)
        out.append(model(_features(extractor, batch, stats)).squeeze(1).cpu().numpy())
    return decode_target(np.concatenate(out), cfg)


def _prediction_table(rows: pd.DataFrame, predicted_m: NDArray[np.float64]) -> pd.DataFrame:
    """Tableau de prédictions : métadonnées + distance prédite + erreur."""
    table = rows[list(PREDICTION_COLUMNS)].reset_index(drop=True).copy()
    table["predicted"] = predicted_m
    table["error"] = table["predicted"] - table["distance"]
    if "seq_start" in rows.columns:  # ordre dans le vol : sert au lissage temporel
        table.insert(2, "seq_start", rows["seq_start"].to_numpy())
    return table


# ---------------------------------------------------------------------------
# 3. Entraînement
# ---------------------------------------------------------------------------
def train_distance_cnn(
    manifest: pd.DataFrame,
    prepared_root: str | Path,
    model_path: str | Path,
    validation_predictions_path: str | Path,
    config: Mapping[str, Any],
    device: str | torch.device | None = None,
) -> DistanceTrainingResult:
    """Entraîne le CNN de distance ; arrêt anticipé sur l'erreur moyenne de validation.

    Les fenêtres `test` ne sont jamais lues ici : la normalisation, l'arrêt anticipé et
    le choix du meilleur modèle n'utilisent que train et val.

    Paramètres
    ----------
    manifest : manifeste DDL avec `split` par session (voir `split.apply_split`).
    prepared_root : dossier `prepared` du Drive partagé.
    model_path : fichier `.pt` à écrire (poids, normalisation, configuration).
    validation_predictions_path : CSV des prédictions de validation.
    config : configuration complète du projet.
    device : périphérique PyTorch ; par défaut CUDA si disponible.

    Retour
    ------
    `DistanceTrainingResult`.
    """
    cfg = config["distance"]
    set_seed(int(config["seed"]))
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rate = int(config["audio"]["sample_rate_hz"])
    batch_size = int(cfg["batch_size"])
    # Nom de la perte d'entraînement dans l'historique : en mètres seulement en linéaire.
    train_key = "train_mae_m" if cfg.get("target_transform", "linear") == "linear" else "train_loss"
    loss_unit = float(cfg["target_scale_m"]) if train_key == "train_mae_m" else 1.0

    train_rows = manifest[manifest["split"] == "train"].reset_index(drop=True)
    val_rows = manifest[manifest["split"] == "val"].reset_index(drop=True)
    if set(train_rows["session"]) & set(val_rows["session"]):
        raise ValueError("Fuite : une session est à la fois en train et en validation.")
    train_waves = prepare_inputs(train_rows, prepared_root, config)
    val_waves = prepare_inputs(val_rows, prepared_root, config)
    train_target = torch.tensor(
        encode_target(train_rows["distance"].to_numpy(), cfg), dtype=torch.float32
    )
    log.info("Entraînement sur %s : train=%d, val=%d", device, len(train_rows), len(val_rows))

    extractor = LogMelExtractor(rate, config["logmel"]).to(device)
    stats = compute_feature_normalization(
        (
            _features(extractor, torch.from_numpy(train_waves[i : i + 256]).to(device), None)
            for i in range(0, len(train_waves), 256)
        ),
        eps=float(config["logmel"]["log_eps"]),
    )
    model = build_distance_cnn(config["cnn"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    loss_fn = nn.L1Loss() if cfg["loss"] == "l1" else nn.SmoothL1Loss(beta=0.1)
    generator = torch.Generator().manual_seed(int(config["seed"]))

    best_mae, best_state, patience, history = float("inf"), None, 0, []
    started = time.monotonic()
    for epoch in range(1, int(cfg["max_epochs"]) + 1):
        model.train()
        order = torch.randperm(len(train_waves), generator=generator).numpy()
        losses = []
        for start in range(0, len(order), batch_size):
            index = order[start : start + batch_size]
            batch = torch.from_numpy(train_waves[index]).to(device)
            features = _features(extractor, batch, stats)
            if bool(cfg["spec_augment"]):
                features = spec_augment(features, config["augment"]["specaugment"])
            loss = loss_fn(model(features).squeeze(1), train_target[index].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        predicted = _predict(model, extractor, stats, val_waves, cfg, device)
        val_mae = float(np.mean(np.abs(predicted - val_rows["distance"].to_numpy())))
        train_value = float(np.mean(losses)) * loss_unit
        history.append({"epoch": epoch, train_key: train_value, "val_mae_m": val_mae})
        log.info("Époque %d : %s %.3f, val %.1f m", epoch, train_key, train_value, val_mae)
        if val_mae < best_mae:
            best_mae, patience = val_mae, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        minutes = (time.monotonic() - started) / 60
        if patience >= int(cfg["early_stopping_patience"]) or minutes > float(
            cfg["max_train_minutes"]
        ):
            log.info("Arrêt après l'époque %d (%.1f min)", epoch, minutes)
            break

    model.load_state_dict(best_state)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "normalization": {"mean": stats.mean, "std": stats.std},
            "config": dict(config),
            "best_validation_mae_m": best_mae,
        },
        model_path,
    )
    predicted = _predict(model, extractor, stats, val_waves, cfg, device)
    validation_predictions_path = Path(validation_predictions_path)
    _prediction_table(val_rows, predicted).to_csv(validation_predictions_path, index=False)
    return DistanceTrainingResult(
        model_path=model_path,
        validation_predictions_path=validation_predictions_path,
        best_validation_mae_m=best_mae,
        epochs_completed=len(history),
        history=tuple(history),
    )


def predict_distance(
    rows: pd.DataFrame,
    prepared_root: str | Path,
    model_path: str | Path,
    device: str | torch.device | None = None,
) -> pd.DataFrame:
    """Applique un modèle sauvegardé à des fenêtres (sert pour le test, une seule fois).

    La configuration utilisée est celle enregistrée avec le modèle : le test est traité
    exactement comme la validation l'a été.

    Paramètres
    ----------
    rows : lignes du manifeste à prédire.
    prepared_root : dossier `prepared` du Drive partagé.
    model_path : fichier écrit par `train_distance_cnn`.
    device : périphérique PyTorch.

    Retour
    ------
    Tableau de prédictions (colonnes `PREDICTION_COLUMNS` + `predicted`, `error`).
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = build_distance_cnn(config["cnn"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    extractor = LogMelExtractor(int(config["audio"]["sample_rate_hz"]), config["logmel"]).to(device)
    stats = FeatureNormalization(**checkpoint["normalization"])
    rows = rows.reset_index(drop=True)
    waves = prepare_inputs(rows, prepared_root, config)
    predicted = _predict(model, extractor, stats, waves, config["distance"], device)
    return _prediction_table(rows, predicted)
