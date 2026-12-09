"""Entraînement reproductible du CNN et production des scores de validation."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

from src.data.window_store import NpyWindowStore
from src.features.logmel import (
    FeatureNormalization,
    LogMelExtractor,
    compute_feature_normalization,
    normalize_log_mel,
)
from src.models.cnn import DroneCNN
from src.training.augment import augment_waveforms, spec_augment
from src.utils import get_logger, set_seed

log: logging.Logger = get_logger(__name__)
MANIFEST_COLUMNS: tuple[str, ...] = (
    "window_id",
    "audio_path",
    "audio_index",
    "label",
    "split",
    "hash_audio",
)
SCORE_COLUMNS: tuple[str, ...] = ("id", "score", "label", "distance", "source")


@dataclass(frozen=True)
class TrainingResult:
    """Résumé de l'entraînement et chemins des artefacts produits."""

    model_path: Path
    validation_scores_path: Path
    threshold: float
    best_validation_f1: float
    epochs_completed: int
    history: tuple[dict[str, float], ...]


class ManifestWindowDataset(Dataset[tuple[Tensor, Tensor]]):
    """Dataset PyTorch lisant des fenêtres depuis un manifeste et des `.npy`."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        prepared_root: str | Path,
        window_samples: int,
    ) -> None:
        """Prépare une vue train ou validation sans charger les fichiers en mémoire.

        Paramètres
        ----------
        manifest : lignes d'un seul split, avec les colonnes du contrat provisoire.
        prepared_root : dossier racine des tableaux audio, utilisé pour les chemins relatifs.
        window_samples : nombre d'échantillons par fenêtre mono.
        """
        missing = set(MANIFEST_COLUMNS) - set(manifest.columns)
        if missing:
            raise ValueError(f"Colonnes manquantes dans le manifeste : {sorted(missing)}")
        self.rows = manifest.reset_index(drop=True)
        self.store = NpyWindowStore(prepared_root, window_samples)

    def __len__(self) -> int:
        """Renvoie le nombre de fenêtres du split."""
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        """Lit une fenêtre et son label.

        Paramètres
        ----------
        index : position de la ligne dans le manifeste filtré.

        Retour
        ------
        Onde float32 de forme `(window_samples,)` et label entier 0 ou 1.
        """
        row = self.rows.iloc[index]
        waveform = self.store.read_manifest_row(row)
        return (
            torch.from_numpy(waveform),
            torch.tensor(int(row["label"]), dtype=torch.long),
        )


def _section(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    """Récupère une section YAML et vérifie qu'elle est une table.

    Paramètres
    ----------
    config : configuration complète du projet.
    name : clé de la section attendue, par exemple `training`.

    Retour
    ------
    Mapping des paramètres de la section demandée.

    Lève
    ----
    ValueError si la section est absente ou n'est pas une table.
    """
    section = config.get(name)
    if not isinstance(section, Mapping):
        raise ValueError(f"La configuration doit contenir la section `{name}`.")
    return section


def validate_cnn_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    """Valide le contrat de manifeste et bloque les fuites train/validation.

    Paramètres
    ----------
    manifest : table contenant au minimum `window_id`, `audio_path`, `audio_index`,
        `label`, `split` et `hash_audio`.

    Retour
    ------
    Copie du manifeste avec labels entiers ; les lignes test éventuelles restent intactes.

    Lève
    ----
    ValueError pour un schéma incomplet, une métadonnée invalide ou un hash partagé
    entre train et validation.
    """
    missing = set(MANIFEST_COLUMNS) - set(manifest.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans le manifeste : {sorted(missing)}")
    checked = manifest.copy()
    if checked.empty:
        raise ValueError("Le manifeste CNN est vide.")
    if (
        checked["window_id"].isna().any()
        or (checked["window_id"].astype(str).str.strip() == "").any()
        or checked["window_id"].duplicated().any()
    ):
        raise ValueError("window_id doit être renseigné et unique.")
    if (
        checked["audio_path"].isna().any()
        or (checked["audio_path"].astype(str).str.strip() == "").any()
        or checked["audio_index"].isna().any()
    ):
        raise ValueError("audio_path et audio_index doivent être renseignés.")
    audio_indices = pd.to_numeric(checked["audio_index"], errors="coerce")
    if audio_indices.isna().any() or not np.isfinite(audio_indices.to_numpy()).all():
        raise ValueError("audio_index doit contenir des entiers finis.")
    if (audio_indices % 1 != 0).any():
        raise ValueError("audio_index doit contenir des entiers.")
    checked["audio_index"] = audio_indices.astype(np.int64)
    if (checked["audio_index"] < 0).any():
        raise ValueError("audio_index ne peut pas être négatif.")
    labels = pd.to_numeric(checked["label"], errors="coerce")
    if labels.isna().any() or not labels.isin((0, 1)).all():
        raise ValueError("label doit valoir 0 (pas de drone) ou 1 (drone).")
    checked["label"] = labels.astype(np.int64)
    if not checked["split"].isin(("train", "val", "test")).all():
        raise ValueError("split doit valoir train, val ou test.")
    if (
        checked["hash_audio"].isna().any()
        or (checked["hash_audio"].astype(str).str.strip() == "").any()
    ):
        raise ValueError("hash_audio doit identifier l'enregistrement d'origine.")
    train_hashes = set(checked.loc[checked["split"] == "train", "hash_audio"].astype(str))
    val_hashes = set(checked.loc[checked["split"] == "val", "hash_audio"].astype(str))
    shared_hashes = train_hashes & val_hashes
    if shared_hashes:
        raise ValueError(
            f"Fuite de données : {len(shared_hashes)} hash_audio apparaissent "
            "à la fois dans train et val."
        )
    return checked


def _choose_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Choisit un seuil de probabilité maximisant la F1 de validation.

    Paramètres
    ----------
    labels : labels binaires de forme `(n_fenetres,)`.
    scores : probabilités de classe drone de forme `(n_fenetres,)`.

    Retour
    ------
    Couple `(seuil, F1)` calculé exclusivement sur les fenêtres fournies.
    """
    if labels.size == 0 or np.unique(labels).size < 2:
        raise ValueError("La validation doit contenir les deux classes.")
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = (
        2.0
        * precision[:-1]
        * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], np.finfo(np.float64).eps)
    )
    best_index = int(np.argmax(f1))
    return float(thresholds[best_index]), float(f1[best_index])


def _feature_batches(
    loader: Iterable[tuple[Tensor, Tensor]],
    extractor: LogMelExtractor,
    device: torch.device,
) -> Iterable[Tensor]:
    """Transforme les lots audio en log-mel sans les conserver tous en mémoire.

    Paramètres
    ----------
    loader : itérable de couples audio/label ; audio de forme `(lot, échantillons)`.
    extractor : module log-mel configuré avec les paramètres du projet.
    device : périphérique de calcul utilisé pour l'extraction.

    Retour
    ------
    Itérable de tenseurs `(lot, bandes Mel, trames)` du train.
    """
    extractor.eval()
    with torch.no_grad():
        for waveforms, _ in loader:
            yield extractor(waveforms.to(device, non_blocking=True))


def _predict_loader(
    model: DroneCNN,
    extractor: LogMelExtractor,
    stats: FeatureNormalization,
    loader: Iterable[tuple[Tensor, Tensor]],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcule les labels et probabilités positives d'un chargeur ordonné.

    Paramètres
    ----------
    model : CNN binaire déjà entraîné ou en cours d'entraînement.
    extractor : transformée log-mel utilisée à l'entraînement.
    stats : normalisation calculée sur le train.
    loader : chargeur d'audio sans mélange, pour préserver l'ordre des lignes.
    device : périphérique sur lequel se trouvent le CNN et les log-mel.

    Retour
    ------
    Deux tableaux `(n_fenetres,)` : labels réels et probabilités `P(drone)`.
    """
    model.eval()
    labels: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    with torch.no_grad():
        for waveforms, batch_labels in loader:
            waveforms = waveforms.to(device, non_blocking=True)
            features = normalize_log_mel(extractor(waveforms), stats)
            probabilities = torch.softmax(model(features), dim=1)[:, 1]
            labels.append(batch_labels.cpu().numpy())
            scores.append(probabilities.cpu().numpy())
    return np.concatenate(labels), np.concatenate(scores)


def _make_score_table(
    manifest: pd.DataFrame,
    scores: np.ndarray,
    default_source: str,
) -> pd.DataFrame:
    """Formate les scores selon le schéma commun de l'évaluation.

    Paramètres
    ----------
    manifest : lignes dans le même ordre que le tableau de scores.
    scores : probabilités de drone de forme `(n_fenetres,)`.
    default_source : origine globale utilisée seulement si la colonne source manque.

    Retour
    ------
    Table de cinq colonnes : `id`, `score`, `label`, `distance`, `source`.
    """
    if len(manifest) != len(scores):
        raise ValueError("Le nombre de scores doit correspondre au nombre de lignes du manifeste.")
    table = pd.DataFrame(
        {
            "id": manifest["window_id"].astype(str).to_numpy(),
            "score": scores,
            "label": manifest["label"].astype(int).to_numpy(),
            "distance": (
                pd.to_numeric(manifest["distance"], errors="coerce").to_numpy()
                if "distance" in manifest
                else np.nan
            ),
            "source": (
                manifest["source"].fillna(default_source).astype(str).to_numpy()
                if "source" in manifest
                else default_source
            ),
        },
        columns=SCORE_COLUMNS,
    )
    return table


def train_cnn(
    manifest_path: str | Path,
    prepared_root: str | Path,
    model_path: str | Path,
    validation_scores_path: str | Path,
    config: Mapping[str, Any],
    device: str | torch.device | None = None,
) -> TrainingResult:
    """Entraîne le CNN, règle le seuil sur la validation et sauvegarde les artefacts.

    Paramètres
    ----------
    manifest_path : CSV train/val respectant le contrat documenté dans `docs/03_cnn.md`.
    prepared_root : dossier contenant les fichiers `.npy` de fenêtres int16.
    model_path : destination du checkpoint dans le dossier partagé (Drive sur Colab).
    validation_scores_path : destination du CSV de scores de validation.
    config : configuration complète chargée depuis `configs/default.yaml`.
    device : périphérique PyTorch ; par défaut CUDA si disponible, sinon CPU.

    Retour
    ------
    Chemins des artefacts, seuil optimisant la F1 de validation et historique d'entraînement.

    Notes
    -----
    Les lignes du split test ne sont jamais lues par cette fonction. La normalisation,
    l'arrêt anticipé et le seuil utilisent uniquement train/val.
    """
    training_config = _section(config, "training")
    audio_config = _section(config, "audio")
    logmel_config = _section(config, "logmel")
    model_config = _section(config, "cnn")
    augment_config = _section(config, "augment")
    set_seed(int(config["seed"]))
    sample_rate_hz = int(audio_config["sample_rate_hz"])
    window_samples = round(float(audio_config["window_s"]) * sample_rate_hz)
    table = validate_cnn_manifest(pd.read_csv(manifest_path))
    train_rows = table.loc[table["split"] == "train"].reset_index(drop=True)
    val_rows = table.loc[table["split"] == "val"].reset_index(drop=True)
    if train_rows.empty or val_rows.empty:
        raise ValueError("Le manifeste doit contenir des fenêtres train et val.")
    if train_rows["label"].nunique() != 2 or val_rows["label"].nunique() != 2:
        raise ValueError("Train et validation doivent chacun contenir les deux classes.")

    selected_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if selected_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA a été demandé, mais aucun GPU CUDA n'est disponible.")
    log.info(
        "Entraînement sur %s ; fenêtres train=%d, validation=%d",
        selected_device,
        len(train_rows),
        len(val_rows),
    )

    train_dataset = ManifestWindowDataset(train_rows, prepared_root, window_samples)
    val_dataset = ManifestWindowDataset(val_rows, prepared_root, window_samples)
    labels = train_rows["label"].to_numpy(dtype=np.int64)
    class_counts = np.bincount(labels, minlength=2)
    sample_weights = torch.as_tensor(1.0 / class_counts[labels], dtype=torch.double)
    sampler_generator = torch.Generator().manual_seed(int(config["seed"]))
    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(train_dataset),
        replacement=True,
        generator=sampler_generator,
    )
    batch_size = int(training_config["batch_size"])
    num_workers = int(training_config["num_workers"])
    pin_memory = selected_device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )

    normalization_limit = min(
        len(train_dataset), int(training_config["normalization_max_examples"])
    )
    if normalization_limit <= 0:
        raise ValueError("normalization_max_examples doit être strictement positif.")
    normalization_generator = torch.Generator().manual_seed(int(config["seed"]))
    normalization_indices = torch.randperm(len(train_dataset), generator=normalization_generator)[
        :normalization_limit
    ].tolist()
    normalization_loader = DataLoader(
        Subset(train_dataset, normalization_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )

    extractor = LogMelExtractor(sample_rate_hz, logmel_config).to(selected_device)
    model = DroneCNN(model_config).to(selected_device)
    started_at = time.monotonic()
    feature_stats = compute_feature_normalization(
        _feature_batches(normalization_loader, extractor, selected_device),
        eps=float(logmel_config["log_eps"]),
    )
    log.info(
        "Normalisation train calculée sur %d fenêtres : moyenne=%.4f, écart-type=%.4f",
        normalization_limit,
        feature_stats.mean,
        feature_stats.std,
    )

    negative_rows = train_rows.loc[train_rows["label"] == 0].reset_index(drop=True)
    negative_dataset = ManifestWindowDataset(negative_rows, prepared_root, window_samples)
    augmentation_generator = torch.Generator().manual_seed(int(config["seed"]) + 1)
    specaugment_generator = torch.Generator(device=selected_device).manual_seed(
        int(config["seed"]) + 2
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    max_seconds = float(training_config["max_train_minutes"]) * 60.0
    history: list[dict[str, float]] = []
    best_f1 = -1.0
    best_threshold = 0.5
    best_scores: np.ndarray | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    model_destination = Path(model_path)
    scores_destination = Path(validation_scores_path)
    model_destination.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, int(training_config["max_epochs"]) + 1):
        model.train()
        batch_losses: list[float] = []
        time_limit_reached = False
        for waveforms, batch_labels in train_loader:
            if time.monotonic() - started_at >= max_seconds:
                time_limit_reached = True
                break
            if len(negative_dataset):
                noise_indices = torch.randint(
                    len(negative_dataset),
                    (len(waveforms),),
                    generator=augmentation_generator,
                )
                noise_waveforms = torch.stack(
                    [negative_dataset[int(index)][0] for index in noise_indices]
                )
            else:
                noise_waveforms = None
            waveforms = augment_waveforms(
                waveforms,
                batch_labels,
                noise_waveforms,
                augment_config,
                sample_rate_hz,
                augmentation_generator,
            ).to(selected_device, non_blocking=True)
            batch_labels = batch_labels.to(selected_device, non_blocking=True)
            features = normalize_log_mel(extractor(waveforms), feature_stats)
            features = spec_augment(
                features,
                augment_config["specaugment"],
                specaugment_generator,
            )
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), batch_labels)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach()))

        if not batch_losses:
            raise TimeoutError(
                "Le budget de calcul est épuisé avant la première mise à jour du modèle."
            )
        val_labels, val_scores = _predict_loader(
            model, extractor, feature_stats, val_loader, selected_device
        )
        threshold, validation_f1 = _choose_f1_threshold(val_labels, val_scores)
        mean_loss = float(np.mean(batch_losses))
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": mean_loss,
                "validation_f1": validation_f1,
                "threshold": threshold,
            }
        )
        log.info(
            "Époque %d | perte=%.4f | F1 val=%.4f | seuil=%.4f | lots=%d",
            epoch,
            mean_loss,
            validation_f1,
            threshold,
            len(batch_losses),
        )
        if validation_f1 > best_f1:
            best_f1 = validation_f1
            best_threshold = threshold
            best_scores = val_scores.copy()
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_config": dict(model_config),
                    "feature_config": dict(logmel_config),
                    "sample_rate_hz": sample_rate_hz,
                    "feature_mean": feature_stats.mean,
                    "feature_std": feature_stats.std,
                    "threshold": best_threshold,
                    "best_validation_f1": best_f1,
                    "epoch": best_epoch,
                },
                model_destination,
            )
        else:
            epochs_without_improvement += 1
        if (
            time_limit_reached
            or epochs_without_improvement >= int(training_config["early_stopping_patience"])
            or time.monotonic() - started_at >= max_seconds
        ):
            break

    if best_scores is None:
        raise RuntimeError("Aucun checkpoint valide n'a été produit.")
    checkpoint = torch.load(model_destination, map_location=selected_device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    scores_table = _make_score_table(val_rows, best_scores, default_source="DADS")
    scores_destination.parent.mkdir(parents=True, exist_ok=True)
    scores_table.to_csv(scores_destination, index=False)
    elapsed_minutes = (time.monotonic() - started_at) / 60.0
    log.info(
        "Meilleur modèle époque %d | F1 val=%.4f | durée=%.1f min | modèle=%s | scores=%s",
        best_epoch,
        best_f1,
        elapsed_minutes,
        model_destination,
        scores_destination,
    )
    return TrainingResult(
        model_path=model_destination,
        validation_scores_path=scores_destination,
        threshold=best_threshold,
        best_validation_f1=best_f1,
        epochs_completed=len(history),
        history=tuple(history),
    )


def predict_manifest(
    manifest_path: str | Path,
    prepared_root: str | Path,
    model_path: str | Path,
    output_path: str | Path,
    config: Mapping[str, Any],
    split: str,
    default_source: str = "",
    device: str | torch.device | None = None,
) -> pd.DataFrame:
    """Produit des scores probabilistes pour un split donné, sans régler de seuil.

    Paramètres
    ----------
    manifest_path : CSV respectant le contrat provisoire de fenêtres.
    prepared_root : dossier contenant les tableaux audio `.npy`.
    model_path : checkpoint créé par `train_cnn`.
    output_path : destination du CSV commun `id, score, label, distance, source`.
    config : configuration du projet, notamment `audio` et `training.batch_size`.
    split : split explicitement demandé (`val` ou `test`).
    default_source : valeur de remplacement si le manifeste n'a pas de colonne source.
    device : périphérique PyTorch, ou choix automatique CUDA/CPU.

    Retour
    ------
    DataFrame de scores de forme `(n_fenetres, 5)` ; `score` est P(drone).

    Notes
    -----
    Cette fonction ne choisit pas de seuil et n'utilise pas les labels pour modifier
    les scores. Elle ne doit être appelée sur le test qu'une seule fois, à l'évaluation finale.
    """
    if split not in ("val", "test"):
        raise ValueError("La prédiction accepte uniquement les splits val ou test.")
    table = validate_cnn_manifest(pd.read_csv(manifest_path))
    rows = table.loc[table["split"] == split].reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"Aucune fenêtre pour le split `{split}`.")
    audio_config = _section(config, "audio")
    training_config = _section(config, "training")
    sample_rate_hz = int(audio_config["sample_rate_hz"])
    window_samples = round(float(audio_config["window_s"]) * sample_rate_hz)
    selected_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint = torch.load(model_path, map_location=selected_device, weights_only=True)
    model = DroneCNN(checkpoint["model_config"]).to(selected_device)
    model.load_state_dict(checkpoint["model_state"])
    extractor = LogMelExtractor(sample_rate_hz, checkpoint["feature_config"]).to(selected_device)
    stats = FeatureNormalization(
        mean=float(checkpoint["feature_mean"]),
        std=float(checkpoint["feature_std"]),
    )
    dataset = ManifestWindowDataset(rows, prepared_root, window_samples)
    loader = DataLoader(
        dataset,
        batch_size=int(training_config["batch_size"]),
        shuffle=False,
        num_workers=int(training_config["num_workers"]),
        pin_memory=selected_device.type == "cuda",
    )
    _, scores = _predict_loader(model, extractor, stats, loader, selected_device)
    score_table = _make_score_table(rows, scores, default_source)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    score_table.to_csv(destination, index=False)
    log.info("Scores %s écrits : %d fenêtres -> %s", split, len(score_table), destination)
    return score_table
