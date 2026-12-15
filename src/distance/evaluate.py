"""Évaluation de l'estimation de distance : erreurs en mètres, références simples, figures.

Deux références servent à juger le CNN (un chiffre seul ne veut rien dire) :
- « moyenne du train » : répondre toujours la distance moyenne vue à l'entraînement ;
- « niveau sonore » : régression linéaire de la distance sur le niveau RMS de la fenêtre.
Si le CNN ne fait pas mieux que la seconde, il n'a appris que le volume.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def distance_metrics(predicted: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """Erreurs globales en mètres.

    Paramètres
    ----------
    predicted, true : distances prédites et vraies (m), même forme.

    Retour
    ------
    `n`, `mae_m` (erreur absolue moyenne), `median_ae_m`, `rmse_m`, `bias_m` (erreur
    moyenne signée : > 0 si le modèle surestime), `r2` (part de variance expliquée).
    """
    error = np.asarray(predicted, dtype=float) - np.asarray(true, dtype=float)
    variance = float(np.var(true))
    return {
        "n": float(error.size),
        "mae_m": float(np.mean(np.abs(error))),
        "median_ae_m": float(np.median(np.abs(error))),
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "bias_m": float(np.mean(error)),
        "r2": float(1 - np.mean(error**2) / variance) if variance > 0 else float("nan"),
    }


def metrics_by_bin(predictions: pd.DataFrame, bin_m: float) -> pd.DataFrame:
    """Erreurs par tranche de distance vraie (et par modèle de drone).

    Paramètres
    ----------
    predictions : tableau avec `distance`, `predicted`, `drone_model`.
    bin_m : largeur des tranches (25 m).

    Retour
    ------
    Une ligne par (tranche, modèle) : `n`, `mae_m`, `bias_m`.
    """
    table = predictions.assign(
        distance_bin_m=(predictions["distance"] // bin_m * bin_m).astype(int),
        abs_error=(predictions["predicted"] - predictions["distance"]).abs(),
        signed_error=predictions["predicted"] - predictions["distance"],
    )
    return (
        table.groupby(["distance_bin_m", "drone_model"])
        .agg(n=("abs_error", "size"), mae_m=("abs_error", "mean"), bias_m=("signed_error", "mean"))
        .round(1)
        .reset_index()
    )


def reference_predictions(train: pd.DataFrame, target: pd.DataFrame) -> dict[str, np.ndarray]:
    """Prédictions des deux références, apprises sur le train seulement.

    Paramètres
    ----------
    train : fenêtres d'entraînement (`distance`, `rms_dbfs`).
    target : fenêtres à prédire (`rms_dbfs`).

    Retour
    ------
    `{"moyenne_train": ..., "niveau_sonore": ...}`, distances prédites (m).
    """
    mean = float(train["distance"].mean())
    slope, intercept = np.polyfit(train["rms_dbfs"], train["distance"], deg=1)
    return {
        "moyenne_train": np.full(len(target), mean),
        "niveau_sonore": slope * target["rms_dbfs"].to_numpy() + intercept,
    }


def compare_with_references(
    train: pd.DataFrame, rows: pd.DataFrame, cnn_predicted: np.ndarray
) -> pd.DataFrame:
    """Tableau CNN contre références sur les mêmes fenêtres.

    Paramètres
    ----------
    train : fenêtres d'entraînement (pour ajuster les références).
    rows : fenêtres évaluées (`distance`, `rms_dbfs`), dans l'ordre de `cnn_predicted`.
    cnn_predicted : distances prédites par le CNN (m).

    Retour
    ------
    Une ligne par méthode, colonnes de `distance_metrics`.
    """
    true = rows["distance"].to_numpy()
    methods = {"CNN": np.asarray(cnn_predicted), **reference_predictions(train, rows)}
    table = pd.DataFrame({name: distance_metrics(p, true) for name, p in methods.items()}).T
    return table.round(2)


def plot_predictions(
    predictions: pd.DataFrame, title: str, path: str | Path, config: Mapping[str, Any]
) -> plt.Figure:
    """Deux graphiques : distance prédite contre vraie, et erreur moyenne par tranche.

    Paramètres
    ----------
    predictions : tableau avec `distance`, `predicted`, `drone_model`.
    title : titre commun (ex. « Validation »).
    path : fichier PNG à écrire.
    config : configuration (tranches et résolution des figures).

    Retour
    ------
    La figure matplotlib.
    """
    bin_m = float(config["evaluation"]["distance_bin_m"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    top = float(max(predictions["distance"].max(), predictions["predicted"].max())) * 1.05
    for model, rows in predictions.groupby("drone_model"):
        left.scatter(rows["distance"], rows["predicted"], s=4, alpha=0.35, label=model)
    left.plot([0, top], [0, top], color="black", linewidth=1, label="prédiction parfaite")
    left.set_xlim(0, top)
    left.set_ylim(0, top)
    left.set_xlabel("Distance vraie (m)")
    left.set_ylabel("Distance prédite (m)")
    left.legend(markerscale=3)
    by_bin = metrics_by_bin(predictions, bin_m).pivot_table(
        index="distance_bin_m", columns="drone_model", values="mae_m"
    )
    by_bin.plot.bar(ax=right, width=0.8)
    right.set_xlabel(f"Distance vraie (tranches de {bin_m:.0f} m)")
    right.set_ylabel("Erreur absolue moyenne (m)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=int(config["evaluation"]["figure_dpi"]))
    return fig


def errors_by_session(predictions: pd.DataFrame, name: str) -> pd.DataFrame:
    """Erreur absolue moyenne de chaque vol (sert à comparer deux versions vol par vol).

    Paramètres
    ----------
    predictions : tableau avec `session`, `distance`, `error`.
    name : nom de la version (ex. `v1`), utilisé dans le nom de colonne.

    Retour
    ------
    Une ligne par session : `distance_mediane_m`, `erreur_<name>_m`.
    """
    return predictions.groupby("session").agg(
        distance_mediane_m=("distance", "median"),
        **{f"erreur_{name}_m": ("error", lambda e: float(np.abs(e).mean()))},
    )
