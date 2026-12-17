"""Figures du rapport (PNG haute résolution, enregistrées dans results/).

1. Rappel en fonction de la distance DDL, les deux méthodes sur le même graphique.
2. Courbes ROC sur la validation DADS (seul jeu qui contient les deux classes).
3. Distribution des scores : validation (drone / pas drone) et test DDL, avec le seuil.
   Elle montre directement si les drones de DDL ressemblent à ceux de la validation.

Les fonctions renvoient la figure : le notebook l'affiche, elle est déjà enregistrée.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import roc_auc_score, roc_curve

# Une couleur fixe par méthode, pour que toutes les figures se lisent de la même façon.
METHOD_COLORS: dict[str, str] = {"Baseline": "#1f77b4", "CNN": "#d62728"}
FALLBACK_COLORS: tuple[str, ...] = ("#2ca02c", "#9467bd", "#8c564b", "#e377c2")


def method_color(method: str, index: int) -> str:
    """Couleur d'une méthode : fixe pour Baseline et CNN, sinon une couleur de secours."""
    return METHOD_COLORS.get(method, FALLBACK_COLORS[index % len(FALLBACK_COLORS)])


def _save(fig: Figure, path: str | Path, dpi: int) -> None:
    """Enregistre la figure en PNG (dossier créé si besoin)."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=dpi, bbox_inches="tight")


def plot_recall_vs_distance(
    curves: Mapping[str, pd.DataFrame],
    path: str | Path,
    dpi: int,
    title: str = "Part des drones détectés selon la distance (test DDL)",
) -> Figure:
    """Rappel par tranche de distance, une courbe par méthode, avec intervalle à 95 %.

    Paramètres
    ----------
    curves : {méthode : sortie de metrics.recall_by_distance}.
    path : fichier PNG de destination.
    dpi : résolution (evaluation.figure_dpi).
    title : titre de la figure.

    Retour
    ------
    La figure matplotlib (déjà enregistrée).
    """
    fig, ax = plt.subplots(figsize=(9, 4.8))
    counts_ax = ax.twinx()
    bins: pd.DataFrame | None = None
    for index, (method, curve) in enumerate(curves.items()):
        if curve.empty:
            continue
        centres = (curve["bin_start_m"] + curve["bin_end_m"]) / 2
        color = method_color(method, index)
        ax.plot(centres, curve["recall"], marker="o", color=color, label=method, zorder=3)
        ax.fill_between(
            centres, curve["ci_low"], curve["ci_high"], color=color, alpha=0.15, zorder=2
        )
        bins = curve if bins is None else bins
    if bins is not None:
        width = float((bins["bin_end_m"] - bins["bin_start_m"]).iloc[0])
        counts_ax.bar(
            bins["bin_start_m"] + width / 2,
            bins["n"],
            width=width * 0.9,
            color="0.85",
            zorder=0,
        )
        # Barres limitées au tiers bas du graphique : elles informent sans masquer les courbes.
        counts_ax.set_ylim(0, 3 * float(bins["n"].max()))
        ticks = list(bins["bin_start_m"]) + [float(bins["bin_end_m"].iloc[-1])]
        ax.set_xticks(ticks)
    counts_ax.set_ylabel("fenêtres drone par tranche", color="0.5")
    counts_ax.tick_params(axis="y", colors="0.5")
    # Les barres d'effectif restent derrière les courbes.
    ax.set_zorder(counts_ax.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("distance du drone (m), tranches de 25 m")
    ax.set_ylabel("rappel (part des drones détectés)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    _save(fig, path, dpi)
    return fig


def plot_roc_curves(
    tables: Mapping[str, pd.DataFrame],
    path: str | Path,
    dpi: int,
    title: str = "Courbes ROC (validation DADS)",
) -> Figure:
    """Courbes ROC des méthodes sur un jeu qui contient drones et non-drones.

    Paramètres
    ----------
    tables : {méthode : table de scores (`label`, `score`)} ; les deux classes requises.
    path : fichier PNG de destination.
    dpi : résolution.
    title : titre de la figure.

    Retour
    ------
    La figure matplotlib (déjà enregistrée).
    """
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for index, (method, table) in enumerate(tables.items()):
        labels = table["label"].astype(int).to_numpy()
        scores = table["score"].astype(float).to_numpy()
        if np.unique(labels).size < 2:
            raise ValueError(f"{method} : la ROC demande des fenêtres des deux classes.")
        fpr, tpr, _ = roc_curve(labels, scores)
        auc = roc_auc_score(labels, scores)
        ax.plot(fpr, tpr, color=method_color(method, index), label=f"{method} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="0.6", ls="--", label="hasard")
    ax.set_xlabel("taux de fausses alarmes")
    ax.set_ylabel("rappel")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    _save(fig, path, dpi)
    return fig


def plot_score_distributions(
    validation: Mapping[str, pd.DataFrame],
    test: Mapping[str, pd.DataFrame],
    thresholds: Mapping[str, float],
    path: str | Path,
    dpi: int,
    test_name: str = "test DDL (drones)",
) -> Figure:
    """Histogrammes des scores : validation par classe, test, et seuil de chaque méthode.

    Pourquoi : si les drones du test ont des scores proches de ceux des non-drones de la
    validation, la méthode ne reconnaît pas ces drones (changement de domaine), quel que
    soit le seuil.

    Paramètres
    ----------
    validation : {méthode : scores de validation (deux classes)}.
    test : {méthode : scores du test}.
    thresholds : {méthode : seuil choisi sur la validation}.
    path : fichier PNG de destination.
    dpi : résolution.
    test_name : légende du test.

    Retour
    ------
    La figure matplotlib (déjà enregistrée).
    """
    methods = list(validation)
    fig, axes = plt.subplots(len(methods), 1, figsize=(9, 3.2 * len(methods)), squeeze=False)
    edges = np.linspace(0.0, 1.0, 51)
    for ax, method in zip(axes[:, 0], methods, strict=True):
        val = validation[method]
        series = {
            "validation : pas drone": val.loc[val["label"] == 0, "score"],
            "validation : drone": val.loc[val["label"] == 1, "score"],
            test_name: test[method].loc[test[method]["label"] == 1, "score"],
        }
        for (name, scores), color in zip(
            series.items(), ("0.55", "#2ca02c", "#ff7f0e"), strict=True
        ):
            values = np.clip(scores.astype(float).to_numpy(), 0.0, 1.0)
            weights = np.full(values.shape, 1.0 / max(values.size, 1))
            ax.hist(values, bins=edges, weights=weights, alpha=0.55, color=color, label=name)
        ax.axvline(thresholds[method], color="black", ls="--", label="seuil (validation)")
        ax.set_title(method)
        ax.set_xlabel("score")
        ax.set_ylabel("part des fenêtres")
        ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, path, dpi)
    return fig
