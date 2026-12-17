"""Métriques communes de l'évaluation : rappel, précision, F1, ROC-AUC, fausses alarmes.

Les deux méthodes (baseline et CNN) passent par les mêmes fonctions, avec le seuil
choisi sur la validation. Rien ici ne règle de seuil : on mesure seulement.

Rappel important pour DDL : ce jeu ne contient que des fenêtres « drone ». Sur DDL, seul
le rappel (part des drones trouvés) a un sens ; précision, F1, fausses alarmes et AUC
valent NaN, ce qui évite d'afficher une précision de 100 % trompeuse.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import roc_auc_score

SECONDS_PER_HOUR: float = 3600.0
# Quantile de la loi normale pour un intervalle de confiance à 95 %.
Z_95: float = 1.959964
RECALL_COLUMNS: tuple[str, ...] = ("n", "detected", "recall", "ci_low", "ci_high")


def _safe_ratio(numerator: float, denominator: float) -> float:
    """Division qui renvoie NaN au lieu d'échouer quand le dénominateur est nul."""
    return float(numerator) / float(denominator) if denominator else math.nan


def binary_metrics(
    labels: ArrayLike,
    scores: ArrayLike,
    threshold: float,
    window_s: float,
) -> dict[str, float]:
    """Calcule les métriques de détection pour un seuil fixé.

    Paramètres
    ----------
    labels : étiquettes 0 (pas de drone) / 1 (drone), forme `(n_fenetres,)`.
    scores : scores de la méthode, forme `(n_fenetres,)` ; décision « drone » si score ≥ seuil.
    threshold : seuil choisi sur la validation (jamais sur le test).
    window_s : durée d'une fenêtre (s), pour convertir les fausses alarmes en taux horaire.

    Retour
    ------
    Dictionnaire : effectifs (VP, FP, FN, VN), rappel, précision, F1, taux de fausses
    alarmes, fausses alarmes par heure de bruit, ROC-AUC. Une métrique qui n'a pas de
    sens sur ces données (pas de négatifs, pas de positifs) vaut NaN.
    """
    y = np.asarray(labels).astype(int)
    s = np.asarray(scores, dtype=float)
    if y.shape != s.shape:
        raise ValueError("labels et scores doivent avoir la même forme.")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels doit contenir uniquement 0 et 1.")
    if not np.isfinite(s).all():
        raise ValueError("scores contient des valeurs non finies.")
    predicted = s >= threshold
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    tn = int(np.sum(~predicted & (y == 0)))
    n_positive = tp + fn
    n_negative = fp + tn
    has_both = n_positive > 0 and n_negative > 0
    noise_hours = n_negative * window_s / SECONDS_PER_HOUR
    return {
        "threshold": float(threshold),
        "n_windows": int(y.size),
        "n_drone": n_positive,
        "n_no_drone": n_negative,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": _safe_ratio(tp, n_positive),
        "precision": _safe_ratio(tp, tp + fp) if has_both else math.nan,
        "f1": _safe_ratio(2 * tp, 2 * tp + fp + fn) if has_both else math.nan,
        "false_alarm_rate": _safe_ratio(fp, n_negative),
        "false_alarms_per_hour": _safe_ratio(fp, noise_hours),
        "roc_auc": float(roc_auc_score(y, s)) if has_both else math.nan,
    }


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Intervalle de confiance de Wilson pour une proportion (ici un rappel).

    Pourquoi Wilson plutôt que « p ± 1,96 √(p(1−p)/n) » : il reste dans [0, 1] et reste
    correct quand le rappel est proche de 0 ou de 1, ou quand la tranche a peu de fenêtres.

    Paramètres
    ----------
    successes : nombre de drones détectés.
    n : nombre de fenêtres drone dans la tranche.
    z : quantile de la loi normale (1,96 pour 95 %).

    Retour
    ------
    Couple (borne basse, borne haute) ; (NaN, NaN) si n = 0.
    """
    if n <= 0:
        return math.nan, math.nan
    p = successes / n
    denominator = 1.0 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def _drone_rows(table: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Garde les fenêtres drone et ajoute la décision `detected` (score ≥ seuil)."""
    drones = table.loc[table["label"].astype(int) == 1].copy()
    drones["detected"] = drones["score"].astype(float) >= threshold
    return drones


def _recall_by_key(drones: pd.DataFrame, key: str) -> pd.DataFrame:
    """Rappel et intervalle de Wilson par valeur de `key` (colonne booléenne `detected`)."""
    grouped = drones.groupby(key, sort=True, dropna=False)["detected"]
    table = pd.DataFrame({"n": grouped.size(), "detected": grouped.sum().astype(int)})
    table = table.reset_index()
    table["recall"] = table["detected"] / table["n"]
    bounds = [
        wilson_interval(int(d), int(n)) for d, n in zip(table["detected"], table["n"], strict=True)
    ]
    table["ci_low"] = [low for low, _ in bounds]
    table["ci_high"] = [high for _, high in bounds]
    return table


def recall_by_distance(table: pd.DataFrame, threshold: float, bin_m: float) -> pd.DataFrame:
    """Rappel par tranche de distance (figure principale du projet).

    Paramètres
    ----------
    table : scores au format commun (`score`, `label`, `distance`), typiquement DDL.
    threshold : seuil de la méthode, choisi sur la validation.
    bin_m : largeur d'une tranche (m), `evaluation.distance_bin_m` (25 m).

    Retour
    ------
    Une ligne par tranche [début, fin[ : `bin_start_m`, `bin_end_m`, `n`, `detected`,
    `recall`, `ci_low`, `ci_high`. Les fenêtres sans distance sont ignorées ; les tranches
    vides sont omises.
    """
    if bin_m <= 0:
        raise ValueError("bin_m doit être strictement positif.")
    columns = ["bin_start_m", "bin_end_m", *RECALL_COLUMNS]
    drones = _drone_rows(table, threshold)
    distance = pd.to_numeric(drones["distance"], errors="coerce")
    keep = distance.notna() & (distance >= 0)
    drones = drones.loc[keep].copy()
    if drones.empty:
        return pd.DataFrame(columns=columns)
    drones["bin_start_m"] = np.floor(distance[keep] / bin_m) * bin_m
    result = _recall_by_key(drones, "bin_start_m")
    result["bin_end_m"] = result["bin_start_m"] + bin_m
    return result[columns]


def recall_by_group(table: pd.DataFrame, threshold: float, column: str) -> pd.DataFrame:
    """Rappel par valeur d'une colonne (modèle de drone, session...).

    Paramètres
    ----------
    table : scores au format commun, enrichis de la colonne `column`.
    threshold : seuil de la méthode, choisi sur la validation.
    column : colonne de regroupement, par exemple `drone_model`.

    Retour
    ------
    Une ligne par valeur : `column`, `n`, `detected`, `recall`, `ci_low`, `ci_high`.
    """
    if column not in table.columns:
        raise ValueError(f"Colonne absente de la table de scores : {column}")
    return _recall_by_key(_drone_rows(table, threshold), column)


def summary_table(
    tables: Mapping[tuple[str, str], pd.DataFrame],
    thresholds: Mapping[str, float],
    window_s: float,
) -> pd.DataFrame:
    """Rassemble les métriques de chaque couple (méthode, jeu) dans un seul tableau.

    Paramètres
    ----------
    tables : {(méthode, jeu) : table de scores}, par exemple ("CNN", "test DDL").
    thresholds : {méthode : seuil choisi sur la validation}.
    window_s : durée d'une fenêtre (s).

    Retour
    ------
    Une ligne par couple (méthode, jeu), colonnes de binary_metrics.
    """
    rows = []
    for (method, dataset), table in tables.items():
        metrics = binary_metrics(table["label"], table["score"], thresholds[method], window_s)
        rows.append({"method": method, "dataset": dataset, **metrics})
    return pd.DataFrame(rows)
