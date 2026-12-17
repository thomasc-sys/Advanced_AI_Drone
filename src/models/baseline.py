"""Baseline harmonique : 5 calculs écrits à la main + 1 agrégation, sans apprentissage.

Idée physique : les hélices d'un drone frappent l'air à un rythme régulier. Le son contient
une fondamentale f0 (≈ 80 à 400 Hz pour un petit drone) et ses harmoniques 2·f0, 3·f0...
Dans le spectre, cela dessine un « peigne » de raies qui dépasse du bruit de fond.

Les 5 calculs, pour chaque fenêtre de 0,5 s :
1. spectre de puissance en dB (src/features/stft.py) ;
2. plancher de bruit : médiane glissante le long des fréquences ;
3. émergence = spectre − plancher (rapport signal/bruit local, en dB) ;
4. somme harmonique S(f0) : pour chaque f0 candidate, somme de l'émergence aux k·f0 ;
   on garde la meilleure f0 ;
5. régularité du peigne : émergence et décalage de chaque dent, contraste du pic de S(f0).

Agrégation : 4 indicateurs ramenés entre 0 et 1 puis pondérés → score ∈ [0, 1].
Seuls deux nombres sont réglés sur la validation : τ (seuil d'une dent, en dB) et le seuil
de décision sur le score, choisi comme pour le CNN (F1 maximale).

Les caractéristiques « brutes » (calculs 1 à 5) ne dépendent pas de τ : on les calcule une
fois, puis on teste plusieurs τ sans recalculer les spectres.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.ndimage import maximum_filter1d, median_filter
from sklearn.metrics import precision_recall_curve

from src.data.window_store import NpyWindowStore
from src.features.stft import frequency_axis, power_spectrum_db
from src.utils import get_logger

if TYPE_CHECKING:
    from matplotlib.axes import Axes

log: logging.Logger = get_logger(__name__)

# Format commun des scores, lu par l'évaluation (étape 4) ; identique à celui du CNN.
SCORE_COLUMNS: tuple[str, ...] = ("id", "score", "label", "distance", "source")
# Petit nombre évitant une division par zéro dans le contraste (pas un réglage).
_EPS: float = 1e-9


@dataclass(frozen=True)
class CombGrid:
    """Grille des peignes testés, précalculée une fois pour toutes les fenêtres.

    f0_hz : fondamentales candidates, forme `(n_f0,)`.
    bin_index : case du spectre de chaque dent, forme `(n_harmonics, n_f0)`.
    tolerance_bins : demi-largeur de la tolérance autour de chaque dent (cases).
    resolution_hz : largeur d'une case du spectre (Hz).
    """

    f0_hz: NDArray[np.float64]
    bin_index: NDArray[np.int64]
    tolerance_bins: int
    resolution_hz: float


@dataclass(frozen=True)
class TuningResult:
    """Réglage retenu sur la validation.

    tau_db : seuil d'une dent (dB au-dessus du plancher).
    threshold : seuil sur le score ∈ [0, 1] : drone si score ≥ threshold.
    f1 : F1 de validation obtenue avec ce réglage.
    grid : une ligne par τ testé (meilleur seuil et F1 pour ce τ).
    """

    tau_db: float
    threshold: float
    f1: float
    grid: pd.DataFrame


def feature_names(n_harmonics: int) -> list[str]:
    """Noms des colonnes du vecteur de caractéristiques brutes.

    Paramètres
    ----------
    n_harmonics : nombre de dents du peigne examinées.

    Retour
    ------
    `["f0_hz", "contrast", "emergence_1"..., "offset_1"...]`, longueur `2 + 2 × n_harmonics`.
    """
    emergences = [f"emergence_{k}" for k in range(1, n_harmonics + 1)]
    offsets = [f"offset_{k}" for k in range(1, n_harmonics + 1)]
    return ["f0_hz", "contrast", *emergences, *offsets]


def build_comb_grid(n_samples: int, sample_rate_hz: float, comb_cfg: Mapping[str, Any]) -> CombGrid:
    """Précalcule, pour chaque f0 candidate, la case du spectre de chacune de ses dents.

    Pourquoi : la somme harmonique teste ~320 fondamentales × 8 dents pour chaque fenêtre ;
    avec les indices précalculés, elle se fait en une seule opération NumPy.

    Paramètres
    ----------
    n_samples : nombre d'échantillons d'une fenêtre (8 000).
    sample_rate_hz : fréquence d'échantillonnage (Hz).
    comb_cfg : section `baseline.comb` (f0_min_hz, f0_max_hz, f0_step_hz, n_harmonics,
        tolerance_hz).

    Retour
    ------
    CombGrid. Lève ValueError si la dernière dent dépasse la fréquence de Nyquist.
    """
    resolution_hz = sample_rate_hz / n_samples
    n_bins = n_samples // 2 + 1
    f0_hz = np.arange(
        float(comb_cfg["f0_min_hz"]),
        float(comb_cfg["f0_max_hz"]) + float(comb_cfg["f0_step_hz"]) / 2,
        float(comb_cfg["f0_step_hz"]),
    )
    harmonics = np.arange(1, int(comb_cfg["n_harmonics"]) + 1)
    bin_index = np.rint(np.outer(harmonics, f0_hz) / resolution_hz).astype(np.int64)
    tolerance_bins = int(round(float(comb_cfg["tolerance_hz"]) / resolution_hz))
    if bin_index.max() + tolerance_bins >= n_bins:
        raise ValueError(
            "La dernière dent du peigne dépasse la fréquence de Nyquist : réduire "
            "n_harmonics ou f0_max_hz."
        )
    return CombGrid(f0_hz, bin_index, tolerance_bins, resolution_hz)


def noise_floor_db(
    power_db: NDArray[np.float64], resolution_hz: float, noise_cfg: Mapping[str, Any]
) -> NDArray[np.float64]:
    """Calcul 2 : estime le plancher de bruit à chaque fréquence.

    Pourquoi une médiane le long des fréquences : le bruit change selon le lieu et le moment,
    un seuil fixe ne marcherait pas partout. Autour de chaque case, la médiane des cases
    voisines suit le « tas » de bruit et ignore les raies du drone, rares et étroites ; une
    moyenne serait tirée vers le haut par ces raies.

    Paramètres
    ----------
    power_db : spectre en dB, forme `(n_bins,)`.
    resolution_hz : largeur d'une case (Hz).
    noise_cfg : section `baseline.noise_floor` (method, freq_median_hz).

    Retour
    ------
    Plancher en dB, même forme que `power_db`.
    """
    if noise_cfg["method"] != "freq_median":
        raise ValueError(f"Méthode de plancher non prise en charge : {noise_cfg['method']}.")
    size = int(round(float(noise_cfg["freq_median_hz"]) / resolution_hz)) | 1  # taille impaire
    return median_filter(power_db, size=size, mode="nearest")


def window_features(
    waveform: NDArray[np.floating], grid: CombGrid, baseline_cfg: Mapping[str, Any]
) -> NDArray[np.float64]:
    """Calculs 1 à 5 sur une fenêtre : caractéristiques brutes, indépendantes de τ.

    Paramètres
    ----------
    waveform : onde mono `(n_samples,)` dans [-1, 1].
    grid : grille des peignes (build_comb_grid), construite pour cette taille de fenêtre.
    baseline_cfg : section `baseline` de la configuration.

    Retour
    ------
    Vecteur `(2 + 2 × n_harmonics,)` : f0 retenue (Hz), contraste du pic de S(f0), émergence
    de chaque dent (dB), décalage de chaque dent par rapport à k·f0 (Hz). Ordre : feature_names.
    """
    power_db = power_spectrum_db(waveform, baseline_cfg["spectrum"])  # calcul 1
    floor_db = noise_floor_db(power_db, grid.resolution_hz, baseline_cfg["noise_floor"])  # 2
    emergence_db = power_db - floor_db  # calcul 3
    # Tolérance : on prend le maximum de l'émergence dans ±tolérance autour de chaque dent,
    # pour absorber le vibrato du moteur et l'arrondi de k·f0 à la case la plus proche.
    best_near = maximum_filter1d(emergence_db, size=2 * grid.tolerance_bins + 1, mode="nearest")
    # Calcul 4 : somme harmonique. Seule l'émergence positive « vote » : une dent sous le
    # plancher ne doit pas pénaliser une f0 dont les autres dents sont nettes.
    comb_sum = np.clip(best_near[grid.bin_index], 0.0, None).sum(axis=0)
    best = int(np.argmax(comb_sum))
    contrast = float(comb_sum[best] / (np.median(comb_sum) + _EPS))
    # Calcul 5 : pour la f0 retenue, émergence et position réelle de chaque dent.
    n_harmonics = grid.bin_index.shape[0]
    emergence_k = np.empty(n_harmonics)
    offset_k = np.empty(n_harmonics)
    width = grid.tolerance_bins
    for k in range(n_harmonics):
        centre = int(grid.bin_index[k, best])
        neighbourhood = emergence_db[centre - width : centre + width + 1]
        peak = int(np.argmax(neighbourhood))
        emergence_k[k] = neighbourhood[peak]
        offset_k[k] = abs(peak - width) * grid.resolution_hz
    return np.concatenate([[grid.f0_hz[best], contrast], emergence_k, offset_k])


def compute_features(
    waveforms: Iterable[NDArray[np.floating]],
    sample_rate_hz: float,
    window_samples: int,
    baseline_cfg: Mapping[str, Any],
) -> NDArray[np.float64]:
    """Applique window_features à une suite de fenêtres.

    Paramètres
    ----------
    waveforms : fenêtres mono, chacune de forme `(window_samples,)`.
    sample_rate_hz : fréquence d'échantillonnage (Hz).
    window_samples : nombre d'échantillons par fenêtre (8 000).
    baseline_cfg : section `baseline`.

    Retour
    ------
    Matrice `(n_fenetres, 2 + 2 × n_harmonics)` ; colonnes dans l'ordre de feature_names.
    """
    grid = build_comb_grid(window_samples, sample_rate_hz, baseline_cfg["comb"])
    rows = [window_features(np.asarray(w), grid, baseline_cfg) for w in waveforms]
    if not rows:
        return np.empty((0, 2 + 2 * grid.bin_index.shape[0]))
    return np.vstack(rows)


def manifest_features(
    manifest: pd.DataFrame,
    store: NpyWindowStore,
    sample_rate_hz: float,
    baseline_cfg: Mapping[str, Any],
    log_every: int = 2000,
) -> NDArray[np.float64]:
    """Calcule les caractéristiques de toutes les fenêtres d'un manifeste, dans son ordre.

    Paramètres
    ----------
    manifest : lignes avec au moins `audio_path` et `audio_index`.
    store : lecteur des tableaux `.npy` (même lecteur que le CNN : mêmes fenêtres).
    sample_rate_hz : fréquence d'échantillonnage (Hz).
    baseline_cfg : section `baseline`.
    log_every : fréquence des messages de progression (fenêtres) ; affichage seulement.

    Retour
    ------
    Matrice `(len(manifest), 2 + 2 × n_harmonics)`.
    """
    grid = build_comb_grid(store.window_samples, sample_rate_hz, baseline_cfg["comb"])
    rows: list[NDArray[np.float64]] = []
    for i, (_, row) in enumerate(manifest.iterrows(), start=1):
        rows.append(window_features(store.read_manifest_row(row), grid, baseline_cfg))
        if i % log_every == 0:
            log.info("Baseline : %d / %d fenêtres traitées", i, len(manifest))
    if not rows:
        return np.empty((0, 2 + 2 * grid.bin_index.shape[0]))
    return np.vstack(rows)


def aggregate(
    features: NDArray[np.float64], tau_db: float, baseline_cfg: Mapping[str, Any]
) -> tuple[NDArray[np.float64], pd.DataFrame]:
    """Agrégation : transforme les caractéristiques brutes en un score ∈ [0, 1].

    Pour chaque fenêtre, on ne garde que les dents qui dépassent le plancher d'au moins τ,
    puis on calcule 4 indicateurs, chacun ramené entre 0 et 1 :
    - nombre de dents au-dessus de τ (le bruit en donne parfois 2-3, rarement 6) ;
    - émergence moyenne de ces dents (netteté) ;
    - alignement : 1 − décalage moyen / tolérance (un vrai peigne est bien aligné) ;
    - contraste du pic de S(f0) (un peigne donne un pic net, le bruit une courbe plate).

    Pourquoi une somme pondérée : la décision reste lisible (« le nombre de dents compte pour
    40 % ») et se décompose en contributions.

    Paramètres
    ----------
    features : matrice `(n_fenetres, 2 + 2 × n_harmonics)` de compute_features.
    tau_db : seuil d'une dent (dB au-dessus du plancher).
    baseline_cfg : section `baseline`.

    Retour
    ------
    Couple (scores `(n_fenetres,)`, table des 4 indicateurs non normalisés + f0).
    """
    features = np.atleast_2d(features)
    agg = baseline_cfg["aggregation"]
    weights = agg["weights"]
    n_harmonics = int(baseline_cfg["comb"]["n_harmonics"])
    tolerance_hz = float(baseline_cfg["comb"]["tolerance_hz"])
    contrast = features[:, 1]
    emergence_k = features[:, 2 : 2 + n_harmonics]
    offset_k = features[:, 2 + n_harmonics : 2 + 2 * n_harmonics]
    present = emergence_k > tau_db
    n_present = present.sum(axis=1)
    safe_n = np.maximum(n_present, 1)
    mean_emergence = np.where(n_present > 0, (emergence_k * present).sum(axis=1) / safe_n, 0.0)
    mean_offset = np.where(n_present > 0, (offset_k * present).sum(axis=1) / safe_n, tolerance_hz)
    alignment = 1.0 - mean_offset / max(tolerance_hz, _EPS)
    score = (
        float(weights["n_harmonics"]) * np.clip(n_present / float(agg["n_harmonics_full"]), 0, 1)
        + float(weights["emergence"])
        * np.clip(mean_emergence / float(agg["emergence_full_db"]), 0, 1)
        + float(weights["alignment"]) * np.clip(alignment, 0, 1)
        + float(weights["contrast"])
        * np.clip((contrast - 1.0) / (float(agg["contrast_full"]) - 1.0), 0, 1)
    )
    indicators = pd.DataFrame(
        {
            "f0_hz": features[:, 0],
            "n_harmonics": n_present,
            "emergence_db": mean_emergence,
            "alignment": alignment,
            "contrast": contrast,
        }
    )
    return score, indicators


def best_f1_threshold(
    labels: NDArray[np.integer], scores: NDArray[np.floating]
) -> tuple[float, float]:
    """Seuil sur le score qui maximise la F1 (même règle que le CNN).

    Paramètres
    ----------
    labels : 0/1, forme `(n_fenetres,)`.
    scores : scores de la baseline, forme `(n_fenetres,)`.

    Retour
    ------
    Couple (seuil, F1). Décision : drone si score ≥ seuil.
    """
    if labels.size == 0 or np.unique(labels).size < 2:
        raise ValueError("La validation doit contenir les deux classes.")
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], _EPS)
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def tune_on_validation(
    features: NDArray[np.float64], labels: NDArray[np.integer], baseline_cfg: Mapping[str, Any]
) -> TuningResult:
    """Règle τ et le seuil de décision sur la validation (jamais sur le test).

    Pour chaque τ de `baseline.tuning.tau_grid_db`, on calcule les scores puis le seuil qui
    maximise la F1 ; on garde le couple (τ, seuil) à la meilleure F1.

    Paramètres
    ----------
    features : caractéristiques brutes des fenêtres de VALIDATION.
    labels : leurs étiquettes 0/1.
    baseline_cfg : section `baseline`.

    Retour
    ------
    TuningResult.
    """
    rows = []
    for tau_db in baseline_cfg["tuning"]["tau_grid_db"]:
        scores, _ = aggregate(features, float(tau_db), baseline_cfg)
        threshold, f1 = best_f1_threshold(np.asarray(labels), scores)
        rows.append({"tau_db": float(tau_db), "threshold": threshold, "f1": f1})
    grid = pd.DataFrame(rows)
    best = grid.loc[grid["f1"].idxmax()]
    log.info("Réglage baseline : τ = %.1f dB, seuil = %.3f, F1 = %.3f", *best)
    return TuningResult(float(best["tau_db"]), float(best["threshold"]), float(best["f1"]), grid)


def score_table(
    manifest: pd.DataFrame,
    scores: NDArray[np.floating],
    indicators: pd.DataFrame,
    default_source: str,
) -> pd.DataFrame:
    """Met les scores au format commun de l'évaluation, plus les indicateurs d'explication.

    Paramètres
    ----------
    manifest : lignes dans le même ordre que `scores`.
    scores : scores ∈ [0, 1], forme `(n_fenetres,)`.
    indicators : table renvoyée par aggregate (f0, dents, émergence...).
    default_source : source utilisée si le manifeste n'a pas de colonne `source`.

    Retour
    ------
    Colonnes `id, score, label, distance, source`, puis les indicateurs (colonnes en plus,
    ignorées par l'évaluation, utiles pour expliquer chaque décision).
    """
    if len(manifest) != len(scores):
        raise ValueError("Le nombre de scores doit correspondre au nombre de lignes du manifeste.")
    table = pd.DataFrame(
        {
            "id": manifest["window_id"].astype(str).to_numpy(),
            "score": np.asarray(scores, dtype=float),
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
        columns=list(SCORE_COLUMNS),
    )
    return pd.concat([table, indicators.reset_index(drop=True)], axis=1)


def explanation_data(
    waveform: NDArray[np.floating], sample_rate_hz: float, baseline_cfg: Mapping[str, Any]
) -> dict[str, Any]:
    """Prépare ce qu'il faut pour dessiner l'explication d'une décision.

    Paramètres
    ----------
    waveform : une fenêtre mono `(n_samples,)`.
    sample_rate_hz : fréquence d'échantillonnage (Hz).
    baseline_cfg : section `baseline`.

    Retour
    ------
    Dictionnaire : `freq_hz`, `power_db`, `floor_db` (tableaux `(n_bins,)`), `f0_hz`,
    `emergence_k` (dB de chaque dent, `(n_harmonics,)`).
    """
    grid = build_comb_grid(waveform.size, sample_rate_hz, baseline_cfg["comb"])
    power_db = power_spectrum_db(waveform, baseline_cfg["spectrum"])
    floor_db = noise_floor_db(power_db, grid.resolution_hz, baseline_cfg["noise_floor"])
    features = window_features(waveform, grid, baseline_cfg)
    n_harmonics = grid.bin_index.shape[0]
    return {
        "freq_hz": frequency_axis(waveform.size, sample_rate_hz),
        "power_db": power_db,
        "floor_db": floor_db,
        "f0_hz": float(features[0]),
        "emergence_k": features[2 : 2 + n_harmonics],
    }


def plot_explanation(
    ax: Axes, data: Mapping[str, Any], tau_db: float, title: str, fmax_hz: float = 3000.0
) -> None:
    """Dessine le spectre, le plancher, le seuil τ et les dents du peigne retenu.

    Dents en orange : au-dessus de τ (vues) ; en gris : noyées dans le bruit.

    Paramètres
    ----------
    ax : axe matplotlib.
    data : dictionnaire renvoyé par explanation_data.
    tau_db : seuil d'une dent (dB), celui retenu sur la validation.
    title : titre de la figure.
    fmax_hz : fréquence maximale affichée (Hz) ; affichage seulement.
    """
    freq = data["freq_hz"]
    shown = freq <= fmax_hz
    ax.plot(freq[shown], data["power_db"][shown], lw=0.6, color="grey", label="spectre")
    ax.plot(freq[shown], data["floor_db"][shown], "--", color="tab:green", label="plancher")
    ax.plot(
        freq[shown],
        data["floor_db"][shown] + tau_db,
        ":",
        color="tab:red",
        label=f"seuil τ = +{tau_db:g} dB",
    )
    for k, emergence in enumerate(data["emergence_k"], start=1):
        colour = "tab:orange" if emergence > tau_db else "lightgrey"
        ax.axvline(k * data["f0_hz"], color=colour, lw=1.4, alpha=0.9)
    ax.set_xlabel("fréquence (Hz)")
    ax.set_ylabel("dB")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
