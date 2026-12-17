"""Spectre de puissance d'une fenêtre, utilisé par la baseline harmonique.

Pourquoi une seule FFT par fenêtre (et pas une STFT à plusieurs trames) : la baseline juge
chaque fenêtre de 0,5 s isolément. Une FFT sur les 8 000 échantillons donne la meilleure
résolution possible dans cette durée (2 Hz à 16 kHz), ce qui sépare nettement des harmoniques
espacées de 80 Hz et plus. Voir docs/02_baseline.md.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.signal import get_window

# Plancher numérique ajouté avant le logarithme, pour ne jamais calculer log10(0).
# Ce n'est pas un réglage : -120 dB est très en dessous de tout son réel en int16 (~ -96 dBFS).
_POWER_EPS: float = 1e-12


def frequency_axis(n_samples: int, sample_rate_hz: float) -> NDArray[np.float64]:
    """Renvoie la fréquence (Hz) de chaque case du spectre d'une fenêtre.

    Paramètres
    ----------
    n_samples : nombre d'échantillons de la fenêtre (8 000 pour 0,5 s à 16 kHz).
    sample_rate_hz : fréquence d'échantillonnage (Hz).

    Retour
    ------
    Tableau `(n_samples // 2 + 1,)` de 0 Hz à la fréquence de Nyquist.
    """
    return np.fft.rfftfreq(n_samples, d=1.0 / sample_rate_hz)


def power_spectrum_db(
    waveform: NDArray[np.floating], spectrum_cfg: Mapping[str, Any]
) -> NDArray[np.float64]:
    """Calcule le spectre de puissance d'une fenêtre, en décibels.

    Ce que fait la fonction : applique une fenêtre de pondération (Hann) puis une FFT sur
    toute la fenêtre audio, et passe la puissance en dB.

    Pourquoi :
    - la fenêtre de Hann adoucit les bords coupés du morceau ; sans elle, la coupure brutale
      crée de fausses raies qui « bavent » autour des vraies ;
    - les dB (échelle logarithmique) rendent comparables des sons très forts et très faibles,
      et transforment un rapport de puissances en simple différence (utile pour l'émergence).

    Paramètres
    ----------
    waveform : onde mono de forme `(n_samples,)`, amplitude dans [-1, 1].
    spectrum_cfg : section `baseline.spectrum` de la configuration (clé `window`).

    Retour
    ------
    Spectre de puissance en dB, forme `(n_samples // 2 + 1,)`. Seules les différences de dB
    ont un sens ici (pas de calibration absolue).
    """
    if waveform.ndim != 1:
        raise ValueError(f"Une seule fenêtre mono est attendue, forme obtenue : {waveform.shape}.")
    window = get_window(str(spectrum_cfg["window"]), waveform.size)
    spectrum = np.fft.rfft(waveform.astype(np.float64) * window)
    return 10.0 * np.log10(np.abs(spectrum) ** 2 + _POWER_EPS)
