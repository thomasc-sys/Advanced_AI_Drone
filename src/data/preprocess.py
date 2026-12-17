"""Préparation de l'audio : choix de la voie, rééchantillonnage à 16 kHz, conversion int16.

Ces fonctions sont communes à tous les jeux de données (DDL ici ; DADS et ESC-50 ensuite),
pour que les deux méthodes voient exactement le même type de fenêtre.
"""

from __future__ import annotations

from math import gcd

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly

# Pleine échelle d'un entier 16 bits signé : les amplitudes [-1, 1] deviennent [-32768, 32767].
INT16_FULL_SCALE: float = 32768.0


def select_channel(audio: NDArray[np.float32], channel: int | str) -> NDArray[np.float32]:
    """Réduit un enregistrement multivoie à une seule voie.

    Paramètres
    ----------
    audio : tableau float32 de forme `(n_echantillons, n_voies)`.
    channel : indice de la voie à garder (0..n_voies-1), ou "mean" pour la moyenne des voies.

    Retour
    ------
    Signal mono float32 de forme `(n_echantillons,)`.
    """
    if audio.ndim != 2:
        raise ValueError("L'audio doit être de forme (n_echantillons, n_voies).")
    if channel == "mean":
        return audio.mean(axis=1, dtype=np.float32)
    index = int(channel)
    if not 0 <= index < audio.shape[1]:
        raise ValueError(f"Voie {index} absente : l'audio n'a que {audio.shape[1]} voies.")
    return np.ascontiguousarray(audio[:, index], dtype=np.float32)


def resample(signal: NDArray[np.float32], rate_in_hz: int, rate_out_hz: int) -> NDArray[np.float32]:
    """Change la fréquence d'échantillonnage d'un signal mono.

    Pourquoi `resample_poly` : le rapport 96 kHz → 16 kHz est entier (6) ; le
    rééchantillonnage polyphase applique un filtre anti-repliement puis garde un
    échantillon sur six, sans les artefacts de bord d'une FFT sur tout le signal.

    Paramètres
    ----------
    signal : signal float32 de forme `(n,)`.
    rate_in_hz, rate_out_hz : fréquences d'entrée et de sortie, en Hz.

    Retour
    ------
    Signal float32 de forme `(n * rate_out_hz / rate_in_hz,)`.
    """
    if rate_in_hz == rate_out_hz:
        return signal.astype(np.float32, copy=False)
    divisor = gcd(rate_in_hz, rate_out_hz)
    out = resample_poly(signal, rate_out_hz // divisor, rate_in_hz // divisor)
    return out.astype(np.float32)


def to_int16(signal: NDArray[np.float32]) -> NDArray[np.int16]:
    """Convertit un signal dans [-1, 1] en PCM 16 bits (format de stockage du projet).

    Pourquoi int16 : deux fois moins de place que float32 sur le Drive partagé ; c'est
    aussi le format attendu par le lecteur du CNN (`NpyWindowStore`). Les valeurs hors
    [-1, 1] sont écrêtées.

    Paramètres
    ----------
    signal : signal float32, amplitude nominale dans [-1, 1].

    Retour
    ------
    Tableau int16 de même forme.
    """
    scaled = np.round(signal * INT16_FULL_SCALE)
    return np.clip(scaled, -INT16_FULL_SCALE, INT16_FULL_SCALE - 1).astype(np.int16)


def rms_dbfs(signal: NDArray[np.floating]) -> float:
    """Niveau efficace (RMS) d'un signal en dB pleine échelle (dBFS).

    Pourquoi : un drone lointain donne un signal très faible ; on vérifie qu'il reste
    nettement au-dessus du pas de quantification int16 (environ -96 dBFS).

    Paramètres
    ----------
    signal : signal dans [-1, 1].

    Retour
    ------
    Niveau en dBFS (0 dBFS = signal constant égal à 1) ; -inf pour un signal nul.
    """
    rms = float(np.sqrt(np.mean(np.square(signal, dtype=np.float64))))
    return 20.0 * float(np.log10(rms)) if rms > 0 else float("-inf")
