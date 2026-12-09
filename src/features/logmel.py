"""Extraction de spectrogrammes log-mel et normalisation apprise sur le train."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class FeatureNormalization:
    """Statistiques scalaires calculées sur les log-mel du train."""

    mean: float
    std: float


class LogMelExtractor(nn.Module):
    """Convertit des ondes audio en spectrogrammes log-mel."""

    def __init__(
        self,
        sample_rate_hz: int,
        config: Mapping[str, int | float],
    ) -> None:
        """Configure la transformée selon `configs/default.yaml`.

        Paramètres
        ----------
        sample_rate_hz : fréquence d'échantillonnage audio, en Hz.
        config : section `logmel`, avec les tailles en secondes, Hz et bandes.
        """
        super().__init__()
        if sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz doit être strictement positif.")
        self.n_fft = int(config["n_fft"])
        self.win_length = round(float(config["win_length_s"]) * sample_rate_hz)
        self.hop_length = round(float(config["hop_length_s"]) * sample_rate_hz)
        self.n_mels = int(config["n_mels"])
        self.log_eps = float(config["log_eps"])
        if (
            self.n_fft <= 0
            or self.win_length <= 0
            or self.hop_length <= 0
            or self.n_mels <= 0
            or self.win_length > self.n_fft
            or self.log_eps <= 0
        ):
            raise ValueError(
                "Les paramètres log-mel doivent être strictement positifs et cohérents."
            )
        if not (0 <= float(config["fmin_hz"]) < float(config["fmax_hz"]) <= sample_rate_hz / 2):
            raise ValueError("Les fréquences Mel doivent rester entre 0 et Nyquist.")
        self.register_buffer("window", torch.hann_window(self.win_length))
        self.register_buffer(
            "mel_filterbank",
            self._create_mel_filterbank(
                sample_rate_hz=sample_rate_hz,
                n_fft=self.n_fft,
                n_mels=self.n_mels,
                fmin_hz=float(config["fmin_hz"]),
                fmax_hz=float(config["fmax_hz"]),
            ),
        )

    @staticmethod
    def _create_mel_filterbank(
        sample_rate_hz: int,
        n_fft: int,
        n_mels: int,
        fmin_hz: float,
        fmax_hz: float,
    ) -> Tensor:
        """Construit une banque de filtres triangulaires sur la grille de la STFT.

        Paramètres
        ----------
        sample_rate_hz : fréquence d'échantillonnage, en Hz.
        n_fft : taille de la FFT ; détermine les `n_fft // 2 + 1` fréquences.
        n_mels : nombre de filtres Mel à construire.
        fmin_hz, fmax_hz : limites de fréquences, en Hz.

        Retour
        ------
        Matrice float32 de forme `(n_mels, n_fft // 2 + 1)`, avec l'échelle HTK.
        """
        mel_min = 2595.0 * torch.log10(torch.tensor(1.0 + fmin_hz / 700.0))
        mel_max = 2595.0 * torch.log10(torch.tensor(1.0 + fmax_hz / 700.0))
        mel_edges = torch.linspace(float(mel_min), float(mel_max), n_mels + 2)
        hz_edges = 700.0 * (torch.pow(10.0, mel_edges / 2595.0) - 1.0)
        frequencies = torch.linspace(0.0, sample_rate_hz / 2.0, n_fft // 2 + 1)
        rising = (frequencies[None, :] - hz_edges[:-2, None]) / (
            hz_edges[1:-1, None] - hz_edges[:-2, None]
        )
        falling = (hz_edges[2:, None] - frequencies[None, :]) / (
            hz_edges[2:, None] - hz_edges[1:-1, None]
        )
        return torch.clamp(torch.minimum(rising, falling), min=0.0)

    def forward(self, waveforms: Tensor) -> Tensor:
        """Calcule les log-mel pour une ou plusieurs ondes.

        Paramètres
        ----------
        waveforms : signal(s) float32 normalisé(s) dans [-1, 1], de forme
            `(échantillons,)` ou `(lot, échantillons)`.

        Retour
        ------
        Tenseur de forme `(..., 64, trames)` contenant le logarithme de l'énergie
        Mel. Pour 0,5 s à 16 kHz, la configuration par défaut produit 47 trames.
        """
        if waveforms.ndim < 1:
            raise ValueError("Les ondes doivent contenir au moins une dimension.")
        if waveforms.shape[-1] < self.n_fft:
            raise ValueError(f"Une onde doit contenir au moins {self.n_fft} échantillons.")
        waveforms = waveforms.to(dtype=torch.float32)
        spectrum = (
            torch.stft(
                waveforms,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                center=False,
                return_complex=True,
            )
            .abs()
            .square()
        )
        mel_energy = torch.einsum("mf,...ft->...mt", self.mel_filterbank, spectrum)
        return torch.log(mel_energy.clamp_min(self.log_eps))


def compute_feature_normalization(
    feature_batches: Iterable[Tensor],
    eps: float,
) -> FeatureNormalization:
    """Calcule moyenne et écart-type globaux sur des log-mel du train uniquement.

    Paramètres
    ----------
    feature_batches : itérable de lots de forme `(lot, bandes, trames)`.
    eps : plancher positif qui empêche une division par zéro.

    Retour
    ------
    Deux statistiques scalaires utilisables sur le train, la validation et le test.
    """
    total = torch.zeros((), dtype=torch.float64)
    total_squared = torch.zeros((), dtype=torch.float64)
    count = 0
    for features in feature_batches:
        values = features.detach().to(device="cpu", dtype=torch.float64)
        if values.numel() == 0:
            continue
        if not torch.isfinite(values).all():
            raise ValueError("Les log-mel contiennent des valeurs non finies.")
        total += values.sum()
        total_squared += values.square().sum()
        count += values.numel()
    if count == 0:
        raise ValueError("Impossible de calculer la normalisation sur un train vide.")
    mean = total / count
    variance = torch.clamp(total_squared / count - mean.square(), min=0.0)
    std = torch.sqrt(variance).clamp_min(eps)
    return FeatureNormalization(mean=float(mean), std=float(std))


def normalize_log_mel(features: Tensor, stats: FeatureNormalization) -> Tensor:
    """Normalise des log-mel avec les statistiques du train.

    Paramètres
    ----------
    features : tenseur de forme `(lot, bandes, trames)` ou `(bandes, trames)`.
    stats : moyenne et écart-type calculés exclusivement sur le train.

    Retour
    ------
    Tenseur normalisé de même forme que `features`.
    """
    return (features - stats.mean) / stats.std
