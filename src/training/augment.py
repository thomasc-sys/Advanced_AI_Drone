"""Augmentations audio et SpecAugment utilisées pendant l'entraînement."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor


def _uniform(
    low: float,
    high: float,
    reference: Tensor,
    generator: torch.Generator | None,
) -> float:
    """Tire un nombre dans un intervalle uniforme pour les augmentations.

    Paramètres
    ----------
    low, high : bornes inclusives de l'intervalle numérique (par exemple dB).
    reference : tenseur qui indique le périphérique du tirage.
    generator : générateur PyTorch optionnel, placé sur le même périphérique.

    Retour
    ------
    Valeur Python comprise entre `low` et `high`.
    """
    draw = torch.rand((), device=reference.device, generator=generator)
    return low + float(draw) * (high - low)


def augment_waveforms(
    waveforms: Tensor,
    labels: Tensor,
    noise_waveforms: Tensor | None,
    config: Mapping[str, object],
    sample_rate_hz: int,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Applique mélange à SNR variable, gain et décalage temporel.

    Paramètres
    ----------
    waveforms : lot float32 de forme `(lot, échantillons)`, amplitude [-1, 1].
    labels : labels binaires de forme `(lot,)` ; seuls les positifs sont mixés.
    noise_waveforms : lot de bruits négatifs de même longueur, ou None.
    config : section `augment` de la configuration du projet.
    sample_rate_hz : fréquence audio, en Hz, pour convertir les secondes en samples.
    generator : générateur optionnel pour rendre les tirages reproductibles.

    Retour
    ------
    Lot augmenté de même forme que `waveforms`. Les labels restent inchangés.
    """
    if waveforms.ndim != 2 or labels.shape != (waveforms.shape[0],):
        raise ValueError("Formes attendues : waveforms=(lot, échantillons), labels=(lot,).")
    if noise_waveforms is not None and (
        noise_waveforms.ndim != 2 or noise_waveforms.shape[1] != waveforms.shape[1]
    ):
        raise ValueError("Les bruits doivent avoir la même longueur que les ondes.")
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz doit être strictement positif.")

    result = waveforms.to(torch.float32).clone()
    noise_bank = (
        noise_waveforms.to(device=result.device, dtype=result.dtype)
        if noise_waveforms is not None
        else None
    )
    snr_range = config["snr_db_range"]
    gain_range = config["gain_db_range"]
    max_shift = round(float(config["time_shift_max_s"]) * sample_rate_hz)
    mix_probability = float(config["mix_probability"])

    if noise_bank is not None and noise_bank.shape[0] > 0:
        for index in range(result.shape[0]):
            if int(labels[index]) != 1 or _uniform(0.0, 1.0, result, generator) >= mix_probability:
                continue
            noise_index = int(
                torch.randint(
                    noise_bank.shape[0],
                    (),
                    device=result.device,
                    generator=generator,
                )
            )
            noise = noise_bank[noise_index]
            snr_db = _uniform(float(snr_range[0]), float(snr_range[1]), result, generator)
            signal_rms = result[index].square().mean().sqrt()
            noise_rms = noise.square().mean().sqrt().clamp_min(torch.finfo(result.dtype).eps)
            noise_scale = signal_rms / noise_rms / (10.0 ** (snr_db / 20.0))
            result[index] = result[index] + noise * noise_scale

    for index in range(result.shape[0]):
        gain_db = _uniform(float(gain_range[0]), float(gain_range[1]), result, generator)
        result[index] *= 10.0 ** (gain_db / 20.0)
        if max_shift == 0:
            continue
        shift = int(
            torch.randint(
                -max_shift,
                max_shift + 1,
                (),
                device=result.device,
                generator=generator,
            )
        )
        if shift > 0:
            result[index, shift:] = result[index, :-shift].clone()
            result[index, :shift] = 0.0
        elif shift < 0:
            result[index, :shift] = result[index, -shift:].clone()
            result[index, shift:] = 0.0
    peak = result.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
    return result.div_(peak)


def spec_augment(
    features: Tensor,
    config: Mapping[str, object],
    generator: torch.Generator | None = None,
) -> Tensor:
    """Masque aléatoirement des bandes de fréquences et des trames temporelles.

    Paramètres
    ----------
    features : log-mel normalisés, forme `(lot, bandes, trames)`.
    config : section `augment.specaugment` de la configuration.
    generator : générateur optionnel, placé sur le même périphérique que `features`.

    Retour
    ------
    Copie masquée de même forme ; zéro correspond à la moyenne après normalisation.
    """
    if features.ndim != 3:
        raise ValueError("SpecAugment attend un tenseur (lot, bandes, trames).")
    result = features.clone()
    batch_size, n_mels, n_frames = result.shape
    n_freq_masks = int(config["n_freq_masks"])
    max_freq_width = min(int(config["freq_mask_max_bins"]), n_mels)
    n_time_masks = int(config["n_time_masks"])
    max_time_width = min(int(config["time_mask_max_frames"]), n_frames)

    for batch_index in range(batch_size):
        for _ in range(n_freq_masks):
            width = int(
                torch.randint(
                    max_freq_width + 1,
                    (),
                    device=result.device,
                    generator=generator,
                )
            )
            if width:
                start = int(
                    torch.randint(
                        n_mels - width + 1,
                        (),
                        device=result.device,
                        generator=generator,
                    )
                )
                result[batch_index, start : start + width, :] = 0.0
        for _ in range(n_time_masks):
            width = int(
                torch.randint(
                    max_time_width + 1,
                    (),
                    device=result.device,
                    generator=generator,
                )
            )
            if width:
                start = int(
                    torch.randint(
                        n_frames - width + 1,
                        (),
                        device=result.device,
                        generator=generator,
                    )
                )
                result[batch_index, :, start : start + width] = 0.0
    return result
