"""Tests locaux du pipeline CNN sur des signaux et fenêtres synthétiques."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.window_store import NpyWindowStore
from src.features.logmel import (
    LogMelExtractor,
    compute_feature_normalization,
    normalize_log_mel,
)
from src.models.cnn import DroneCNN
from src.training.augment import augment_waveforms, spec_augment
from src.training.train_cnn import _make_score_table, validate_cnn_manifest


@pytest.fixture
def cnn_config() -> dict[str, object]:
    """Fournit les réglages partagés du dépôt pour les tests."""
    import yaml

    with open("configs/default.yaml", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _harmonic_batch() -> torch.Tensor:
    """Construit deux fenêtres 16 kHz avec un peigne harmonique et du bruit."""
    sample_rate_hz = 16000
    time_axis = torch.arange(8000, dtype=torch.float32) / sample_rate_hz
    harmonics = sum(
        torch.sin(2.0 * torch.pi * harmonic * 160.0 * time_axis) / harmonic
        for harmonic in range(1, 7)
    )
    noise = torch.randn(8000, generator=torch.Generator().manual_seed(7)) * 0.01
    return torch.stack((harmonics * 0.15 + noise, noise))


def test_logmel_normalization_and_cnn_forward_backward(
    cnn_config: dict[str, object],
) -> None:
    """Vérifie les formes attendues et une mise à jour complète des poids."""
    audio_config = cnn_config["audio"]
    feature_config = cnn_config["logmel"]
    model_config = cnn_config["cnn"]
    waveforms = _harmonic_batch()
    extractor = LogMelExtractor(
        int(audio_config["sample_rate_hz"]), feature_config
    )
    log_mel = extractor(waveforms)
    assert log_mel.shape == (2, 64, 47)
    stats = compute_feature_normalization((log_mel,), eps=1.0e-6)
    normalized = normalize_log_mel(log_mel, stats)
    assert torch.isfinite(normalized).all()

    model = DroneCNN(model_config)
    logits = model(normalized)
    assert logits.shape == (2, 2)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([1, 0]))
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_waveform_augmentation_and_specaugment_preserve_shapes() -> None:
    """Vérifie le mélange à 0 dB et les dimensions des augmentations."""
    generator = torch.Generator().manual_seed(5)
    signal = torch.full((1, 8000), 0.1)
    noise = torch.randn((1, 8000), generator=generator) * 0.02
    config: dict[str, object] = {
        "mix_probability": 1.0,
        "snr_db_range": [0.0, 0.0],
        "gain_db_range": [0.0, 0.0],
        "time_shift_max_s": 0.0,
        "specaugment": {
            "n_freq_masks": 2,
            "freq_mask_max_bins": 8,
            "n_time_masks": 2,
            "time_mask_max_frames": 10,
        },
    }
    augmented = augment_waveforms(
        signal, torch.tensor([1]), noise, config, 16000, generator
    )
    residual = augmented - signal
    assert augmented.shape == signal.shape
    assert torch.isclose(
        residual.square().mean().sqrt(),
        signal.square().mean().sqrt(),
        rtol=0.05,
    )
    features = torch.ones((2, 64, 47))
    masked = spec_augment(
        features, config["specaugment"], torch.Generator().manual_seed(9)
    )
    assert masked.shape == features.shape
    assert torch.all((masked == 0.0) | (masked == 1.0))


def test_window_store_reads_a_manifest_window(tmp_path) -> None:
    """Vérifie le mapping manifeste -> ligne NPY et l'échelle PCM."""
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    source = np.zeros((2, 8000), dtype=np.int16)
    source[1, 0] = 16384
    np.save(prepared / "train.npy", source)
    store = NpyWindowStore(prepared, window_samples=8000)
    window = store.read_manifest_row({"audio_path": "train.npy", "audio_index": 1})
    assert window.shape == (8000,)
    assert window.dtype == np.float32
    assert window[0] == 0.5


def test_manifest_validation_rejects_hash_leakage() -> None:
    """Vérifie qu'un même enregistrement ne peut pas traverser train et validation."""
    manifest = pd.DataFrame(
        [
            ("w1", "train.npy", 0, 0, "train", "same-audio"),
            ("w2", "val.npy", 0, 1, "val", "same-audio"),
        ],
        columns=("window_id", "audio_path", "audio_index", "label", "split", "hash_audio"),
    )
    with pytest.raises(ValueError, match="Fuite de données"):
        validate_cnn_manifest(manifest)


def test_manifest_validation_accepts_disjoint_hashes() -> None:
    """Vérifie qu'un manifeste équilibré par split sans hash partagé est accepté."""
    manifest = pd.DataFrame(
        [
            ("w1", "train.npy", 0, 0, "train", "train-negative"),
            ("w2", "train.npy", 1, 1, "train", "train-positive"),
            ("w3", "val.npy", 0, 0, "val", "val-negative"),
            ("w4", "val.npy", 1, 1, "val", "val-positive"),
        ],
        columns=("window_id", "audio_path", "audio_index", "label", "split", "hash_audio"),
    )
    checked = validate_cnn_manifest(manifest)
    assert checked["label"].tolist() == [0, 1, 0, 1]


def test_score_table_matches_shared_evaluation_schema() -> None:
    """Vérifie le schéma commun exact du CSV de scores."""
    manifest = pd.DataFrame(
        [
            ("w1", 0, np.nan, "DADS"),
            ("w2", 1, np.nan, "DADS"),
        ],
        columns=("window_id", "label", "distance", "source"),
    )
    scores = _make_score_table(manifest, np.array([0.2, 0.8]), default_source="DADS")
    assert scores.columns.tolist() == ["id", "score", "label", "distance", "source"]
    assert scores["score"].tolist() == [0.2, 0.8]
