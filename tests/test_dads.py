"""Tests locaux de la préparation DADS sur des exemples synthétiques."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.config import ProjectPaths
from src.data.dads import (
    DADS_MANIFEST_COLUMNS,
    build_dads_manifest,
    decode_audio,
    make_dads_windows,
)
from src.training.train_cnn import MANIFEST_COLUMNS


def _config() -> dict[str, object]:
    """Construit une configuration courte pour les tests audio synthétiques."""
    return {
        "seed": 17,
        "audio": {
            "sample_rate_hz": 16000,
            "window_s": 0.5,
            "hop_s": 0.5,
            "min_clip_s": 0.25,
            "pad_noise_dbfs": -70.0,
        },
        "splits": {"val_fraction": 0.2},
        "datasets": {"dads": {"hf_repo": "unused-in-test"}},
    }


def _decoder(waveform: np.ndarray, sample_rate_hz: int = 16000) -> object:
    """Imite la structure des échantillons renvoyés par AudioDecoder."""
    return SimpleNamespace(
        get_all_samples=lambda: SimpleNamespace(data=waveform, sample_rate=sample_rate_hz)
    )


def test_decode_audio_downmixes_decoder_channels() -> None:
    """Vérifie le format channels-first de AudioDecoder et le downmix mono."""
    stereo = np.array([[0.2, 0.4, 0.6], [0.4, 0.6, 0.8]], dtype=np.float32)
    waveform, sample_rate_hz = decode_audio(_decoder(stereo))
    assert waveform.shape == (3,)
    assert np.allclose(waveform, [0.3, 0.5, 0.7])
    assert sample_rate_hz == 16000


def test_windowing_drops_short_clips_and_pads_eligible_clips() -> None:
    """Vérifie l'écartement sous 0,25 s et le complément reproductible à 0,5 s."""
    config = _config()
    rng = np.random.default_rng(17)
    too_short = np.zeros(3999, dtype=np.float32)
    assert make_dads_windows(too_short, 16000, config, rng).shape == (0, 8000)

    eligible = np.zeros(4000, dtype=np.float32)
    first = make_dads_windows(eligible, 16000, config, np.random.default_rng(17))
    second = make_dads_windows(eligible, 16000, config, np.random.default_rng(17))
    assert first.shape == (1, 8000)
    assert first.dtype == np.int16
    assert np.array_equal(first, second)
    assert np.any(first[0, 4000:] != 0)


def test_windowing_resamples_before_cutting() -> None:
    """Vérifie qu'une onde à 8 kHz devient une fenêtre complète à 16 kHz."""
    waveform = np.zeros(4000, dtype=np.float32)
    windows = make_dads_windows(waveform, 8000, _config(), np.random.default_rng(17))
    assert windows.shape == (1, 8000)
    assert windows.dtype == np.int16


def test_manifest_builder_writes_pcm_and_splits_by_recording_hash(
    tmp_path: Path,
) -> None:
    """Vérifie le contrat NPY/CSV, les indices et l'absence de fuite par hash."""
    sample_rate_hz = 16000
    t = np.arange(8000, dtype=np.float32) / sample_rate_hz
    clips = [
        (0.1 * np.sin(2.0 * np.pi * (180 + index) * t)).astype(np.float32) for index in range(10)
    ]
    examples = [{"audio": _decoder(clip), "label": index % 2} for index, clip in enumerate(clips)]
    examples.append({"audio": _decoder(clips[0]), "label": 0})
    paths = ProjectPaths(
        raw=tmp_path / "raw",
        drive=tmp_path / "drive",
        prepared=tmp_path / "drive" / "prepared",
        manifests=tmp_path / "drive" / "manifests",
        models=tmp_path / "drive" / "models",
        results=tmp_path / "drive" / "results",
    )

    manifest = build_dads_manifest(_config(), paths, dataset={"train": examples})
    array_path = paths.prepared / "dads" / "dads.npy"
    windows = np.load(array_path, mmap_mode="r", allow_pickle=False)

    assert manifest.columns.tolist() == list(DADS_MANIFEST_COLUMNS)
    assert DADS_MANIFEST_COLUMNS == MANIFEST_COLUMNS
    assert manifest["audio_index"].tolist() == list(range(len(manifest)))
    assert manifest["audio_path"].eq("dads/dads.npy").all()
    assert manifest.groupby("split")["hash_audio"].nunique().to_dict() == {
        "train": 8,
        "val": 2,
    }
    assert manifest.groupby("hash_audio")["split"].nunique().max() == 1
    assert windows.shape == (11, 8000)
    assert windows.dtype == np.int16
    assert pd.read_csv(paths.manifests / "dads_windows.csv").equals(manifest)

    cached = build_dads_manifest(_config(), paths)
    assert cached.equals(manifest)
