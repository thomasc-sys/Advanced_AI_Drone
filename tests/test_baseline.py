"""Tests de la baseline harmonique sur signaux synthétiques (sinusoïdes harmoniques + bruit)."""

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.window_store import NpyWindowStore
from src.features.stft import frequency_axis, power_spectrum_db
from src.models.baseline import (
    SCORE_COLUMNS,
    aggregate,
    build_comb_grid,
    compute_features,
    feature_names,
    manifest_features,
    score_table,
    tune_on_validation,
)

CONFIG = load_config()
CFG = CONFIG["baseline"]
FS = float(CONFIG["audio"]["sample_rate_hz"])
N = int(CONFIG["audio"]["window_s"] * FS)
TAU = 8.0


def comb(f0=190.0, n_harm=8, amp=0.05, noise=0.01, seed=0):
    """Peigne harmonique artificiel (avec un léger vibrato) + bruit blanc."""
    rng = np.random.default_rng(seed)
    t = np.arange(N) / FS
    x = sum(
        np.sin(2 * np.pi * k * f0 * (1 + 0.001 * np.sin(2 * np.pi * 3 * t)) * t) / k**0.8
        for k in range(1, n_harm + 1)
    )
    return (amp * x + noise * rng.standard_normal(N)).astype(np.float32)


def white(noise=0.01, seed=1):
    return (noise * np.random.default_rng(seed).standard_normal(N)).astype(np.float32)


def score_of(x):
    s, ind = aggregate(compute_features([x], FS, N, CFG), TAU, CFG)
    return float(s[0]), ind.iloc[0]


def test_spectrum_shape_and_resolution():
    p = power_spectrum_db(white(), CFG["spectrum"])
    f = frequency_axis(N, FS)
    assert p.shape == f.shape == (N // 2 + 1,)
    assert f[1] == pytest.approx(FS / N)  # 2 Hz


def test_detects_harmonic_comb_and_finds_f0():
    s, ind = score_of(comb(f0=190.0))
    assert ind["f0_hz"] == pytest.approx(190.0, abs=2.0)
    assert ind["n_harmonics"] >= 6
    assert s > 0.8


def test_ignores_white_noise():
    s, ind = score_of(white())
    assert ind["n_harmonics"] <= 2
    assert s < 0.5


def test_score_does_not_depend_on_volume():
    """L'émergence est relative au plancher : multiplier le son par 100 ne change rien."""
    x = comb()
    assert score_of(x)[0] == pytest.approx(score_of(100 * x)[0], abs=1e-6)


def test_far_drone_scores_lower_than_close_drone():
    """Même bruit, peigne 30 dB plus faible : le score doit baisser."""
    close, _ = score_of(comb(amp=0.05))
    far, _ = score_of(comb(amp=0.05 * 10 ** (-30 / 20)))
    assert far < close


def test_feature_vector_layout():
    feats = compute_features([comb(), white()], FS, N, CFG)
    assert feats.shape == (2, len(feature_names(int(CFG["comb"]["n_harmonics"]))))


def test_comb_grid_rejects_harmonics_above_nyquist():
    bad = dict(CFG["comb"], f0_max_hz=4000.0)
    with pytest.raises(ValueError):
        build_comb_grid(N, FS, bad)


def test_tuning_separates_classes():
    xs = [comb(f0=f, seed=i) for i, f in enumerate(np.linspace(120, 300, 20))]
    xs += [white(seed=100 + i) for i in range(20)]
    labels = np.array([1] * 20 + [0] * 20)
    result = tune_on_validation(compute_features(xs, FS, N, CFG), labels, CFG)
    assert result.f1 == pytest.approx(1.0)
    assert float(result.tau_db) in [float(t) for t in CFG["tuning"]["tau_grid_db"]]


def test_manifest_scoring_and_output_format(tmp_path):
    """Lecture par le même lecteur que le CNN, puis format commun des scores."""
    windows = np.stack([comb(), white()])
    np.save(tmp_path / "val.npy", (windows * 32767).astype(np.int16))
    manifest = pd.DataFrame(
        {
            "window_id": ["w_drone", "w_bruit"],
            "audio_path": ["val.npy", "val.npy"],
            "audio_index": [0, 1],
            "label": [1, 0],
            "split": ["val", "val"],
            "source": ["DADS", "DADS"],
            "distance": [np.nan, np.nan],
        }
    )
    feats = manifest_features(manifest, NpyWindowStore(tmp_path, N), FS, CFG)
    scores, ind = aggregate(feats, TAU, CFG)
    table = score_table(manifest, scores, ind, default_source="DADS")
    assert list(table.columns[: len(SCORE_COLUMNS)]) == list(SCORE_COLUMNS)
    assert table.loc[0, "score"] > table.loc[1, "score"]
