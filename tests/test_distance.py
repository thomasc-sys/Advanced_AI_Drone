"""Tests de l'estimation de distance sur un faux DDL (signaux synthétiques).

Faux vols : harmoniques d'hélice + bruit ; plus le drone est loin, plus les harmoniques
sont faibles par rapport au bruit, et le niveau global varie au hasard d'un vol à l'autre
(comme dans le vrai DDL). Le CNN doit donc apprendre le rapport harmoniques / bruit.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import load_config
from src.distance.evaluate import (
    compare_with_references,
    distance_metrics,
    metrics_by_bin,
    smooth_predictions,
    smoothing_curve,
)
from src.distance.split import apply_split, split_sessions
from src.distance.train import (
    build_distance_cnn,
    decode_target,
    encode_target,
    load_windows,
    normalize_level,
    predict_distance,
    train_distance_cnn,
)

RATE = 16000


def _window(distance: float, gain: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(8000) / RATE
    harmonics = sum(np.sin(2 * np.pi * 180 * k * t) for k in range(1, 6))
    signal = harmonics * 0.1 / (1 + distance / 30) + 0.02 * rng.normal(size=t.size)
    return np.clip(signal * gain, -1, 1)


@pytest.fixture()
def fake_ddl(tmp_path):
    """12 sessions de 20 fenêtres, distances de 10 à 200 m, un .npy par session."""
    rng = np.random.default_rng(0)
    prepared = tmp_path / "prepared"
    (prepared / "ddl").mkdir(parents=True)
    rows = []
    for s in range(12):
        session = f"310321-T{s:03d}"
        base = 10 + 17 * s
        distances = base + np.linspace(0, 10, 20)
        gain = rng.uniform(0.3, 3.0)
        audio = np.stack([_window(d, gain, rng) for d in distances])
        np.save(prepared / "ddl" / f"{session}.npy", np.round(audio * 32767).astype(np.int16))
        level = 20 * np.log10(np.sqrt(np.mean(audio**2, axis=1)))
        for i, d in enumerate(distances):
            rows.append(
                {
                    "window_id": f"ddl_{session}_{5 * i:06d}",
                    "seq_start": 5 * i,
                    "audio_path": f"ddl/{session}.npy",
                    "audio_index": i,
                    "label": 1,
                    "split": "test",
                    "hash_audio": f"ddl_{session}",
                    "distance": d,
                    "drone_model": "MINI" if s % 2 else "PRO4",
                    "session": session,
                    "rms_dbfs": level[i],
                }
            )
    return pd.DataFrame(rows), prepared


def _small_config():
    config = load_config()
    config["cnn"]["block_channels"] = [8, 16]
    config["distance"].update(max_epochs=3, batch_size=32, sessions_per_block=4)
    return config


def test_split_by_session_covers_all_distances(fake_ddl):
    manifest, _ = fake_ddl
    sessions = split_sessions(manifest, sessions_per_block=4, seed=42)
    assert sessions["split"].value_counts().to_dict() == {"train": 6, "val": 3, "test": 3}
    split = apply_split(manifest, sessions)
    assert split.groupby("session")["split"].nunique().max() == 1
    # Un paquet de 4 sessions voisines fournit 1 val et 1 test : val et test vont du
    # plus proche au plus lointain.
    for name in ("val", "test"):
        distances = split.loc[split["split"] == name, "distance"]
        assert distances.min() < 80 and distances.max() > 140
    # Même graine, même découpage.
    pd.testing.assert_frame_equal(sessions, split_sessions(manifest, 4, 42))


def test_keep_extremes_forces_nearest_and_farthest_in_train(fake_ddl):
    manifest, _ = fake_ddl
    sessions = split_sessions(manifest, 4, 42, keep_extremes=True)
    nearest = sessions.loc[sessions["distance_min_m"].idxmin()]
    farthest = sessions.loc[sessions["distance_max_m"].idxmax()]
    assert nearest["split"] == farthest["split"] == "train"
    # Les 10 autres sessions : 2 paquets complets de 4 + 1 de 2 (tout en train).
    assert sessions["split"].value_counts().to_dict() == {"train": 8, "val": 2, "test": 2}
    # Sans l'option, on retrouve exactement le découpage v1.
    v1 = split_sessions(manifest, 4, 42)
    pd.testing.assert_frame_equal(v1, split_sessions(manifest, 4, 42, keep_extremes=False))


def test_load_and_normalize_level(fake_ddl):
    manifest, prepared = fake_ddl
    rows = manifest.sample(15, random_state=0)
    waves = load_windows(rows, prepared)
    expected = np.load(prepared / rows.iloc[3]["audio_path"])[rows.iloc[3]["audio_index"]]
    np.testing.assert_allclose(waves[3], expected / 32768.0)
    levelled = normalize_level(waves, -30.0)
    rms_db = 20 * np.log10(np.sqrt(np.mean(levelled.astype(np.float64) ** 2, axis=1)))
    np.testing.assert_allclose(rms_db, -30.0, atol=1e-3)


def test_model_outputs_one_distance():
    model = build_distance_cnn(_small_config()["cnn"])
    assert model(torch.zeros(5, 64, 47)).shape == (5, 1)


def test_training_and_prediction_roundtrip(fake_ddl, tmp_path):
    manifest, prepared = fake_ddl
    config = _small_config()
    sessions = split_sessions(manifest, 4, int(config["seed"]))
    split = apply_split(manifest, sessions)
    result = train_distance_cnn(
        split, prepared, tmp_path / "m.pt", tmp_path / "val.csv", config, device="cpu"
    )
    assert 1 <= result.epochs_completed <= 3
    val = pd.read_csv(result.validation_predictions_path)
    assert len(val) == (split["split"] == "val").sum()
    assert np.isclose(np.mean(np.abs(val["error"])), result.best_validation_mae_m)
    # Le modèle rechargé donne les mêmes prédictions de validation.
    again = predict_distance(split[split["split"] == "val"], prepared, result.model_path, "cpu")
    np.testing.assert_allclose(again["predicted"], val["predicted"], rtol=1e-4, atol=1e-3)


def test_metrics_and_references():
    true = np.array([10.0, 50.0, 100.0, 200.0])
    metrics = distance_metrics(true + 10, true)
    assert metrics["mae_m"] == pytest.approx(10.0)
    assert metrics["bias_m"] == pytest.approx(10.0)
    predictions = pd.DataFrame(
        {"distance": true, "predicted": true + [5, -5, 20, 0], "drone_model": "MINI"}
    )
    by_bin = metrics_by_bin(predictions, 25)
    assert by_bin["distance_bin_m"].tolist() == [0, 50, 100, 200]
    train = pd.DataFrame({"distance": [10.0, 100.0], "rms_dbfs": [-20.0, -40.0]})
    rows = pd.DataFrame({"distance": [10.0, 100.0], "rms_dbfs": [-20.0, -40.0]})
    table = compare_with_references(train, rows, np.array([10.0, 100.0]))
    assert table.loc["CNN", "mae_m"] == 0
    assert table.loc["niveau_sonore", "mae_m"] == pytest.approx(0, abs=1e-6)
    assert table.loc["moyenne_train", "mae_m"] == pytest.approx(45)


def test_targets_roundtrip():
    distances = np.array([0.0, 1.0, 25.0, 248.0])
    for transform in ("linear", "log"):
        cfg = {"target_transform": transform, "target_scale_m": 100.0}
        np.testing.assert_allclose(decode_target(encode_target(distances, cfg), cfg), distances)
    # En log, le même écart relatif coûte pareil : 20 -> 40 m comme 100 -> 200 m (à 1 m près).
    log_cfg = {"target_transform": "log", "target_scale_m": 100.0}
    near = np.diff(encode_target(np.array([19.0, 39.0]), log_cfg))
    far = np.diff(encode_target(np.array([99.0, 199.0]), log_cfg))
    np.testing.assert_allclose(near, far, rtol=0.02)


def test_smoothing_uses_past_only_and_resets_at_gaps():
    predictions = pd.DataFrame(
        {
            "window_id": [f"ddl_A_{s:06d}" for s in (0, 5, 10, 15, 40)]
            + [f"ddl_B_{s:06d}" for s in (0, 5)],
            "session": ["A"] * 5 + ["B"] * 2,
            "distance": [50.0] * 7,
            "predicted": [10.0, 90.0, 50.0, 1000.0, 70.0, 30.0, 40.0],
        }
    )
    smoothed = smooth_predictions(predictions, 3, 5)
    # Fenêtre 3 de A : médiane de (90, 50, 1000) = 90 ; la valeur aberrante est ignorée.
    assert smoothed["predicted"].tolist() == [10.0, 50.0, 50.0, 90.0, 70.0, 30.0, 35.0]
    # Le trou (15 -> 40) remet le lissage à zéro ; le vol B ne mélange pas le vol A.
    np.testing.assert_allclose(
        smooth_predictions(predictions, 1, 5)["predicted"], predictions["predicted"]
    )
    curve = smoothing_curve(predictions, [1, 3], 5, 0.5)
    assert curve.loc[3, "retard_max_s"] == 1.5
    assert curve.loc[3, "mae_m"] < curve.loc[1, "mae_m"]


def test_log_training_roundtrip(fake_ddl, tmp_path):
    manifest, prepared = fake_ddl
    config = _small_config()
    config["distance"].update(target_transform="log", max_epochs=2)
    split = apply_split(manifest, split_sessions(manifest, 4, 42, keep_extremes=True))
    result = train_distance_cnn(
        split, prepared, tmp_path / "m.pt", tmp_path / "val.csv", config, device="cpu"
    )
    assert "train_loss" in result.history[0]
    val = pd.read_csv(result.validation_predictions_path)
    assert (val["predicted"] > -1).all()
    again = predict_distance(split[split["split"] == "val"], prepared, result.model_path, "cpu")
    np.testing.assert_allclose(again["predicted"], val["predicted"], rtol=1e-4, atol=1e-2)
