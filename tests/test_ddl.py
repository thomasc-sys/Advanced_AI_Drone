"""Tests de la préparation DDL sur un faux zip synthétique (mêmes formats que le vrai)."""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from src.config import load_config
from src.data.ddl import (
    STATUS_EMPTY,
    STATUS_LONG,
    STATUS_NORMAL,
    boundary_jump_ratio,
    continuity_report,
    list_ddl_snippets,
    parse_ddl_filename,
    plan_windows,
    prepare_ddl_windows,
    snippets_per_window,
)
from src.data.preprocess import resample, rms_dbfs, to_int16
from src.data.window_store import NpyWindowStore
from src.training.train_cnn import validate_cnn_manifest

REAL_NAME = "20210331180849PRO41931490312878R310321-T012-006211.wav"
RATE = 96000
SNIPPET = 9600  # 100 ms à 96 kHz
CHANNELS = 8


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def ddl_cfg(config):
    return config["datasets"]["ddl"]


def _name(seq, distance=50, model="MINI", session="T004", altitude="010"):
    return f"20210329141240{model}003{distance:03d}{altitude}2886R290321-{session}-{seq:06d}.wav"


def _wav_bytes(n_samples, t0=0):
    """Sinusoïde continue à 200 Hz : des extraits qui se suivent se raccordent sans saut."""
    t = (np.arange(n_samples) + t0) / RATE
    tone = 0.1 * np.sin(2 * np.pi * 200 * t)
    audio = np.repeat(tone[:, None], CHANNELS, axis=1).astype(np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, audio, RATE, format="WAV", subtype="PCM_32")
    return buffer.getvalue()


@pytest.fixture()
def fake_zip(tmp_path):
    """Session T004 : 12 extraits normaux, un trou, 1 vide, 1 long ; session T005 : 5 normaux."""
    path = tmp_path / "ddl.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for seq in range(100, 112):  # 12 extraits normaux consécutifs
            archive.writestr(
                f"real_data/290321-T004/{_name(seq)}", _wav_bytes(SNIPPET, seq * SNIPPET)
            )
        archive.writestr(
            f"real_data/290321-T004/{_name(113)}", _wav_bytes(SNIPPET)
        )  # après un trou
        archive.writestr(f"real_data/290321-T004/{_name(114)}", _wav_bytes(0))  # vide
        archive.writestr(f"real_data/290321-T004/{_name(115)}", _wav_bytes(3 * SNIPPET))  # long
        for seq in range(1, 6):
            name = _name(seq, distance=150 + seq, model="PRO4", session="T005")
            archive.writestr(f"real_data/290321-T005/{name}", _wav_bytes(SNIPPET, seq * SNIPPET))
    return path


def test_parse_real_filename(ddl_cfg):
    parsed = parse_ddl_filename(REAL_NAME, ddl_cfg["filename_fields"])
    assert parsed["timestamp"] == "20210331180849"
    assert parsed["label"] == "PRO4"
    assert parsed["azimuth_deg"] == 193
    assert parsed["distance_m"] == 149
    assert parsed["altitude_m"] == 31
    assert parsed["temperature_k"] == pytest.approx(287.8)
    assert parsed["data_type"] == "R"
    assert parsed["flight_id"] == "310321"
    assert parsed["session_id"] == "T012"
    assert parsed["sequence_id"] == 6211
    assert parsed["name_ok"]


def test_unreadable_altitude_keeps_name(ddl_cfg):
    # Cas réel : 11 fichiers de la session T005 ont une altitude « 0-0 ».
    name = "20210329142356MINI2350010-02886R290321-T005-012002.wav"
    parsed = parse_ddl_filename(name, ddl_cfg["filename_fields"])
    assert np.isnan(parsed["altitude_m"])
    assert parsed["distance_m"] == 1
    assert parsed["name_ok"]


def test_inventory_statuses(fake_zip, ddl_cfg):
    snippets = list_ddl_snippets(fake_zip, ddl_cfg)
    counts = snippets["status"].value_counts().to_dict()
    assert counts == {STATUS_NORMAL: 18, STATUS_EMPTY: 1, STATUS_LONG: 1}
    assert set(snippets["label"]) == {1}


def test_windows_never_cross_gaps(fake_zip, ddl_cfg, config):
    snippets = list_ddl_snippets(fake_zip, ddl_cfg)
    n = snippets_per_window(config["audio"], ddl_cfg)
    assert n == 5
    plan = plan_windows(snippets, n)
    # T004 : 12 consécutifs -> 2 fenêtres (2 restes écartés) ; 113 isolé -> rien. T005 : 1.
    assert plan.groupby("session").size().to_dict() == {"290321-T004": 2, "290321-T005": 1}
    for _, row in plan.iterrows():
        assert row["seq_end"] - row["seq_start"] == n - 1
    report = continuity_report(snippets, plan).set_index("session")
    assert report.loc["290321-T004", "sequence_gaps"] == 1
    assert report.loc["290321-T004", "windows"] == 2


def test_prepared_windows_follow_louis_contract(fake_zip, ddl_cfg, config, tmp_path):
    snippets = list_ddl_snippets(fake_zip, ddl_cfg)
    plan = plan_windows(snippets, snippets_per_window(config["audio"], ddl_cfg))
    prepared = tmp_path / "prepared"
    manifest = prepare_ddl_windows(fake_zip, plan, prepared, config)

    checked = validate_cnn_manifest(manifest)  # contrat du CNN de Louis
    assert (checked["split"] == "test").all()
    assert manifest["distance"].between(150, 156).sum() == 1  # fenêtre PRO4
    # Une session = un groupe : jamais partagée entre deux splits si on redécoupe.
    assert manifest.groupby("hash_audio")["session"].nunique().eq(1).all()

    store = NpyWindowStore(prepared, window_samples=8000)
    window = store.read_manifest_row(manifest.iloc[0])
    assert window.shape == (8000,)
    assert rms_dbfs(window) == pytest.approx(20 * np.log10(0.1 / np.sqrt(2)), abs=0.3)
    # Sinusoïde continue : les raccords ne doivent pas créer de saut.
    assert manifest["boundary_jump_ratio"].max() <= 1.05


def test_prepare_resumes_without_rewriting(fake_zip, ddl_cfg, config, tmp_path):
    snippets = list_ddl_snippets(fake_zip, ddl_cfg)
    plan = plan_windows(snippets, snippets_per_window(config["audio"], ddl_cfg))
    prepared = tmp_path / "prepared"
    first = prepare_ddl_windows(fake_zip, plan, prepared, config)
    npy = prepared / "ddl" / "290321-T004.npy"
    mtime = npy.stat().st_mtime_ns
    second = prepare_ddl_windows(fake_zip, plan, prepared, config)
    assert npy.stat().st_mtime_ns == mtime
    pd.testing.assert_frame_equal(
        first.drop(columns=["timestamp"]).reset_index(drop=True),
        second.drop(columns=["timestamp"]).reset_index(drop=True),
        check_dtype=False,
    )


def test_jump_ratio_detects_discontinuity():
    t = np.arange(SNIPPET) / RATE
    smooth = np.sin(2 * np.pi * 200 * t).astype(np.float32) * 0.1
    assert boundary_jump_ratio([smooth, smooth + 0.5]) > 3


def test_resample_and_int16():
    signal = np.zeros(48000, dtype=np.float32)
    assert resample(signal, 96000, 16000).shape == (8000,)
    clipped = to_int16(np.array([2.0, -2.0, 0.5], dtype=np.float32))
    assert clipped.dtype == np.int16
    assert clipped.tolist() == [32767, -32768, 16384]
