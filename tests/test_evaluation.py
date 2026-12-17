"""Tests de l'évaluation commune (étape 4) sur des tables de scores synthétiques."""

import json
import math

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.evaluation.evaluate import (
    attach_columns,
    load_baseline_tuning,
    read_scores,
    save_json,
    score_test_once,
    time_baseline,
)
from src.evaluation.metrics import (
    binary_metrics,
    recall_by_distance,
    recall_by_group,
    summary_table,
    wilson_interval,
)
from src.evaluation.plots import (
    plot_recall_vs_distance,
    plot_roc_curves,
    plot_score_distributions,
)

CONFIG = load_config()


def scores_table(scores, labels, distance=None, prefix="w"):
    n = len(scores)
    return pd.DataFrame(
        {
            "id": [f"{prefix}{i}" for i in range(n)],
            "score": np.asarray(scores, dtype=float),
            "label": np.asarray(labels, dtype=int),
            "distance": np.full(n, np.nan) if distance is None else distance,
            "source": "TEST",
        }
    )


def test_binary_metrics_counts_and_rates():
    labels = [1, 1, 1, 0, 0, 0, 0]
    scores = [0.9, 0.6, 0.2, 0.7, 0.1, 0.1, 0.1]
    m = binary_metrics(labels, scores, threshold=0.5, window_s=0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 * 2 / (2 * 2 + 1 + 1))
    assert m["false_alarm_rate"] == pytest.approx(1 / 4)
    # 4 fenêtres de bruit de 0,5 s = 2 s de bruit ; 1 fausse alarme -> 1800 par heure.
    assert m["false_alarms_per_hour"] == pytest.approx(1800.0)
    assert 0.0 <= m["roc_auc"] <= 1.0


def test_threshold_is_inclusive():
    m = binary_metrics([1, 0], [0.5, 0.49], threshold=0.5, window_s=0.5)
    assert m["tp"] == 1 and m["fp"] == 0


def test_drone_only_set_gives_recall_only():
    """DDL ne contient que des drones : précision, F1, fausses alarmes et AUC n'ont pas de sens."""
    m = binary_metrics([1, 1, 1, 1], [0.9, 0.8, 0.2, 0.1], threshold=0.5, window_s=0.5)
    assert m["recall"] == pytest.approx(0.5)
    for key in ("precision", "f1", "false_alarm_rate", "false_alarms_per_hour", "roc_auc"):
        assert math.isnan(m[key]), key


def test_binary_metrics_rejects_bad_inputs():
    with pytest.raises(ValueError):
        binary_metrics([0, 2], [0.1, 0.2], 0.5, 0.5)
    with pytest.raises(ValueError):
        binary_metrics([0, 1], [0.1, np.nan], 0.5, 0.5)
    with pytest.raises(ValueError):
        binary_metrics([0, 1, 1], [0.1, 0.2], 0.5, 0.5)


def test_wilson_interval_stays_in_unit_range():
    low, high = wilson_interval(10, 10)
    assert 0.0 < low < 1.0 and high == pytest.approx(1.0)
    low, high = wilson_interval(0, 10)
    assert low == pytest.approx(0.0) and 0.0 < high < 1.0
    low, high = wilson_interval(50, 100)
    assert low < 0.5 < high
    assert all(math.isnan(v) for v in wilson_interval(0, 0))


def test_recall_by_distance_bins_and_ignores_negatives():
    distance = [5.0, 20.0, 30.0, 49.9, 50.0, 80.0, np.nan, 10.0]
    labels = [1, 1, 1, 1, 1, 1, 1, 0]
    scores = [0.9, 0.1, 0.9, 0.9, 0.2, 0.9, 0.9, 0.9]
    table = recall_by_distance(scores_table(scores, labels, distance), 0.5, bin_m=25)
    assert table["bin_start_m"].tolist() == [0.0, 25.0, 50.0, 75.0]
    assert table["bin_end_m"].tolist() == [25.0, 50.0, 75.0, 100.0]
    assert table["n"].tolist() == [2, 2, 1, 1]
    assert table["detected"].tolist() == [1, 2, 0, 1]
    assert table["recall"].tolist() == pytest.approx([0.5, 1.0, 0.0, 1.0])
    assert (table["ci_low"] <= table["recall"]).all()
    assert (table["recall"] <= table["ci_high"]).all()


def test_recall_by_distance_empty():
    table = recall_by_distance(scores_table([0.9], [0]), 0.5, bin_m=25)
    assert table.empty


def test_recall_by_group():
    table = scores_table([0.9, 0.1, 0.9, 0.9], [1, 1, 1, 1])
    table["drone_model"] = ["MINI", "MINI", "PRO4", "PRO4"]
    result = recall_by_group(table, 0.5, "drone_model").set_index("drone_model")
    assert result.loc["MINI", "recall"] == pytest.approx(0.5)
    assert result.loc["PRO4", "recall"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        recall_by_group(table, 0.5, "absente")


def test_summary_table_uses_each_method_threshold():
    val = scores_table([0.9, 0.4, 0.3, 0.1], [1, 1, 0, 0])
    tables = {("A", "val"): val, ("B", "val"): val}
    summary = summary_table(tables, {"A": 0.5, "B": 0.35}, window_s=0.5).set_index("method")
    assert summary.loc["A", "recall"] == pytest.approx(0.5)
    assert summary.loc["B", "recall"] == pytest.approx(1.0)


def test_read_scores_checks_format(tmp_path):
    good = scores_table([0.2, 0.8], [0, 1])
    good.to_csv(tmp_path / "ok.csv", index=False)
    assert read_scores(tmp_path / "ok.csv")["label"].tolist() == [0, 1]
    good.drop(columns=["distance"]).to_csv(tmp_path / "missing.csv", index=False)
    with pytest.raises(ValueError):
        read_scores(tmp_path / "missing.csv")
    pd.concat([good, good]).to_csv(tmp_path / "dup.csv", index=False)
    with pytest.raises(ValueError):
        read_scores(tmp_path / "dup.csv")
    with pytest.raises(FileNotFoundError):
        read_scores(tmp_path / "absent.csv")


def test_score_test_once_never_recomputes(tmp_path):
    path = tmp_path / "test_scores.csv"
    calls = []

    def compute():
        calls.append(1)
        return scores_table([0.7, 0.3], [1, 1])

    first = score_test_once(path, compute)
    second = score_test_once(path, compute)
    assert len(calls) == 1
    pd.testing.assert_frame_equal(first, second)


def test_attach_columns_joins_on_window_id():
    table = scores_table([0.7, 0.3], [1, 1])
    manifest = pd.DataFrame({"window_id": ["w1", "w0"], "drone_model": ["PRO4", "MINI"]})
    merged = attach_columns(table, manifest, ["drone_model"])
    assert merged["id"].tolist() == ["w0", "w1"]
    assert merged["drone_model"].tolist() == ["MINI", "PRO4"]
    with pytest.raises(ValueError):
        attach_columns(table, manifest, ["session"])


def test_load_baseline_tuning(tmp_path):
    path = tmp_path / "reglage.json"
    path.write_text(json.dumps({"tau_db": 7.0, "threshold": 0.742, "validation_f1": 0.858}))
    assert load_baseline_tuning(path) == {"tau_db": 7.0, "threshold": 0.742}
    path.write_text(json.dumps({"tau_db": 7.0}))
    with pytest.raises(ValueError):
        load_baseline_tuning(path)


def test_save_json_replaces_nan(tmp_path):
    path = tmp_path / "m.json"
    save_json({"a": math.nan, "t": pd.DataFrame({"x": [1.0, np.nan]})}, path)
    content = json.loads(path.read_text())
    assert content["a"] is None
    assert content["t"] == [{"x": 1.0}, {"x": None}]


def test_time_baseline_returns_positive_ms():
    rate = float(CONFIG["audio"]["sample_rate_hz"])
    n = int(CONFIG["audio"]["window_s"] * rate)
    rng = np.random.default_rng(0)
    waves = [(0.01 * rng.standard_normal(n)).astype(np.float32) for _ in range(3)]
    assert time_baseline(waves, rate, CONFIG["baseline"], tau_db=7.0) > 0


def test_cnn_threshold_and_timing_from_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from src.evaluation.evaluate import load_cnn_threshold, time_cnn
    from src.models.cnn import DroneCNN

    rate = int(CONFIG["audio"]["sample_rate_hz"])
    n = int(CONFIG["audio"]["window_s"] * rate)
    model = DroneCNN(CONFIG["cnn"])
    path = tmp_path / "cnn.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": dict(CONFIG["cnn"]),
            "feature_config": dict(CONFIG["logmel"]),
            "sample_rate_hz": rate,
            "feature_mean": 0.0,
            "feature_std": 1.0,
            "threshold": 0.634,
        },
        path,
    )
    assert load_cnn_threshold(path) == pytest.approx(0.634)
    waves = [np.zeros(n, dtype=np.float32) for _ in range(2)]
    assert time_cnn(waves, path, n_threads=1) > 0


def test_plots_write_png(tmp_path):
    rng = np.random.default_rng(0)
    labels = np.r_[np.ones(50), np.zeros(50)].astype(int)
    val = {
        "Baseline": scores_table(rng.uniform(size=100), labels),
        "CNN": scores_table(np.clip(labels * 0.6 + rng.uniform(0, 0.4, 100), 0, 1), labels),
    }
    distance = rng.uniform(0, 200, 60)
    test = {name: scores_table(rng.uniform(size=60), np.ones(60), distance) for name in val}
    thresholds = {"Baseline": 0.5, "CNN": 0.6}
    curves = {name: recall_by_distance(test[name], thresholds[name], 25) for name in test}
    plot_recall_vs_distance(curves, tmp_path / "r.png", dpi=50)
    plot_roc_curves(val, tmp_path / "roc.png", dpi=50)
    plot_score_distributions(val, test, thresholds, tmp_path / "s.png", dpi=50)
    for name in ("r.png", "roc.png", "s.png"):
        assert (tmp_path / name).stat().st_size > 0
    with pytest.raises(ValueError):
        plot_roc_curves({"CNN": test["CNN"]}, tmp_path / "bad.png", dpi=50)
