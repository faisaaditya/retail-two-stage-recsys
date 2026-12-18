"""Tests for recsys.tracking without MLflow: metric names, summary -> metrics, config parameters, NullTracker."""
import sys

import numpy as np
import pandas as pd

from recsys.tracking import NullTracker, config_params, metric_name, summary_metrics, tracker


def test_metric_name_valid_for_mlflow():
    assert metric_name("dengan history", "recall@10") == "recall_at_10/dengan_history"
    assert metric_name("semua tanpa berat (D3)", "ndcg@10") == "ndcg_at_10/semua_tanpa_berat_D3"
    assert metric_name("semua", "tanpa rekomendasi") == "tanpa_rekomendasi/semua"


def test_summary_metrics_all_columns_plus_buyers_skip_nan():
    s = pd.DataFrame({"pembeli": [10, 0], "recall@10": [0.5, np.nan], "ndcg@10": [0.25, np.nan]},
                     index=["semua", "baru"])
    assert summary_metrics(s) == {"recall_at_10/semua": 0.5, "ndcg_at_10/semua": 0.25, "buyers/semua": 10.0,
                                  "buyers/baru": 0.0}


def test_summary_metrics_selected_columns():
    s = pd.DataFrame({"pembeli": [10], "recall@10": [0.5], "recall@200": [0.9]}, index=["semua"])
    assert summary_metrics(s, ["recall@200"]) == {"recall_at_200/semua": 0.9, "buyers/semua": 10.0}


def test_config_params(tmp_path):
    (tmp_path / "a.yaml").write_text("x: 1\nz: 3\n")
    (tmp_path / "b.yaml").write_text("y: 0.5\n")
    assert config_params(tmp_path) == {"a.x": 1, "a.z": 3, "b.y": 0.5}


def test_config_params_real_configs():
    p = config_params()
    assert "split.val_days" in p and "ranker.learning_rate" in p


def test_tracker_disabled_is_noop_without_mlflow(tmp_path, monkeypatch):
    # Without --mlflow, mlflow must not be imported (tests and CI run without requirements-mlflow.txt).
    monkeypatch.setitem(sys.modules, "mlflow", None)
    stdout = sys.stdout
    with tracker(False, "run") as t:
        assert isinstance(t, NullTracker) and not t.enabled
        with t.child("E08") as c:
            c.log_metrics({"recall_at_10/semua": 0.5})
            c.log_params({"a": 1})
            c.log_artifact(tmp_path / "missing.txt", "model")
            c.log_text("x", "output.md")
    assert sys.stdout is stdout
