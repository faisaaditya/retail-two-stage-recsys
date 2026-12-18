"""Pencatatan run ke MLflow, opsional (keputusan F1 sampai F7, 2026-12-17; docs/setup.md, "MLflow").

Skrip eksperimen memakai `tracker(enabled, ...)`. Tanpa `--mlflow`, yang dikembalikan `NullTracker` dan
MLflow tidak di-import sama sekali, jadi tes dan CI tidak butuh MLflow. Dengan `--mlflow`, klien
`mlflow-skinny` (requirements-mlflow.txt) mengirim run ke server MLflow di `MLFLOW_TRACKING_URI`
(default http://127.0.0.1:5000, service `mlflow` di docker-compose.yml).

Isi tiap run: parameter dari semua config di configs/ (nama `file.key`), file config dan keluaran skrip
(tabel Markdown) sebagai artefak, lalu satu run anak per model dengan metrik per segmen.
"""
from __future__ import annotations

import io
import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from recsys.config import CONFIG_DIR, read_simple_yaml

DEFAULT_URI = "http://127.0.0.1:5000"
EXPERIMENT = "retail-two-stage-recsys"


def metric_name(segment: str, metric: str) -> str:
    """Nama metrik yang diterima MLflow: `recall@10` + `dengan history` -> `recall_at_10/dengan_history`."""
    def slug(s: str) -> str:
        return re.sub(r"_+", "_", re.sub(r"[^0-9A-Za-z_.-]", "_", s.replace("@", "_at_"))).strip("_")
    return f"{slug(metric)}/{slug(segment)}"


def summary_metrics(summary: pd.DataFrame, columns: list[str] | None = None) -> dict[str, float]:
    """Ringkasan harness (indeks = segmen, kolom = metrik) -> {nama metrik: nilai}; NaN dilewati."""
    cols = columns or [c for c in summary.columns if c != "pembeli"]
    out = {}
    for seg, row in summary.iterrows():
        for c in cols:
            v = row[c]
            if pd.notna(v):
                out[metric_name(str(seg), c)] = float(v)
        if "pembeli" in summary.columns:
            out[metric_name(str(seg), "buyers")] = float(row["pembeli"])
    return out


def config_params(config_dir: Path = CONFIG_DIR) -> dict[str, float]:
    """Semua nilai config sebagai parameter MLflow: `split.val_days`, `ranker.learning_rate`, ..."""
    return {f"{p.stem}.{k}": v for p in sorted(Path(config_dir).glob("*.yaml"))
            for k, v in read_simple_yaml(p).items()}


class _Tee(io.TextIOBase):
    def __init__(self, stream):
        self.stream, self.buffer_ = stream, io.StringIO()

    def write(self, s: str) -> int:
        self.stream.write(s)
        return self.buffer_.write(s)

    def flush(self) -> None:
        self.stream.flush()


class NullTracker:
    """Dipakai tanpa --mlflow: semua metode tidak melakukan apa pun."""

    enabled = False

    @contextmanager
    def child(self, name: str) -> Iterator[NullTracker]:
        yield self

    def log_metrics(self, metrics: dict[str, float]) -> None:
        pass

    def log_params(self, params: dict) -> None:
        pass

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> None:
        pass

    def log_text(self, text: str, file: str) -> None:
        pass


class MlflowTracker(NullTracker):
    enabled = True

    def __init__(self, mlflow):
        self.mlflow = mlflow

    @contextmanager
    def child(self, name: str) -> Iterator[MlflowTracker]:
        with self.mlflow.start_run(run_name=name, nested=True):
            self.mlflow.set_tag("model", name)
            yield self

    def log_metrics(self, metrics: dict[str, float]) -> None:
        self.mlflow.log_metrics(metrics)

    def log_params(self, params: dict) -> None:
        self.mlflow.log_params(params)

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> None:
        self.mlflow.log_artifact(str(path), artifact_path)

    def log_text(self, text: str, file: str) -> None:
        self.mlflow.log_text(text, file)


@contextmanager
def tracker(enabled: bool, run_name: str, tags: dict[str, str] | None = None) -> Iterator[NullTracker]:
    """Run induk untuk satu pemanggilan skrip. Keluaran yang dicetak disimpan sebagai `output.md`."""
    if not enabled:
        yield NullTracker()
        return
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    # URL run anak dicetak mlflow ke stdout dan akan ikut masuk output.md; URL run induk dicetak sendiri di bawah.
    os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "1")
    import mlflow  # hanya bila --mlflow: mlflow-skinny dari requirements-mlflow.txt

    uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI)
    mlflow.set_tracking_uri(uri)
    exp = mlflow.set_experiment(EXPERIMENT)
    tee = _Tee(sys.stdout)
    with mlflow.start_run(run_name=run_name, tags=tags or {}) as run:
        t = MlflowTracker(mlflow)
        t.log_params(config_params())
        for p in sorted(CONFIG_DIR.glob("*.yaml")):
            t.log_artifact(p, "configs")
        sys.stdout = tee
        try:
            yield t
        finally:
            sys.stdout = tee.stream
            t.log_text(tee.buffer_.getvalue(), "output.md")
    print(f"\nRun MLflow: {uri.rstrip('/')}/#/experiments/{exp.experiment_id}/runs/{run.info.run_id}")
