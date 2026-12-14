import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from recsys.data.load import (
    EXPECTED_FILES,
    DataError,
    load_category_map,
    load_events,
    missing_files,
    validate_events,
)
from recsys.data.split import seen_share, temporal_split

ROOT = Path(__file__).resolve().parents[1]


def test_all_files_present(raw_dir):
    assert missing_files(raw_dir) == []


def test_load_events_schema(raw_dir):
    ev = load_events(raw_dir)
    assert {"timestamp", "visitorid", "event", "itemid", "transactionid", "ts"} <= set(ev.columns)
    assert str(ev["ts"].dt.tz) == "UTC"
    assert ev["timestamp"].is_monotonic_increasing


def test_validate_rejects_unknown_event(raw_dir):
    ev = load_events(raw_dir).head(5).copy()
    ev["event"] = ev["event"].astype(str)
    ev.loc[0, "event"] = "click"
    with pytest.raises(DataError):
        validate_events(ev)


def test_validate_rejects_transaction_without_id(raw_dir):
    ev = load_events(raw_dir)
    tx_idx = ev.index[ev["event"].astype(str) == "transaction"][0]
    ev.loc[tx_idx, "transactionid"] = pd.NA
    with pytest.raises(DataError):
        validate_events(ev)


def test_category_map_takes_latest_value(raw_dir):
    cats = load_category_map(raw_dir, chunksize=500)
    props = pd.concat(pd.read_csv(raw_dir / n) for n in EXPECTED_FILES[1:3])
    item0 = props[(props["itemid"] == 0) & (props["property"] == "categoryid")]
    assert cats.loc[0] == int(item0.sort_values("timestamp")["value"].iloc[-1])
    assert cats.index.is_unique


def test_temporal_split_is_disjoint_and_ordered(raw_dir):
    ev = load_events(raw_dir)
    train, val, test, b = temporal_split(ev, val_days=7, test_days=7)
    assert len(train) + len(val) + len(test) == len(ev)
    assert train["ts"].max() < b.val_start <= val["ts"].min()
    assert val["ts"].max() < b.test_start <= test["ts"].min()


def test_temporal_split_rejects_too_long_windows(raw_dir):
    ev = load_events(raw_dir)
    with pytest.raises(ValueError):
        temporal_split(ev, val_days=40, test_days=40)


def test_seen_share():
    assert seen_share(pd.Series([1, 2]), pd.Series([1, 1, 3, 4])) == pytest.approx(1 / 3)


def test_download_script_extracts_zip(raw_dir, tmp_path):
    zpath = tmp_path / "archive.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for name in EXPECTED_FILES:
            zf.write(raw_dir / name, arcname=f"nested/{name}")
        zf.writestr("../evil.txt", "should be ignored")
    out = tmp_path / "raw"
    out.mkdir()
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/download_data.py"), "--raw-dir", str(out), "--zip", str(zpath),
         "--manifest", str(tmp_path / "files.md")],
        check=True,
    )
    assert missing_files(out) == []
    assert not (tmp_path / "evil.txt").exists()
    assert "SHA-256" in (tmp_path / "files.md").read_text()


def test_check_script_writes_report(raw_dir, tmp_path):
    out = tmp_path / "report.md"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_data.py"), "--raw-dir", str(raw_dir), "--out", str(out)],
        check=True,
        capture_output=True,
    )
    text = out.read_text()
    for heading in ("## Overview", "## Time range", "## Sparsity", "## Categories", "## Time-based split"):
        assert heading in text
