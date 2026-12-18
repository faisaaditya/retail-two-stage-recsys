"""Load and validate the RetailRocket CSV files.

Expected files (Kaggle dataset retailrocket/ecommerce-dataset):
  events.csv                timestamp,visitorid,event,itemid,transactionid
  item_properties_part1.csv timestamp,itemid,property,value
  item_properties_part2.csv timestamp,itemid,property,value
  category_tree.csv         categoryid,parentid
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

EVENTS_FILE = "events.csv"
PROPERTY_FILES = ("item_properties_part1.csv", "item_properties_part2.csv")
CATEGORY_TREE_FILE = "category_tree.csv"
EXPECTED_FILES = (EVENTS_FILE, *PROPERTY_FILES, CATEGORY_TREE_FILE)

EVENT_COLUMNS = ["timestamp", "visitorid", "event", "itemid", "transactionid"]
PROPERTY_COLUMNS = ["timestamp", "itemid", "property", "value"]
TREE_COLUMNS = ["categoryid", "parentid"]
EVENT_TYPES = ("view", "addtocart", "transaction")


class DataError(ValueError):
    """Raised when a raw file does not match the expected schema."""


def missing_files(raw_dir: Path) -> list[str]:
    return [name for name in EXPECTED_FILES if not (Path(raw_dir) / name).is_file()]


def _check_columns(path: Path, expected: list[str]) -> None:
    header = pd.read_csv(path, nrows=0).columns.tolist()
    if header != expected:
        raise DataError(f"{path.name}: columns {header}, expected {expected}")


def load_events(raw_dir: Path) -> pd.DataFrame:
    """Read events.csv with compact dtypes and a UTC datetime column `ts`."""
    path = Path(raw_dir) / EVENTS_FILE
    _check_columns(path, EVENT_COLUMNS)
    df = pd.read_csv(
        path,
        dtype={
            "timestamp": "int64",
            "visitorid": "int64",
            "event": "category",
            "itemid": "int64",
            "transactionid": "Float64",
        },
    )
    validate_events(df)
    df["ts"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df.sort_values("timestamp", kind="stable").reset_index(drop=True)


def validate_events(df: pd.DataFrame) -> None:
    unknown = set(df["event"].astype(str).unique()) - set(EVENT_TYPES)
    if unknown:
        raise DataError(f"events.csv: unknown event types {sorted(unknown)}")
    for col in ("timestamp", "visitorid", "itemid"):
        if df[col].isna().any():
            raise DataError(f"events.csv: null values in {col}")
    tx = df["event"].astype(str) == "transaction"
    if df.loc[tx, "transactionid"].isna().any():
        raise DataError("events.csv: transaction rows without transactionid")


def _read_category_rows(raw_dir: Path, chunksize: int) -> pd.DataFrame:
    """Every `categoryid` row from the property files: timestamp, itemid, value (string)."""
    parts = []
    for name in PROPERTY_FILES:
        path = Path(raw_dir) / name
        _check_columns(path, PROPERTY_COLUMNS)
        for chunk in pd.read_csv(
            path,
            dtype={"timestamp": "int64", "itemid": "int64", "property": "string", "value": "string"},
            chunksize=chunksize,
        ):
            parts.append(chunk.loc[chunk["property"] == "categoryid", ["timestamp", "itemid", "value"]])
    return pd.concat(parts, ignore_index=True)


def load_category_map(raw_dir: Path, chunksize: int = 2_000_000) -> pd.Series:
    """Return itemid -> categoryid, using each item's most recent categoryid value.

    The property files are large, so they are read in chunks and only the
    `categoryid` rows are kept. The latest value can be recorded after the prediction time
    (a small leak, `DESIGN.md`); used by E02. The ranker uses `load_category_history`
    and `recsys.features.category.category_at`.
    """
    cats = _read_category_rows(raw_dir, chunksize)
    latest = cats.sort_values("timestamp", kind="stable").drop_duplicates("itemid", keep="last")
    return pd.Series(
        pd.to_numeric(latest["value"]).astype("int64").to_numpy(),
        index=latest["itemid"].to_numpy(),
        name="categoryid",
    ).rename_axis("itemid")


def load_category_history(raw_dir: Path, chunksize: int = 2_000_000) -> pd.DataFrame:
    """Every item category record: itemid, timestamp, categoryid; sorted by timestamp.

    Used for point-in-time categories (`recsys.features.category.category_at`), so that
    features see only values recorded before the prediction time (decision R2-a, 2026-12-17).
    Consecutive rows with the same value for the same item are kept; they do not change results.
    """
    cats = _read_category_rows(raw_dir, chunksize)
    out = pd.DataFrame({
        "itemid": cats["itemid"].to_numpy(),
        "timestamp": cats["timestamp"].to_numpy(),
        "categoryid": pd.to_numeric(cats["value"]).astype("int64").to_numpy(),
    })
    return out.sort_values(["timestamp", "itemid"], kind="stable").reset_index(drop=True)


def load_category_tree(raw_dir: Path) -> pd.DataFrame:
    path = Path(raw_dir) / CATEGORY_TREE_FILE
    _check_columns(path, TREE_COLUMNS)
    return pd.read_csv(path, dtype={"categoryid": "int64", "parentid": "Int64"})
