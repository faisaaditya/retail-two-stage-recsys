"""Put the RetailRocket files into data/raw and record their checksums.

Three ways, tried in this order:
  1. The four CSV files are already in data/raw: only verify them.
  2. A zip is in data/raw (for example archive.zip downloaded from the
     Kaggle dataset page in a browser), or given with --zip: extract the
     four expected files from it.
  3. --kaggle: download the zip with your own Kaggle API credentials,
     using only the standard library. Reads KAGGLE_API_TOKEN (sent as a
     Bearer token) or ~/.kaggle/kaggle.json (username + key, Basic auth).
     This path could not be tested where it was written; if it fails,
     use way 2.

Afterwards it writes docs/data-files.md with each file's size and SHA-256,
so a later run can tell whether the data changed.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.data.load import EXPECTED_FILES, missing_files  # noqa: E402

KAGGLE_DATASET = "retailrocket/ecommerce-dataset"
KAGGLE_URL = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET}"


def extract(zip_path: Path, raw_dir: Path) -> None:
    """Extract only the expected CSV names, flattening any folders in the zip."""
    with zipfile.ZipFile(zip_path) as zf:
        by_name = {Path(m.filename).name: m for m in zf.infolist() if not m.is_dir()}
        absent = [n for n in EXPECTED_FILES if n not in by_name]
        if absent:
            raise SystemExit(f"{zip_path.name} does not contain {absent}. Is it the RetailRocket zip?")
        for name in EXPECTED_FILES:
            with zf.open(by_name[name]) as src, open(raw_dir / name, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
            print(f"  extracted {name}")


def kaggle_download(raw_dir: Path) -> Path:
    token = os.environ.get("KAGGLE_API_TOKEN")
    if token:
        auth = f"Bearer {token}"
    else:
        cred_path = Path.home() / ".kaggle" / "kaggle.json"
        if not cred_path.is_file():
            raise SystemExit("No KAGGLE_API_TOKEN and no ~/.kaggle/kaggle.json. Use the browser zip instead.")
        cred = json.loads(cred_path.read_text())
        pair = f"{cred['username']}:{cred['key']}".encode()
        auth = "Basic " + base64.b64encode(pair).decode()
    out = raw_dir / "retailrocket.zip"
    req = urllib.request.Request(KAGGLE_URL, headers={"Authorization": auth})
    print(f"Downloading {KAGGLE_DATASET} from Kaggle ...")
    with urllib.request.urlopen(req, timeout=120) as resp, open(out, "wb") as dst:
        shutil.copyfileobj(resp, dst, length=1 << 20)
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(raw_dir: Path, out: Path) -> None:
    lines = [
        "# RetailRocket files",
        "",
        f"Source: Kaggle dataset `{KAGGLE_DATASET}`. Check its license on the dataset page and note it in README.",
        "",
        "| File | Size (MB) | SHA-256 |",
        "|---|---|---|",
    ]
    for name in EXPECTED_FILES:
        p = raw_dir / name
        lines.append(f"| {name} | {p.stat().st_size / 1e6:.1f} | `{sha256(p)}` |")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--zip", type=Path, help="path to the RetailRocket zip")
    ap.add_argument("--kaggle", action="store_true", help="download with your Kaggle API credentials")
    ap.add_argument("--manifest", type=Path, default=ROOT / "docs" / "data-files.md")
    args = ap.parse_args()
    raw = args.raw_dir
    raw.mkdir(parents=True, exist_ok=True)

    if missing_files(raw):
        zip_path = args.zip
        if zip_path is None:
            zips = sorted(raw.glob("*.zip"))
            zip_path = zips[0] if zips else None
        if zip_path is None and args.kaggle:
            zip_path = kaggle_download(raw)
        if zip_path is None:
            raise SystemExit(
                "Data not found. Download the zip from the Kaggle dataset page "
                f"({KAGGLE_DATASET}), copy it into {raw}, and run this again."
            )
        print(f"Extracting {zip_path.name} ...")
        extract(zip_path, raw)

    still_missing = missing_files(raw)
    if still_missing:
        raise SystemExit(f"Still missing: {still_missing}")
    print("All four files present.")
    write_manifest(raw, args.manifest)


if __name__ == "__main__":
    main()
