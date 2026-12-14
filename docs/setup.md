# Environment record

Every change to the development environment for this project is written here.

| Date | Change | Why |
|---|---|---|
| 2026-12-14 | Created venv `~/venvs/ecomrec` (Python 3.12, WSL Ubuntu 24.04). `~/venvs/ai` untouched. | Pinned dependencies for this project only |
| 2026-12-14 | `pip install -r requirements-dev.txt -e .` (numpy 2.5.5, pandas 3.1.2, pytest 9.2.0) | Week 1: data loading and checks |

Notes:
- No GPU needed for this project (CPU is enough for item-kNN, ALS/BPR and LightGBM at this data size).
- Nothing is installed or changed on the Windows side.
