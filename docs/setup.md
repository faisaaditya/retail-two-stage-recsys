# Environment record

Every change to the development environment for this project is written here.

| Date | Change | Why |
|---|---|---|
| 2026-12-14 | Created venv `~/venvs/ecomrec` (Python 3.12, WSL Ubuntu 24.04). `~/venvs/ai` untouched. | Pinned dependencies for this project only |
| 2026-12-14 | `pip install -r requirements-dev.txt -e .` (numpy 2.5.5, pandas 3.1.2, pytest 9.2.0) | Week 1: data loading and checks |
| 2026-12-17 | `pip install matplotlib==3.11.2 ipykernel==7.4.0` (dipin di `requirements-notebook.txt`); numpy, pandas, pytest tidak berubah. Kernel `ecomrec` didaftarkan dengan `--sys-prefix` (di dalam venv, bukan di `~/.local`). | Minggu 2: `notebooks/01_eda.ipynb` butuh plot dan kernel Jupyter |
| 2026-12-17 | `pip install lightgbm==4.6.0 scipy==1.18.1` (dipin di `requirements.txt`); numpy, pandas tidak berubah. Versi 4.6.0 dipilih karena lightgbm 4.7.0 wajib menarik paket ketiga (`narwhals`), sedangkan 4.6.0 hanya butuh numpy dan scipy (dicek dengan `pip install --dry-run`). | Ranker E08: LightGBM LambdaRank (keputusan R3-b, `DESIGN.md`, Rancangan ranker) |

Notes:
- No GPU needed for this project (CPU is enough for item-kNN, ALS/BPR and LightGBM at this data size).
- Nothing is installed or changed on the Windows side.
- Notebook dijalankan dengan Jupyter dari `~/venvs/ai` (sudah ada) memakai kernel `ecomrec`, jadi Jupyter tidak dipasang ulang di `ecomrec`:
  `JUPYTER_PATH=~/venvs/ecomrec/share/jupyter ~/venvs/ai/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ecomrec notebooks/01_eda.ipynb`
  (VS Code cukup memilih interpreter `~/venvs/ecomrec/bin/python`.)
- MLflow belum dipasang (keputusan 2026-12-17); dipasang nanti saat eksperimen mulai banyak, dan pemasangannya dicatat di tabel di atas.
