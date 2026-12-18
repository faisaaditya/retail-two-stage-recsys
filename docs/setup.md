# Environment record

Every change to the development environment for this project is written here.

| Date | Change | Why |
|---|---|---|
| 2026-12-14 | Created venv `~/venvs/ecomrec` (Python 3.12, WSL Ubuntu 24.04). | Pinned dependencies for this project only |
| 2026-12-14 | `pip install -r requirements-dev.txt -e .` (numpy 2.5.5, pandas 3.1.2, pytest 9.2.0) | Week 1: data loading and checks |
| 2026-12-17 | `pip install matplotlib==3.11.2 ipykernel==7.4.0` (pinned in `requirements-notebook.txt`); numpy, pandas and pytest unchanged. Kernel `ecomrec` registered with `--sys-prefix` (inside the venv, not in `~/.local`). | Week 2: `notebooks/01_eda.ipynb` needs plots and a Jupyter kernel |
| 2026-12-17 | `pip install lightgbm==4.6.0 scipy==1.18.1` (pinned in `requirements.txt`); numpy and pandas unchanged. 4.6.0 rather than 4.7.0 because 4.7.0 also pulls in `narwhals`, while 4.6.0 needs only numpy and scipy (checked with `pip install --dry-run`). | Ranker E08: LightGBM LambdaRank (decision R3-b, `DESIGN.md`, ranker design) |
| 2026-12-17 | `pip install fastapi==0.168.1 uvicorn==0.58.0` (pinned in `requirements.txt`) and `httpx2==2.18.1` (pinned in `requirements-dev.txt`, tests only). No `[standard]` extra. Every fastapi version checked (0.160.0 to 0.168.1) pulls in `opentelemetry-api` (small, pure Python), so the latest was kept. httpx2 replaces httpx because Starlette's TestClient marks httpx as deprecated; the package count is the same (checked with `pip install --dry-run` and `pip check`). numpy, pandas, lightgbm and scipy unchanged. | Serving step 1: FastAPI `/recommend` and `/health` (`src/recsys/api/`) |
| 2026-12-17 | Docker Engine from Docker's official apt repository inside WSL Ubuntu: docker-ce 29.10.2, containerd.io 2.4.3, docker-compose-plugin 5.8.1, docker-buildx-plugin. | Docker Engine inside WSL rather than Docker Desktop's WSL integration, to keep Windows and Linux separate |
| 2026-12-17 | `pip install mlflow-skinny==3.18.2` (pinned in `requirements-mlflow.txt`, separate from `requirements.txt`). 28 packages including mlflow-skinny; no existing package changed version; `pip check` clean. Skinny rather than full `mlflow`: the full package adds 63 packages (about 189 MB, including pyarrow, scikit-learn and narwhals), skinny adds 28 (about 18 MB). | Experiment tracking with MLflow (decisions F1 to F7, see MLflow below) |

Notes:

- No GPU is needed (CPU is enough for item-kNN, ALS/BPR and LightGBM at this data size).
- The notebook runs with an existing Jupyter install using the `ecomrec` kernel, so Jupyter is not installed in `ecomrec`:
  `JUPYTER_PATH=~/venvs/ecomrec/share/jupyter jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ecomrec notebooks/01_eda.ipynb`
  (In VS Code, select the interpreter `~/venvs/ecomrec/bin/python`.)
- MLflow is optional (see below). Without `--mlflow`, scripts and tests do not need it.

## Docker Engine in WSL Ubuntu

Docker Engine is installed inside WSL Ubuntu from Docker's official apt repository ([docs.docker.com/engine/install/ubuntu](https://docs.docker.com/engine/install/ubuntu/) and the Linux post-install steps), not through Docker Desktop's WSL integration.

If Docker Desktop was used before, turn off its WSL integration for the distro (Settings > Resources > WSL integration), run `wsl --shutdown`, and check that no Docker Desktop leftovers shadow the apt packages:

```bash
docker info --format '{{.OperatingSystem}} | {{.ServerVersion}}'   # should name Ubuntu, not Docker Desktop
docker compose version                                             # should match the docker-compose-plugin package
docker context ls                                                  # only "default"
ls -l /usr/bin/docker                                              # a regular file, not a symlink
docker run --rm hello-world                                        # works without sudo (docker group)
```

Leftover symlinks in `/usr/local/lib/docker/cli-plugins/` or `~/.docker/` that point into Docker Desktop folders take priority over the apt plugins; remove those symlinks only.

## Docker Compose for the API (serving step 2)

Files: `Dockerfile`, `.dockerignore`, `docker-compose.yml`. No new Python dependencies.

- **Image `retail-recsys-api`:**
  - base `python:3.12-slim` (Python 3.12.16) plus the system package `libgomp1` (needed by the lightgbm wheel);
  - only `requirements.txt` is installed (numpy, pandas, lightgbm, scipy, fastapi, uvicorn), no dev dependencies;
  - the image holds only `configs/` and `src/`, with `PYTHONPATH=/app/src`;
  - runs as the non-root user `app` (uid 10001);
  - 622 MB; first build 71 s (including pulling the base image).
- **Read-only volumes, not in the image:**
  - `./data/raw` -> `/app/data/raw` (RetailRocket CSVs);
  - `./data/models` -> `/app/data/models` (`e08_lgbm.txt`; without it, `rerank=true` returns 503).
- **Healthcheck:** `GET /health` through `python -c urllib` (the slim image has no curl); interval 10 s, `start_period` 60 s.
- **Measured 2026-12-17:**
  - startup until `/health` answers: 21 s;
  - container memory 1.22 GiB after startup and 2.17 GiB after the load test according to `docker stats`. That figure includes the active page cache of the CSVs. Process RSS stays at about 1.4 GB and flat, so there is no leak (`latency.md`, Diagnosis). No memory limit is set.
  - Decision M1: memory is measured as process RSS (`VmRSS`, or cgroup `anon`), not `docker stats`. The commands are in `latency.md`.
- **Checked:**
  - container answers are identical to the API outside the container for 206 request pairs: 103 visitors, with and without `rerank=true`, including unknown visitors;
  - `/app/data/raw` is read-only inside the container.

```bash
docker compose up -d --build        # build the image and start; wait for (healthy)
docker compose ps                   # STATUS: Up ... (healthy)
curl localhost:8000/health
curl "localhost:8000/recommend?visitorid=2656&k=5&rerank=true"
docker compose logs -f api
docker compose down
```

## MLflow (optional, decisions F1 to F7)

Files: `requirements-mlflow.txt`, `Dockerfile.mlflow`, service `mlflow` in `docker-compose.yml`, `src/recsys/tracking.py`, option `--mlflow` in `scripts/run_covisit.py` and `scripts/run_ranker.py`, `tests/test_tracking.py`.

- **Decisions F1 to F7:**
  - F1: only the `mlflow-skinny` 3.18.2 client in the venv (no server, UI or SQL);
  - F2: the server is the `mlflow` service in `docker-compose.yml`, under `profiles: [mlflow]`, with its own image from `python:3.12-slim` + `mlflow==3.18.2`;
  - F3: run data in `./mlruns/` (git-ignored);
  - F4: only the E07 and E08 test runs are re-run with tracking; E00 to E06 stay in `experiments.md` only;
  - F5: the E08 booster is logged as an artifact;
  - F6: the API still loads the model from a file (`data/models/e08_lgbm.txt`); loading from MLflow is deferred;
  - F7: pins live in a separate `requirements-mlflow.txt`, so the API image and CI stay free of MLflow.
- **Without `--mlflow`** scripts run as before: `NullTracker` does nothing and `mlflow` is not imported (checked in `tests/test_tracking.py`).
- **What one run holds** (experiment `retail-two-stage-recsys`):
  - a parent run `run_covisit test` or `run_ranker test`, tagged `script` and `step`;
  - parameters: every value in `configs/*.yaml`, named `file.key` (for example `ranker.learning_rate`, `eval.candidate_n`);
  - artifacts: the config files in `configs/`, and the script output (the same Markdown tables it prints) as `output.md`;
  - the parent run has no metrics. Metrics are in child runs, one per model (tag `model`, for example E05, E07-first, E08), per segment. Metric names are `metric/segment` because MLflow rejects `@` and brackets; segment names come from the code's segment labels (for example `recall_at_10/semua` = all buyers, `ndcg_at_10/dengan_history` = with history). `run_covisit` also logs `recall_at_200/<segment>` (candidate recall);
  - in `run_ranker.py test`, the E08 child run stores the booster as `model/e08_booster.txt` (LightGBM text format), identical to the `data/models/e08_lgbm.txt` that the API loads (checked with `cmp`).
- **Server:** `mlflow server` with a SQLite backend at `mlruns/mlflow.db` and artifacts in `mlruns/artifacts/` (proxied by the server, so clients only need its URL). The port is bound to `127.0.0.1:5000` only, because the server has no login. The container runs as the host user (`${UID:-1000}:${GID:-1000}`) so files in `mlruns/` are not owned by root. The image `retail-recsys-mlflow:3.18.2` is 1.3 GB (full `mlflow`) and is not used by the API.
- **Client server URL:** `MLFLOW_TRACKING_URI`, default `http://127.0.0.1:5000`. MLflow's own run-URL printing is turned off (`MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT=1`) so that `output.md` matches the output without `--mlflow`; the scripts print one `MLflow run: <url>` line at the end.

```bash
pip install -r requirements-mlflow.txt                  # once; mlflow-skinny client in the venv
mkdir -p mlruns                                          # before the first start, so it is owned by you, not root
docker compose --profile mlflow up -d --build mlflow     # server; UI at http://localhost:5000
python scripts/run_covisit.py test --mlflow              # E05 to E07 (about 1.5 minutes)
python scripts/run_ranker.py test --mlflow               # E07-first and E08, booster as artifact (about 10 minutes)
docker compose --profile mlflow down
```
