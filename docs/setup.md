# Environment record

Every change to the development environment for this project is written here.

| Date | Change | Why |
|---|---|---|
| 2026-12-14 | Created venv `~/venvs/ecomrec` (Python 3.12, WSL Ubuntu 24.04). `~/venvs/ai` untouched. | Pinned dependencies for this project only |
| 2026-12-14 | `pip install -r requirements-dev.txt -e .` (numpy 2.5.5, pandas 3.1.2, pytest 9.2.0) | Week 1: data loading and checks |
| 2026-12-17 | `pip install matplotlib==3.11.2 ipykernel==7.4.0` (pinned in `requirements-notebook.txt`); numpy, pandas and pytest unchanged. The `ecomrec` kernel is registered with `--sys-prefix` (inside the venv, not in `~/.local`). | Week 2: `notebooks/01_eda.ipynb` needs plots and a Jupyter kernel |
| 2026-12-17 | `pip install lightgbm==4.6.0 scipy==1.18.1` (pinned in `requirements.txt`); numpy and pandas unchanged. Version 4.6.0 because lightgbm 4.7.0 requires a third package (`narwhals`), while 4.6.0 needs only numpy and scipy (checked with `pip install --dry-run`). | Ranker E08: LightGBM LambdaRank (decision R3-b, `DESIGN.md`, ranker design) |
| 2026-12-17 | `pip install fastapi==0.168.1 uvicorn==0.58.0` (pinned in `requirements.txt`) and `httpx2==2.18.1` (pinned in `requirements-dev.txt`, tests only). Pulled in: starlette 1.10.0, pydantic 2.14.4, pydantic_core 2.50.5, anyio 4.16.0, annotated-doc 0.0.7, annotated-types 0.8.0, typing-inspection 0.4.5, opentelemetry-api 1.46.2 (fastapi); click 8.5.1, h11 0.16.0 (uvicorn); httpcore2 2.18.1, truststore 0.10.5, idna 3.22 (httpx2). numpy, pandas, lightgbm and scipy unchanged. No `[standard]` extra. Every fastapi version checked (0.160.0 to 0.168.1) requires `opentelemetry-api` (a small pure-Python package), so the latest version is used. httpx 0.29.0 was installed and then removed (with httpcore and certifi) because TestClient marks it as deprecated; httpx2 replaces it with the same number of packages (checked with `pip install --dry-run` and `pip check`). httpx2 and opentelemetry-api approved by the project owner 2026-12-17. | Serving step 1: FastAPI `/recommend` and `/health` (`src/recsys/api/`) |
| 2026-12-17 | Docker Engine installed in WSL Ubuntu by the project owner (sudo, official Docker apt repository, `docker.sources`): docker-ce 5:29.10.2-1~ubuntu.24.04~noble, docker-ce-cli 5:29.10.2-1~ubuntu.24.04~noble, docker-ce-rootless-extras 5:29.10.2-1~ubuntu.24.04~noble, containerd.io 2.4.3-1~ubuntu.24.04~noble, docker-compose-plugin 5.8.1-1~ubuntu.24.04~noble; buildx from the docker-buildx-plugin package. `docker info`: Ubuntu 24.04.5 LTS, server 29.10.2. Docker Desktop's WSL integration was then turned off for Ubuntu (see the check below). | Decision 2026-12-17: Docker Engine inside WSL, not Docker Desktop, to keep Windows and Linux separate |
| 2026-12-17 | `pip install mlflow-skinny==3.18.2` (pinned in `requirements-mlflow.txt`, separate from `requirements.txt`). Packages added (28 including mlflow-skinny): cachetools 7.3.6, certifi 2026.11.20, cffi 2.1.1, charset-normalizer 3.5.3, cloudpickle 3.1.3, cryptography 51.0.1, databricks-sdk 0.178.0, gitdb 4.0.12, GitPython 3.2.1, google-auth 2.63.7, importlib_metadata 10.2.0, lazy-importer 0.1.0, opentelemetry-proto 1.46.2, opentelemetry-sdk 1.46.2, opentelemetry-semantic-conventions 0.67b2, protobuf 7.37.0, pyasn1 0.6.5, pyasn1_modules 0.4.2, pycparser 3.12, python-dotenv 1.2.4, python-multipart 0.0.36, PyYAML 6.0.5, requests 2.34.2, smmap 5.0.3, sqlparse 0.6.1, urllib3 2.8.1, zipp 4.1.2. No existing package changed version; `pip check` is clean. Skinny instead of the full `mlflow`: the full package adds 63 packages (about 189 MB, including pyarrow, scikit-learn and narwhals), skinny adds 28 (about 18 MB); checked with `pip install --dry-run`. | Experiment logging to MLflow (decisions F1 to F7, 2026-12-17; MLflow section below) |
| 2026-12-18 | `pip install ruff==0.17.8` (pinned in `requirements-dev.txt`); no other package added or changed, `pip check` is clean. Config in `pyproject.toml` (`[tool.ruff]`: rules E, F, I, B, UP; line length 120; target py312). Run with `make lint`; CI runs `ruff check .` before pytest. | Lint in CI (project owner's request 2026-12-18) |

Notes:
- No GPU needed for this project (CPU is enough for item-kNN, ALS/BPR and LightGBM at this data size).
- Nothing is installed or changed on the Windows side.
- The notebook runs with the Jupyter from `~/venvs/ai` (already there) and the `ecomrec` kernel, so Jupyter is not installed again in `ecomrec`:
  `JUPYTER_PATH=~/venvs/ecomrec/share/jupyter ~/venvs/ai/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ecomrec notebooks/01_eda.ipynb`
  (In VS Code, select the interpreter `~/venvs/ecomrec/bin/python`.)
- MLflow was added on 2026-12-17 as an option (MLflow section below). Without `--mlflow`, scripts and tests do not need it.

## Docker Engine in WSL Ubuntu (decided and installed 2026-12-17)

Decision of the project owner, 2026-12-17: use **Docker Engine inside WSL Ubuntu**, not the Docker Desktop WSL integration, so that Windows and Linux stay separate. Docker Engine comes from the official Docker apt repository (docs.docker.com/engine/install/ubuntu and /linux-postinstall). The project owner ran the installation (it needs sudo); the versions are in the table above.

If Docker Desktop is also installed on Windows, turn off its WSL integration for Ubuntu and restart WSL; otherwise its CLI and plugins can shadow the ones from apt.

Check that the setup is right:

```bash
docker info --format '{{.OperatingSystem}} | {{.ServerVersion}}'   # names Ubuntu, not Docker Desktop
docker compose version                                             # matches the docker-compose-plugin apt package
dpkg -l docker-compose-plugin | tail -1                            # the apt package version to compare with
docker context ls                                                  # only "default"
docker run --rm hello-world                                        # works without sudo (user in the docker group)
```

Checked 2026-12-17: Ubuntu 24.04.5 LTS, server 29.10.2, Compose v5.8.1 and buildx v0.39.1 from the apt packages, only the `default` context, and hello-world runs without sudo.

## Docker Compose for the API (serving step 2, 2026-12-17)

Files: `Dockerfile`, `.dockerignore`, `docker-compose.yml`. No new Python dependencies.

- **Image `retail-recsys-api`:**
  - base `python:3.12-slim` (Python 3.12.16), plus the system package `libgomp1` (needed by the lightgbm wheel);
  - only `requirements.txt` is installed (numpy, pandas, lightgbm, scipy, fastapi, uvicorn), no dev dependencies;
  - the image holds only `configs/` and `src/`, with `PYTHONPATH=/app/src`;
  - runs as the non-root user `app` (uid 10001);
  - size 622 MB, first build 71 s (including pulling the base image).
- **Read-only volumes, not in the image:**
  - `./data/raw` -> `/app/data/raw` (RetailRocket CSVs);
  - `./data/models` -> `/app/data/models` (`e08_lgbm.txt`; without this file `rerank=true` returns 503).
- **Healthcheck:** `GET /health` through `python -c urllib` (the slim image has no curl); interval 10 s, `start_period` 60 s.
- **Measured 2026-12-17:**
  - startup until `/health` answers: 21 s;
  - container memory 1.22 GiB after startup and 2.17 GiB after the load test according to `docker stats`. These numbers include the active CSV page cache. Process RSS stays at about 1.4 GB and flat, so there is no leak (`latency.md`, Diagnosis). No memory limit.
  - Decision 2026-12-17 (M1): memory is measured as process RSS (`VmRSS`, or cgroup `anon`), not with `docker stats`. The commands are in `latency.md`, "Cara mengukur memori".
- **Checked:**
  - the container's answers are identical to the API outside the container for 206 request pairs: 103 visitors, with and without `rerank=true`, including unknown visitors;
  - `/app/data/raw` is read-only inside the container.

```bash
docker compose up -d --build        # build the image and start it; wait for (healthy)
docker compose ps                   # STATUS: Up ... (healthy)
curl localhost:8000/health
curl "localhost:8000/recommend?visitorid=2656&k=5&rerank=true"
docker compose logs -f api
docker compose down
```

## MLflow (optional, decisions F1 to F7, 2026-12-17)

Files: `requirements-mlflow.txt`, `Dockerfile.mlflow`, the `mlflow` service in `docker-compose.yml`, `src/recsys/tracking.py`, the `--mlflow` option in `scripts/run_covisit.py` and `scripts/run_ranker.py`, `tests/test_tracking.py`.

- **Decisions F1 to F7 (approved by the project owner 2026-12-17):**
  - F1: only the `mlflow-skinny` 3.18.2 client in the venv (no server, UI or SQL);
  - F2: the server is the `mlflow` service in `docker-compose.yml`, with `profiles: [mlflow]` and its own image from `python:3.12-slim` + `mlflow==3.18.2`;
  - F3: run data in `./mlruns/` (already in `.gitignore`);
  - F4: only the E07 and E08 test runs are re-run with logging; E00 to E06 stay in `experiments.md` only;
  - F5: the E08 booster is logged as an artifact;
  - F6: the API keeps loading the model from a file (`data/models/e08_lgbm.txt`); loading from MLflow is deferred;
  - F7: the pin is in a separate `requirements-mlflow.txt`, so the API image and CI stay without MLflow.
- **Without `--mlflow`** the scripts run as before: `NullTracker` does nothing and `mlflow` is not imported (checked in `tests/test_tracking.py`). Tests do not need MLflow.
- **Contents of one run** (experiment `retail-two-stage-recsys`):
  - parent run `run_covisit test` or `run_ranker test`, with tags `script` and `step`;
  - parameters: every value in `configs/*.yaml`, named `file.key` (for example `ranker.learning_rate`, `eval.candidate_n`);
  - artifacts: the config files under `configs/`, and the script output (the same Markdown tables that are printed) as `output.md`;
  - the parent run has no metrics. Metrics are in the child runs, one per model (tag `model`, for example E05, E07-first, E08), per segment. In the MLflow UI, open the parent run and then its child runs, or compare child runs in the experiment's run list. Metric names are `metric/segment`, because MLflow does not accept `@` or parentheses: `recall_at_10/all`, `ndcg_at_10/with_history`, `map_at_10/all_without_heavy_D3`, `no_recommendation/new`, `buyers/returning`; run_covisit also logs `recall_at_200/<segment>` (candidate recall). Runs logged before the segment names were translated (2026-12-18) use the old Indonesian names, for example `recall_at_10/dengan_history`;
  - in `run_ranker.py test`, the E08 child run stores the booster as the artifact `model/e08_booster.txt` (LightGBM text format). On disk: `mlruns/artifacts/<experiment id>/<E08 run id>/artifacts/model/e08_booster.txt`. It is identical to `data/models/e08_lgbm.txt`, which the API loads (checked by the project owner with `cmp`, 2026-12-18).
- **Server:** `mlflow server` with a SQLite backend `mlruns/mlflow.db` and artifacts in `mlruns/artifacts/` (proxied by the server, so the client only needs the server URL). The port is bound to `127.0.0.1:5000` only, because the server has no login. The container runs as the host user (`${UID:-1000}:${GID:-1000}`) so that files in `mlruns/` are not owned by root. The image `retail-recsys-mlflow:3.18.2` is 1.3 GB (full `mlflow` package); the API does not use it.
- **Server URL for the client:** `MLFLOW_TRACKING_URI`, default `http://127.0.0.1:5000`. MLflow's own run-URL printing is turned off (`MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT=1`) so that `output.md` matches the output without `--mlflow`; the script prints one line `MLflow run: <url>` at the end.

```bash
pip install -r requirements-mlflow.txt                  # once; mlflow-skinny client in the venv
mkdir -p mlruns                                          # before the first start, so it is owned by the user, not root
docker compose --profile mlflow up -d --build mlflow     # server; UI at http://localhost:5000
python scripts/run_covisit.py test --mlflow              # E05 to E07 (about 1.5 minutes)
python scripts/run_ranker.py test --mlflow               # E07-first and E08, booster as an artifact (about 10 minutes)
docker compose --profile mlflow down
```
