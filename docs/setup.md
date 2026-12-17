# Environment record

Every change to the development environment for this project is written here.

| Date | Change | Why |
|---|---|---|
| 2026-12-14 | Created venv `~/venvs/ecomrec` (Python 3.12, WSL Ubuntu 24.04). `~/venvs/ai` untouched. | Pinned dependencies for this project only |
| 2026-12-14 | `pip install -r requirements-dev.txt -e .` (numpy 2.5.5, pandas 3.1.2, pytest 9.2.0) | Week 1: data loading and checks |
| 2026-12-17 | `pip install matplotlib==3.11.2 ipykernel==7.4.0` (dipin di `requirements-notebook.txt`); numpy, pandas, pytest tidak berubah. Kernel `ecomrec` didaftarkan dengan `--sys-prefix` (di dalam venv, bukan di `~/.local`). | Minggu 2: `notebooks/01_eda.ipynb` butuh plot dan kernel Jupyter |
| 2026-12-17 | `pip install lightgbm==4.6.0 scipy==1.18.1` (dipin di `requirements.txt`); numpy, pandas tidak berubah. Versi 4.6.0 dipilih karena lightgbm 4.7.0 wajib menarik paket ketiga (`narwhals`), sedangkan 4.6.0 hanya butuh numpy dan scipy (dicek dengan `pip install --dry-run`). | Ranker E08: LightGBM LambdaRank (keputusan R3-b, `DESIGN.md`, Rancangan ranker) |
| 2026-12-17 | `pip install fastapi==0.168.1 uvicorn==0.58.0` (dipin di `requirements.txt`) dan `httpx2==2.18.1` (dipin di `requirements-dev.txt`, hanya untuk tes). Paket ikutan: starlette 1.10.0, pydantic 2.14.4, pydantic_core 2.50.5, anyio 4.16.0, annotated-doc 0.0.7, annotated-types 0.8.0, typing-inspection 0.4.5, opentelemetry-api 1.46.2 (fastapi); click 8.5.1, h11 0.16.0 (uvicorn); httpcore2 2.18.1, truststore 0.10.5, idna 3.22 (httpx2). numpy, pandas, lightgbm, scipy tidak berubah. Tanpa extra `[standard]`. Semua versi fastapi yang dicek (0.160.0 sampai 0.168.1) wajib menarik `opentelemetry-api` (paket kecil, murni Python), jadi tetap dipakai versi terbaru. httpx 0.29.0 sempat dipasang lalu dicopot (bersama httpcore dan certifi) karena TestClient menandainya deprecated; penggantinya httpx2, jumlah paketnya sama (dicek dengan `pip install --dry-run` dan `pip check`). httpx2 dan opentelemetry-api disetujui pemilik proyek 2026-12-17. | Langkah 1 serving: API FastAPI `/recommend` dan `/health` (`src/recsys/api/`) |
| 2026-12-17 | Docker Engine dipasang di WSL Ubuntu oleh pemilik proyek (sudo, repo apt resmi Docker, `docker.sources`): docker-ce 5:29.10.2-1~ubuntu.24.04~noble, docker-ce-cli 5:29.10.2-1~ubuntu.24.04~noble, docker-ce-rootless-extras 5:29.10.2-1~ubuntu.24.04~noble, containerd.io 2.4.3-1~ubuntu.24.04~noble, docker-compose-plugin 5.8.1-1~ubuntu.24.04~noble; buildx dari paket docker-buildx-plugin. `docker info`: Ubuntu 24.04.5 LTS, server 29.10.2. Sisa integrasi Docker Desktop masih ada (lihat bagian Docker Engine di bawah): CLI masih memuat plugin compose v5.7.0 dan buildx milik Docker Desktop. | Keputusan 2026-12-17: Docker Engine di dalam WSL, bukan Docker Desktop, supaya Windows dan Linux terpisah |

Notes:
- No GPU needed for this project (CPU is enough for item-kNN, ALS/BPR and LightGBM at this data size).
- Nothing is installed or changed on the Windows side.
- Notebook dijalankan dengan Jupyter dari `~/venvs/ai` (sudah ada) memakai kernel `ecomrec`, jadi Jupyter tidak dipasang ulang di `ecomrec`:
  `JUPYTER_PATH=~/venvs/ecomrec/share/jupyter ~/venvs/ai/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ecomrec notebooks/01_eda.ipynb`
  (VS Code cukup memilih interpreter `~/venvs/ecomrec/bin/python`.)
- MLflow belum dipasang (keputusan 2026-12-17); dipasang nanti saat eksperimen mulai banyak, dan pemasangannya dicatat di tabel di atas.

## Docker Engine di WSL Ubuntu (keputusan 2026-12-17, dipasang 2026-12-17)

Keputusan pemilik proyek 2026-12-17: pakai **Docker Engine di dalam WSL Ubuntu**, bukan integrasi WSL Docker Desktop, supaya Windows dan Linux tetap terpisah. Pemasangan dijalankan sendiri oleh pemilik proyek (butuh sudo); tabel di atas diisi sesudah selesai, dengan versi yang terpasang.

**Keadaan sebelum pemasangan (dicek 2026-12-17, hanya baca):**
- `docker` 29.9.3 dan Compose v5.7.0 di WSL berasal dari integrasi Docker Desktop: `/usr/bin/docker` dan `/usr/bin/docker-compose` adalah symlink ke `/mnt/wsl/docker-desktop/cli-tools/...`, dan `/usr/bin/docker-credential-desktop.exe` ke `/Docker/host/bin/`. `docker info` melaporkan "Docker Desktop".
- Tidak ada paket apt docker, containerd, runc, atau podman di Ubuntu (`dpkg -l`). Tidak ada repo Docker di `/etc/apt/sources.list.d/`.
- `/etc/wsl.conf` sudah berisi `systemd=true`; PID 1 = systemd.
- Grup `docker` sudah ada (gid 1001) dan user `faisaaditya` sudah anggotanya.
- `~/.docker/config.json` berisi `"credsStore": "desktop.exe"` (helper Docker Desktop), dan ada context `desktop-linux`. Keduanya harus dibereskan, karena tanpa Docker Desktop helper itu tidak ada dan `docker pull` akan gagal.

**Langkah** (sumber: docs.docker.com/engine/install/ubuntu dan /linux-postinstall, dibaca 2026-12-17; Ubuntu 24.04 Noble didukung):

1. Windows, Docker Desktop: Settings > Resources > WSL integration: matikan untuk Ubuntu, Apply & restart. (Docker Desktop sendiri tidak dicopot.)
2. PowerShell di Windows: `wsl --shutdown`, lalu buka Ubuntu lagi.
3. Ubuntu: pastikan symlink Desktop sudah hilang (`ls -l /usr/bin/docker*`); bila masih ada, hapus symlink itu saja.
4. Bereskan `~/.docker`: simpan cadangan `config.json`, hapus baris `credsStore`, pakai context `default`.
5. Pasang dari repo apt resmi Docker: `docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin`.
6. Grup `docker`: sudah ada dan user sudah anggota; `usermod` tetap aman dijalankan. Buka terminal baru (atau `newgrp docker`).
7. Cek: `docker run hello-world`, `docker compose version`, `docker info` (OperatingSystem harus Ubuntu, bukan Docker Desktop).

Perintah lengkap ada di laporan sesi 2026-12-17 dan diulang di sini:

```bash
# 3. symlink sisa Docker Desktop (hanya bila masih ada sesudah langkah 1-2)
ls -l /usr/bin/docker /usr/bin/docker-compose /usr/bin/docker-credential-desktop.exe
sudo rm -f /usr/bin/docker /usr/bin/docker-compose /usr/bin/docker-credential-desktop.exe   # hanya bila masih symlink ke /mnt/wsl/docker-desktop atau /Docker/host

# 4. ~/.docker
cp ~/.docker/config.json ~/.docker/config.json.desktop-backup
python3 -c "import json,pathlib; p=pathlib.Path.home()/'.docker/config.json'; c=json.loads(p.read_text()); c.pop('credsStore',None); p.write_text(json.dumps(c, indent=2)+'\n')"

# 5. repo apt resmi Docker + paket
sudo apt update
sudo apt install ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
sudo tee /etc/apt/sources.list.d/docker.sources <<EOF2
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF2
sudo apt update
sudo apt install docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker.service containerd.service

# 6. grup docker (sudah ada; perintah ini aman diulang)
sudo usermod -aG docker $USER
newgrp docker

# 7. cek
docker context use default
docker run hello-world
docker compose version
docker info --format '{{.OperatingSystem}} | {{.ServerVersion}}'
dpkg -l | grep -E 'docker-ce|containerd.io|docker-compose-plugin' | awk '{print $2, $3}'   # versi untuk tabel di atas
```

**Sesudah pemasangan (dicek 2026-12-17, hanya baca): sisa Docker Desktop**

- **Daemon dan CLI sudah benar.** `docker info` melaporkan "Ubuntu 24.04.5 LTS | 29.10.2". `/usr/bin/docker` adalah file biasa dari paket `docker-ce-cli`.
- **Plugin CLI masih milik Docker Desktop.** `docker compose version` memberi v5.7.0, padahal paket `docker-compose-plugin` 5.8.1. Penyebabnya: `/usr/local/lib/docker/cli-plugins/` berisi 15 symlink ke `/mnt/wsl/docker-desktop/cli-tools/...`, antara lain compose v5.7.0, buildx v0.38.1, desktop, ai, mcp, model, scout, dan lainnya. Docker CLI mencari plugin di direktori itu lebih dulu daripada `/usr/libexec/docker/cli-plugins/`, tempat plugin dari paket apt. Symlink itu bertanggal 2026-12-17 22:54, sesudah WSL menyala lagi.
- **Integrasi Docker Desktop tampaknya masih aktif untuk Ubuntu.** `/Docker/host` masih di-mount dari folder Docker Desktop di Windows dan ada di PATH (`/Docker/host/bin`), dan `/mnt/wsl/docker-desktop/cli-tools` masih di-mount. Selama integrasi aktif, Docker Desktop bisa membuat ulang symlink itu, bahkan menimpa `/usr/bin/docker`, setiap kali WSL menyala.
- **`~/.docker` masih terhubung ke Windows.** `~/.docker/contexts` dan `~/.docker/features.json` adalah symlink ke `/mnt/c/Users/ASUS/.docker/...`. Context `desktop-linux` (npipe Windows) masih terlihat; context aktif sudah `default`.
- `~/.docker/config.json` sudah `{}`; cadangannya ada di `config.json.desktop-backup`.

**Perbaikan (dijalankan pemilik proyek):**

```bash
# A. Windows, Docker Desktop: Settings > Resources > WSL integration. Pastikan Ubuntu MATI
#    (juga "Enable integration with my default WSL distro" bila Ubuntu distro default), Apply & restart.
# B. PowerShell: wsl --shutdown   lalu buka Ubuntu lagi, dan cek integrasi sudah tidak aktif:
mount | grep -E ' /Docker/host | /mnt/wsl/docker-desktop/cli-tools '   # harus kosong
echo "$PATH" | tr ':' '\n' | grep -i docker                            # harus kosong (buka terminal baru)

# C. Hapus symlink plugin Docker Desktop (hanya yang menunjuk ke /mnt/wsl/docker-desktop)
find /usr/local/lib/docker/cli-plugins -maxdepth 1 -type l -lname '/mnt/wsl/docker-desktop/*' -print
sudo find /usr/local/lib/docker/cli-plugins -maxdepth 1 -type l -lname '/mnt/wsl/docker-desktop/*' -delete
sudo rmdir /usr/local/lib/docker/cli-plugins /usr/local/lib/docker 2>/dev/null || true

# D. Lepaskan ~/.docker dari folder Windows (context dan features jadi lokal di Linux)
rm ~/.docker/contexts ~/.docker/features.json    # hanya menghapus symlink, folder Windows tidak tersentuh

# E. Cek
docker compose version            # harus v5.8.1 (paket docker-compose-plugin)
docker buildx version             # dari paket docker-buildx-plugin
docker info --format '{{range .ClientInfo.Plugins}}{{.Name}} {{.Version}} {{.Path}}{{"\n"}}{{end}}'   # semua di /usr/libexec/docker/cli-plugins
docker context ls                 # hanya default
ls -l /usr/bin/docker             # file biasa, bukan symlink
docker run --rm hello-world
```

Bila sesudah langkah A dan B `/Docker/host` masih di-mount, integrasi belum mati: cek lagi pengaturan Docker Desktop sebelum langkah C, karena symlink-nya akan dibuat ulang.

**Keadaan akhir (2026-12-17, sesudah perbaikan A sampai E oleh pemilik proyek):**

- Integrasi WSL Docker Desktop untuk Ubuntu mati: `/Docker/host` tidak lagi di-mount. Symlink plugin di `/usr/local/lib/docker/cli-plugins/` sudah hilang sendiri sesudah integrasi dimatikan dan WSL di-restart (`find` tidak menemukan apa pun). Symlink `~/.docker/contexts` dan `~/.docker/features.json` ke Windows sudah dihapus.
- `docker compose version` memberi v5.8.1, dan `docker buildx version` memberi v0.39.1. Keduanya dari paket apt di `/usr/libexec/docker/cli-plugins/`.
- `docker context ls` hanya berisi `default` (`unix:///var/run/docker.sock`). `/usr/bin/docker` file biasa dari `docker-ce-cli`. `docker run --rm hello-world` berhasil tanpa sudo (grup `docker`).
- Yang masih ada selama Docker Desktop berjalan di Windows: mount `/mnt/wsl/docker-desktop/cli-tools` (dibagi ke semua distro WSL), dan folder `bin` Docker Desktop di Windows di PATH lewat interop WSL. Ini tidak dipakai, karena `/usr/bin/docker` lebih dulu di PATH.

## Docker Compose untuk API (langkah 2 serving, 2026-12-17)

File: `Dockerfile`, `.dockerignore`, `docker-compose.yml`. Tidak ada dependensi Python baru.

- **Image `retail-recsys-api`:**
  - basis `python:3.12-slim` (Python 3.12.16), ditambah paket sistem `libgomp1` (dibutuhkan wheel lightgbm);
  - hanya `requirements.txt` yang dipasang (numpy, pandas, lightgbm, scipy, fastapi, uvicorn), tanpa dependensi dev;
  - isi image hanya `configs/` dan `src/`, dengan `PYTHONPATH=/app/src`;
  - berjalan sebagai user non-root `app` (uid 10001);
  - ukuran 622 MB, build pertama 71 s (termasuk menarik image basis).
- **Volume read-only, tidak masuk image:**
  - `./data/raw` -> `/app/data/raw` (CSV RetailRocket);
  - `./data/models` -> `/app/data/models` (`e08_lgbm.txt`; tanpa file ini `rerank=true` dijawab 503).
- **Healthcheck:** `GET /health` lewat `python -c urllib` (image slim tidak punya curl); interval 10 s, `start_period` 60 s.
- **Diukur 2026-12-17:**
  - startup sampai `/health` menjawab: 21 s;
  - memori container 1,22 GiB sesudah startup, 2,17 GiB sesudah load test menurut `docker stats`. Angka itu termasuk page cache CSV yang aktif. RSS proses tetap sekitar 1,4 GB dan datar, jadi tidak ada kebocoran (`latency.md`, Diagnosis). Tanpa batas memori.
  - Keputusan 2026-12-17 (M1): memori diukur sebagai RSS proses (`VmRSS`, atau `anon` cgroup), bukan `docker stats`. Perintahnya ada di `latency.md`, "Cara mengukur memori".
- **Diperiksa:**
  - jawaban container identik dengan API di luar container untuk 206 pasangan request: 103 visitor, dengan dan tanpa `rerank=true`, termasuk visitor tidak dikenal;
  - `/app/data/raw` memang read-only di dalam container.

```bash
docker compose up -d --build        # build image lalu jalankan; tunggu status (healthy)
docker compose ps                   # STATUS: Up ... (healthy)
curl localhost:8000/health
curl "localhost:8000/recommend?visitorid=2656&k=5&rerank=true"
docker compose logs -f api
docker compose down
```
