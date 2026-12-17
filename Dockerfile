# API /recommend (langkah 2 serving, 2026-12-17; docs/setup.md, "Docker Compose").
# Image hanya berisi kode, config, dan dependensi runtime (requirements.txt, tanpa dependensi dev).
# Data RetailRocket dan model E08 tidak dimasukkan ke image; di-mount read-only oleh docker-compose.yml.
FROM python:3.12-slim

# libgomp1: pustaka OpenMP yang dibutuhkan wheel lightgbm (tidak ada di image slim).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY configs/ configs/
COPY src/ src/

# recsys.config.ROOT = /app, jadi config dibaca dari /app/configs dan data dari /app/data (volume).
ENV PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8000
CMD ["uvicorn", "recsys.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
