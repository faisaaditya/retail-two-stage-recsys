# API /recommend (serving step 2, 2026-12-17; docs/setup.md, "Docker Compose").
# The image holds only code, configs and runtime dependencies (requirements.txt, no dev dependencies).
# The RetailRocket data and the E08 model are not in the image; docker-compose.yml mounts them read-only.
FROM python:3.12-slim

# libgomp1: the OpenMP library the lightgbm wheel needs (missing from the slim image).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY configs/ configs/
COPY src/ src/

# recsys.config.ROOT = /app, so configs are read from /app/configs and data from /app/data (volume).
ENV PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8000
CMD ["uvicorn", "recsys.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
