PY ?= python

.PHONY: data check test lint

data:   ## download or extract RetailRocket into data/raw
	$(PY) scripts/download_data.py

check:  ## data summary + time split -> docs/data-check.md
	$(PY) scripts/check_data.py

lint:   ## ruff, config in pyproject.toml
	$(PY) -m ruff check .

test:
	$(PY) -m pytest -q
