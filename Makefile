PY ?= python

.PHONY: data check test

data:   ## unduh atau ekstrak RetailRocket ke data/raw
	$(PY) scripts/download_data.py

check:  ## ringkasan data + split temporal -> docs/data-check.md
	$(PY) scripts/check_data.py

test:
	$(PY) -m pytest -q
