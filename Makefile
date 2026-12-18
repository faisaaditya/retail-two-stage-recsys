PY ?= python

.PHONY: data check test

data:   ## download or extract RetailRocket into data/raw
	$(PY) scripts/download_data.py

check:  ## data summary + temporal split -> docs/data-check.md
	$(PY) scripts/check_data.py

test:
	$(PY) -m pytest -q
