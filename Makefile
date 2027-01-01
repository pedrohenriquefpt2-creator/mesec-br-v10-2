PYTHON ?= python3
VENV ?= .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.PHONY: setup test run run-core hashes clean-output

setup:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements-lock.txt

test:
	$(PY) -m pytest -q

run:
	$(PY) mesec_br.py --extensions
	$(PY) robustez.py
	$(PY) inferencia_final.py

run-core:
	$(PY) mesec_br.py

hashes:
	sha256sum data/*.csv output/results_corrigido.json output/results_extensoes.json output/results_robustez.json output/results_inferencia_final.json

clean-output:
	rm -f output/results_corrigido.json output/results_extensoes.json
