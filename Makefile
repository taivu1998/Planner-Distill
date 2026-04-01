.PHONY: install install-gpu gen-data train infer evaluate demo clean all venv

# Use virtual environment if it exists
PYTHON := $(if $(wildcard venv/bin/python),venv/bin/python,python)
PIP := $(if $(wildcard venv/bin/pip),venv/bin/pip,pip)
STREAMLIT := $(if $(wildcard venv/bin/streamlit),venv/bin/streamlit,streamlit)

venv:
	python3 -m venv venv
	$(PIP) install --upgrade pip

install: venv
	$(PIP) install -r requirements.txt

install-gpu: venv
	$(PIP) install -r requirements-gpu.txt

gen-data:
	$(PYTHON) scripts/generate_data.py --config configs/config.yaml

train:
	$(PYTHON) scripts/train.py --config configs/config.yaml

infer:
	$(PYTHON) scripts/inference.py --config configs/config.yaml --query "Design a new protein folding experiment."

evaluate:
	$(PYTHON) scripts/evaluate.py --config configs/config.yaml --num-samples 50

demo:
	$(STREAMLIT) run scripts/app.py

clean:
	rm -rf __pycache__ src/__pycache__ scripts/__pycache__
	rm -rf logs/* outputs/eval/*

all: gen-data train evaluate
