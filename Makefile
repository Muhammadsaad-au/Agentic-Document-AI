.PHONY: help install corpus eval report test test-fast api ui lint clean demo

PY ?= python

help:
	@echo "install  - install the package and dev extras"
	@echo "corpus   - build the reproducible synthetic corpus (seed 42)"
	@echo "eval     - run the pipeline over the corpus and write results/"
	@echo "report   - rebuild results/RESULTS.md from the cached run"
	@echo "test     - full test suite"
	@echo "test-fast- skip tests that load OCR models"
	@echo "api      - serve the FastAPI app on :8000"
	@echo "ui       - launch the Streamlit demo"
	@echo "demo     - corpus + eval + report, end to end"

install:
	$(PY) -m pip install -e ".[demo,dev]"

corpus:
	$(PY) -m docai.data.build_corpus --seed 42

eval:
	$(PY) -m eval.harness run

report:
	$(PY) -m eval.harness report

sweep:
	$(PY) -m eval.harness sweep

test:
	$(PY) -m pytest -q

test-fast:
	$(PY) -m pytest -q -m "not slow"

api:
	$(PY) -m uvicorn api.main:app --reload --port 8000

ui:
	$(PY) -m streamlit run ui/app.py

lint:
	$(PY) -m ruff check docai eval api tests

demo: corpus eval report
	@echo "Done. See results/RESULTS.md"

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__ results/_*.jsonl results/_*.txt
