PY ?= python
VENV ?= .venv
BIN := $(VENV)/bin
ifeq ($(OS),Windows_NT)
BIN := $(VENV)/Scripts
endif

.PHONY: help install data demo pipeline chronos serve test deploy docker clean

help:
	@echo "make install    create .venv and install pipeline dependencies"
	@echo "make data       fetch the public Ausgrid dataset from its download link"
	@echo "make demo       run the stand-in backend and rebuild the dashboard"
	@echo "make serve      API + dashboard on http://localhost:8000"
	@echo "make test       run the test suite"
	@echo "make deploy     deploy to Vercel (needs npx vercel login first)"
	@echo "make docker     build and run the container on port 8000"

install:
	$(PY) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/python -m pip install -r requirements-pipeline.txt

data:
	$(BIN)/python -m src.fetch_public_data

demo:
	$(BIN)/python -m src.pipeline --backend standin

pipeline:
	$(BIN)/python -m src.pipeline --backend chronos --model $(MODEL)

serve:
	$(BIN)/python -m uvicorn api.index:app --reload --port 8000

test:
	$(BIN)/python -m pytest -q

deploy:
	bash scripts/deploy_vercel.sh

docker:
	docker build -t essr-forecasting .
	docker run --rm -p 8000:8000 essr-forecasting

clean:
	rm -rf outputs/figures __pycache__ src/__pycache__ api/__pycache__ tests/__pycache__ .pytest_cache
