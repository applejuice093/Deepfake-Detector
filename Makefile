PYTHON ?= python3

.PHONY: help install install-dev install-test run test docker-build docker-run clean

help:
	@echo "make install       runtime deps (torch + transformers)"
	@echo "make install-test  lightweight test deps only (no torch)"
	@echo "make install-dev   runtime + test deps"
	@echo "make run           start the dev server on http://localhost:8000"
	@echo "make test          run the test suite (model is stubbed)"
	@echo "make docker-build  build the Docker image"
	@echo "make docker-run    run the image on port 8000"
	@echo "make clean         remove Python/pytest caches"

install:
	$(PYTHON) -m pip install -r requirements.txt

install-dev:
	$(PYTHON) -m pip install -r requirements-dev.txt

# Test dependencies only (no torch/transformers download).
install-test:
	$(PYTHON) -m pip install -r requirements-test.txt

run:
	$(PYTHON) -m uvicorn main:app --reload --port 8000

test:
	$(PYTHON) -m pytest -q

docker-build:
	docker build -t deepfake-detector .

docker-run:
	docker run --rm -p 8000:8000 deepfake-detector

clean:
	rm -rf .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
