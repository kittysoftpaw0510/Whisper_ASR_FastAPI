.PHONY: install install-gpu format lint test clean help

PYTHON := python
UV := uv

help:
	@echo "Available commands:"
	@echo "  make install      Install package and dependencies"
	@echo "  make install-gpu  Install package with GPU support"
	@echo "  make format      Format code with black and isort"
	@echo "  make lint        Run linting (ruff, mypy)"
	@echo "  make test        Run tests with pytest"
	@echo "  make clean       Remove build artifacts"
	@echo "  make all         Run format, lint, and test"

install:
	$(UV) pip install -e ".[dev,test]"

install-gpu:
	$(UV) pip install -e ".[dev,test,gpu]"

format:
	$(UV) pip install black isort
	black .
	isort .

lint:
	$(UV) pip install ruff mypy
	ruff check .
	mypy app/

test:
	$(UV) pip install pytest pytest-asyncio pytest-cov
	pytest

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf .coverage
	rm -rf .mypy_cache/
	rm -rf .ruff_cache/
	find . -type d -name __pycache__ -exec rm -rf {} +

all: format lint test
