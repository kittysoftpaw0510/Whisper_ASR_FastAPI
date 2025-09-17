.PHONY: help install install-dev install-gpu install-training install-all
.PHONY: run run-dev run-docker prepare
.PHONY: test test-api lint format check
.PHONY: docker-build docker-up docker-down docker-logs
.PHONY: db-init db-reset models-download dataset-download
.PHONY: train evaluate clean

# Default target
help: ## Show this help message
    @echo "Shobdo.ai Development Commands"
    @echo "=============================="
    @awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make \033[36m<target>\033[0m\n"} /^[a-zA-Z_-]+:.*?##/ { printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2 } /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) } ' $(MAKEFILE_LIST)

##@ Installation
install: ## Install basic dependencies
    pip install -e .

install-dev: ## Install with development dependencies
    pip install -e ".[dev,test]"

install-gpu: ## Install with GPU dependencies
    pip install -e ".[gpu]"

install-training: ## Install with training dependencies
    pip install -e ".[training]"

install-all: ## Install all dependencies
    pip install -e ".[gpu,training,test,dev]"

##@ Development
run: ## Run the FastAPI server
    uvicorn app.main:app --host 0.0.0.0 --port 3751

run-dev: ## Run the FastAPI server with reload
    uvicorn app.main:app --host 0.0.0.0 --port 3751 --reload

run-cli: ## Run using CLI command
    shobdo-cli

prepare: ## Download models, datasets, and initialize database
    python -m app.prepare

##@ Docker
docker-build: ## Build Docker image
    docker compose build

docker-up: ## Start services with Docker Compose
    docker compose up -d

docker-down: ## Stop Docker services
    docker compose down

docker-logs: ## View Docker logs
    docker compose logs -f

docker-restart: ## Restart Docker services
    docker compose restart

##@ Database
db-init: ## Initialize database
    python -c "from app.utils.database.database_init import init_db; init_db()"

db-reset: ## Reset database (WARNING: destroys data)
    @echo "WARNING: This will destroy all data. Press Ctrl+C to cancel."
    @sleep 5
    python -c "from app.utils.database.database_init import reset_db; reset_db()"

##@ Models & Data
models-download: ## Download Whisper models
    python -c "from app.utils.model.model_download import ensure_download_models; ensure_download_models(['medium', 'large-v2'])"

models-download-hf: ## Download models from Hugging Face
    USE_HUGGINGFACE=true python -c "from app.utils.model.model_download_huggingface import ensure_download_models; ensure_download_models(['medium', 'large-v2'])"

dataset-download: ## Download datasets
    python -c "from app.utils.dataset.dataset_download import ensure_download_dataset; ensure_download_dataset()"

##@ Training & Evaluation
train: ## Start model training
    python -m app.training.retrain

train-medium: ## Train medium model
    python -c "from app.training.retrain import main; import sys; sys.argv=['retrain.py', '--model', 'medium']; main()"

train-large: ## Train large-v2 model
    python -c "from app.training.retrain import main; import sys; sys.argv=['retrain.py', '--model', 'large-v2']; main()"

evaluate: ## Run model evaluation
    python -m app.evaluate

##@ Testing & Quality
test: ## Run all tests
    python -m pytest test/ -v

test-unit: ## Run unit tests only
    python -m pytest test/unit/ -v

test-integration: ## Run integration tests only
    python -m pytest test/integration/ -v

test-load: ## Run load tests
    python -m pytest test/load/ -v

test-evaluation: ## Run evaluation tests
    python -m pytest test/evaluation/ -v

test-clients: ## Test all client implementations
    python test/clients/sync_client.py
    python test/clients/async_client.py

test-scripts: ## Run shell script tests
    bash test/scripts/run_all_tests.sh

test-examples: ## Test all examples
    python examples/python/basic_client.py
    bash examples/shell/basic_test.sh

test-coverage: ## Run tests with coverage report
    python -m pytest test/ --cov=app --cov-report=html --cov-report=term

test-all: test test-clients test-examples ## Run comprehensive test suite

lint: ## Run linting
    flake8 app/ --max-line-length=88 --extend-ignore=E203,W503
    mypy app/ --ignore-missing-imports

format: ## Format code
    black app/ test/
    isort app/ test/

check: format lint ## Run all code quality checks

##@ VLLM Servers
vllm-medium: ## Start vLLM server for medium model
    CUDA_VISIBLE_DEVICES=0 vllm serve tmp/models/whisper-medium --port 8001 --tensor-parallel-size 1

vllm-large: ## Start vLLM server for large-v2 model
    CUDA_VISIBLE_DEVICES=1 vllm serve tmp/models/whisper-large-v2 --port 8002 --tensor-parallel-size 1

vllm-all: ## Start all vLLM servers in background
    nohup env CUDA_VISIBLE_DEVICES=0 vllm serve tmp/models/whisper-medium --port 8001 --tensor-parallel-size 1 > vllm_medium.log 2>&1 &
    nohup env CUDA_VISIBLE_DEVICES=1 vllm serve tmp/models/whisper-large-v2 --port 8002 --tensor-parallel-size 1 > vllm_large_v2.log 2>&1 &

##@ Deployment
deploy-vast: ## Deploy on Vast.ai (run vast_install.sh)
    chmod +x vast_install.sh && ./vast_install.sh

setup-env: ## Setup environment file
    cp .env.example .env
    @echo "Please edit .env with your configuration"

##@ Utilities
clean: ## Clean temporary files
    find . -type f -name "*.pyc" -delete
    find . -type d -name "__pycache__" -delete
    find . -type d -name "*.egg-info" -exec rm -rf {} +
    rm -rf build/ dist/ .pytest_cache/ .mypy_cache/

logs: ## View application logs
    tail -f uvicorn.log vllm_*.log evaluate.log 2>/dev/null || echo "No log files found"

status: ## Check service status
    @echo "Checking API status..."
    @curl -s http://localhost:3751/whisper/status || echo "API not running"
    @echo "\nChecking vLLM servers..."
    @curl -s http://localhost:8001/health || echo "vLLM medium not running"
    @curl -s http://localhost:8002/health || echo "vLLM large-v2 not running"

##@ Quick Start
quickstart: install-all setup-env prepare docker-up ## Complete setup for new users
    @echo "🎉 Shobdo.ai is ready!"
    @echo "API running at: http://localhost:3751"
    @echo "Check status with: make status"
