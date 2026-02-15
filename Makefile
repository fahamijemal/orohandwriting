.PHONY: install dev test lint format train evaluate infer api frontend docker clean help

PYTHON := python3
PIP := pip

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install project dependencies
	$(PIP) install -e .

dev: ## Install with development dependencies
	$(PIP) install -e ".[dev,export,lm]"

test: ## Run unit tests
	$(PYTHON) -m pytest tests/ -v --tb=short

lint: ## Run linter
	ruff check src/ scripts/ tests/

format: ## Format code
	ruff format src/ scripts/ tests/

train: ## Train model (pass CONFIG=configs/crnn.yaml or CONFIG=configs/trocr.yaml)
	$(PYTHON) scripts/train.py --config $(CONFIG)

evaluate: ## Evaluate model (pass CONFIG= and CHECKPOINT=)
	$(PYTHON) scripts/evaluate.py --config $(CONFIG) --checkpoint $(CHECKPOINT)

infer: ## Run inference on an image (pass IMAGE= and CHECKPOINT=)
	$(PYTHON) scripts/infer.py --image $(IMAGE) --checkpoint $(CHECKPOINT)

synthetic: ## Generate synthetic training data
	$(PYTHON) scripts/generate_synthetic.py --config configs/default.yaml

dataset: ## Prepare dataset splits
	$(PYTHON) scripts/prepare_dataset.py --config configs/default.yaml

export: ## Export model to ONNX (pass CHECKPOINT= and OUTPUT=)
	$(PYTHON) scripts/export_model.py --checkpoint $(CHECKPOINT) --output $(OUTPUT)

api: ## Start the FastAPI server
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

frontend-install: ## Install frontend dependencies
	cd frontend && npm install

frontend: ## Start frontend dev server
	cd frontend && npm run dev

docker: ## Build and run with Docker Compose
	docker compose up --build

docker-down: ## Stop Docker Compose services
	docker compose down

clean: ## Remove build artifacts and caches
	rm -rf build/ dist/ *.egg-info/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache/ .mypy_cache/ .ruff_cache/
