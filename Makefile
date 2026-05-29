# mlx-porting-lab developer tasks.
# Targets wrap the verified setup, lint, test, and Studio commands.

LIGHTWEIGHT_TESTS := \
	tests/test_manifest.py \
	tests/test_key_mapping.py \
	tests/test_cli_smoke.py \
	tests/test_parity_math.py \
	tests/test_optional_personaplex_manifest.py \
	tests/test_hidream_helpers.py

.DEFAULT_GOAL := help

.PHONY: help setup install-hidream lint format test test-parity studio \
	docker-build docker-up docker-down clean

help: ## List available targets
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

setup: ## Create the virtualenv and install the package with dev extras
	uv venv
	uv pip install -e '.[dev]'

install-hidream: ## Install the optional HiDream extra (mlx-vlm, huggingface_hub, pillow)
	uv pip install -e '.[hidream]'

lint: ## Run ruff lint checks
	ruff check .

format: ## Apply ruff formatting
	ruff format .

test: ## Run the lightweight, MLX-free test set
	python -m pytest $(LIGHTWEIGHT_TESTS) -q

test-parity: ## Run the synthetic parity test (requires Apple Silicon / MLX)
	python -m pytest tests/test_synthetic_tiny_conversion.py -q

studio: ## Launch the Studio API and frontend natively
	./run-dev.sh

docker-build: ## Build the Studio container images
	docker compose build

docker-up: ## Start the Studio stack with Docker Compose
	docker compose up --build

docker-down: ## Stop and remove the Studio stack
	docker compose down

clean: ## Remove Python and Next.js build caches
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache
	rm -rf frontend/.next
