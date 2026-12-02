.PHONY: setup setup-backend setup-frontend dev-backend dev-frontend test lint pipeline

setup: setup-backend setup-frontend

setup-backend:
	uv sync --extra dev

setup-frontend:
	cd frontend && pnpm install

dev-backend:
	uv run uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000

dev-frontend:
	cd frontend && pnpm dev

test:
	uv run pytest -v

lint:
	uv run ruff check quant backend scripts tests

pipeline:
	uv run python scripts/fetch_data.py
	uv run python scripts/build_factors.py
	uv run python scripts/train_pipeline.py
