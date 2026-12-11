.PHONY: setup setup-backend setup-frontend fetch-data train train-profiles train-supervised train-rl test lint build dev-backend dev-frontend serve

setup: setup-backend setup-frontend
setup-backend:
	uv sync --locked
setup-frontend:
	cd frontend && npm ci
fetch-data:
	uv run --locked python -m scripts.fetch_data
train:
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked python -m scripts.train_pipeline --stage all
train-profiles:
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked python -m scripts.train_pipeline --stage profiles
train-supervised:
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked python -m scripts.train_pipeline --stage supervised
train-rl:
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked python -m scripts.train_pipeline --stage rl
test:
	uv run --locked pytest -q
lint:
	uv run --locked ruff check microgrid backend scripts tests
build:
	cd frontend && npm run build
dev-backend:
	uv run --locked uvicorn backend.main:app --host 127.0.0.1 --port 8002 --reload
dev-frontend:
	cd frontend && npm run dev
serve: dev-backend
