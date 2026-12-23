.PHONY: install dev test lint format samples run cli docker-build docker-run docker-smoke clean

install:        ## install runtime + dev dependencies
	uv sync

dev:            ## run the API with auto-reload on http://127.0.0.1:8000
	uv run uvicorn multi_agents.api:app --reload

run: dev

test:           ## run the test suite (LLM is mocked / offline)
	uv run pytest

lint:           ## lint + format check
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

samples:        ## regenerate the sample datasets
	uv run python scripts/make_samples.py

cli:            ## analyse a sample from the command line
	uv run multi-agents analyze samples/housing.csv -q "What drives price?" -o reports/housing.html

docker-build:
	docker build -t multi-agents:latest .

docker-run:
	docker run --rm --cpus=2 -p 8000:8000 --env-file .env multi-agents:latest

docker-smoke:   ## build, start, hit /health and a sample analysis, then stop
	./scripts/docker_smoke.sh

clean:
	rm -rf .pytest_cache .ruff_cache reports
