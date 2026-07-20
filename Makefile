.PHONY: up down logs test lint benchmark validate

up:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f gateway vllm

test:
	pytest

lint:
	ruff check .
	ruff format --check .
	mypy src

benchmark:
	python benchmarks/load_test.py --url http://localhost:8080 --model default

validate:
	docker compose config --quiet
	python -m json.tool monitoring/grafana/dashboards/inferstack.json >/dev/null

