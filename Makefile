.PHONY: up up-lmcache down down-lmcache logs logs-lmcache test lint benchmark validate

up:
	docker compose up -d --build

up-lmcache:
	docker compose -f docker-compose.yml -f docker-compose.lmcache.yml up -d --build

down:
	docker compose down

down-lmcache:
	docker compose -f docker-compose.yml -f docker-compose.lmcache.yml down

logs:
	docker compose logs -f gateway vllm

logs-lmcache:
	docker compose -f docker-compose.yml -f docker-compose.lmcache.yml logs -f gateway vllm lmcache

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
	docker compose -f docker-compose.yml -f docker-compose.lmcache.yml config --quiet
	python -m json.tool monitoring/grafana/dashboards/inferstack.json >/dev/null
