# LMCache integration

InferStack uses LMCache's **multiprocess (MP) mode** as an optional deployment. A
standalone LMCache server owns a CPU-memory L1 cache and filesystem L2 cache; vLLM
loads and stores KV chunks through `LMCacheMPConnector`.

```mermaid
flowchart LR
    C[Client] --> G[FastAPI gateway]
    G --> V[vLLM, TP=2]
    V --> G0[GPU 0 KV / compute]
    V --> G1[GPU 1 KV / compute]
    V <-->|CUDA IPC + MP protocol| L[LMCache server]
    L --> M[(CPU L1 cache)]
    L --> D[(Filesystem L2 cache)]
    L -->|/metrics| P[Prometheus]
```

MP mode is preferred over the older in-process connector because it isolates cache
memory management from inference, can be shared by future model replicas, and has a
dedicated health/metrics endpoint. LMCache is most useful for long shared prefixes:
multi-turn conversations, repeated system prompts, few-shot templates, and recurring
RAG documents. Unique short prompts may become slower because they pay transfer and
storage overhead without reuse.

## Start the LMCache deployment

The two Compose files must be combined in this order:

```bash
cp .env.example .env
docker compose -f docker-compose.yml -f docker-compose.lmcache.yml pull --ignore-buildable
docker compose -f docker-compose.yml -f docker-compose.lmcache.yml up -d --build
```

Or use:

```bash
make up-lmcache
make logs-lmcache
```

The override replaces the ordinary vLLM image with
`lmcache/vllm-openai:${LMCACHE_VERSION}`. That image bundles compatible vLLM,
PyTorch, CUDA, and LMCache builds. Do not install an arbitrary LMCache wheel into the
base vLLM image: connector APIs and binary dependencies must match.

Both images default to `v0.5.8`. The images use
CUDA 13.0 and require a compatible NVIDIA host driver. The Compose deployment
runs the LMCache services as root to retain access to existing data and model
cache volumes.

### Single-GPU deployment

Use Docker Compose v2.24.4 or later. The single-GPU configuration uses
NVIDIA GPU index 0 by default.
During a maintenance window, run:

```bash
make up-lmcache-single-gpu
make logs-lmcache-single-gpu
```

This uses the same Compose project as the dual-GPU deployment. It recreates
the affected services when switching configurations, binds both vLLM and
LMCache to the selected GPU, and sets vLLM tensor parallelism to 1. The full
model and its active GPU KV cache must fit on that card. LMCache still uses
host memory for L1 and the filesystem volume for L2.

Verify that both containers are healthy and list only the selected GPU:

```bash
docker ps -a --filter label=com.docker.compose.project=inferstack
docker exec inferstack-vllm-1 nvidia-smi -L
docker exec inferstack-lmcache-1 nvidia-smi -L
```

Look for `Registered KV cache` in LMCache logs and send an inference request
through the gateway. See **Verify reuse** below to check external cache hits.
Use `make down-lmcache-single-gpu` to stop and remove the deployment's containers
while preserving named volumes.

Check health and integration:

```bash
docker compose -f docker-compose.yml -f docker-compose.lmcache.yml ps
docker compose -f docker-compose.yml -f docker-compose.lmcache.yml logs vllm lmcache
curl --fail http://localhost:8080/health/ready
curl --fail http://localhost:9090/api/v1/targets
```

The vLLM log should identify `LMCacheMPConnector`; the LMCache target in Prometheus
should be `UP`. Metrics are created lazily, so send requests before looking for
`lmcache_mp_*` series.

## Capacity and persistence

`LMCACHE_L1_SIZE_GB` reserves host memory, not GPU memory. The default is 16 GiB.
Ensure the host has that capacity in addition to model-loading and OS memory. The L2
filesystem cache lives in the `lmcache-data` Docker volume and survives ordinary
container recreation.

```bash
docker volume inspect inferstack_lmcache-data
```

`make down-lmcache` preserves the volume. Removing it deliberately invalidates the
cache; never use `docker compose down -v` unless deleting all cached data and
Prometheus/Grafana state is intended.

## Verify reuse

Install benchmark dependencies and send a cold/warm pair with a long shared prefix:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[benchmark]'
set -a; source .env; set +a
python benchmarks/lmcache_reuse.py \
  --api-key "$PUBLIC_API_KEY" \
  --output benchmarks/results/lmcache-reuse.json
```

Then query the token-level hit rate in Prometheus:

```promql
sum(increase(lmcache_mp_lookup_hit_tokens_total[5m]))
/
clamp_min(sum(increase(lmcache_mp_lookup_requested_tokens_total[5m])), 1)
```

Compare cold and warm TTFT, but use hit counters as proof that KV states were reused.
A fair feature benchmark runs the same workload twice—base Compose and the LMCache
override—with identical model revision, image versions, prompts, concurrency, and GPU
state.

## Operational trade-offs

- LMCache expands effective KV capacity into host RAM/disk; it does not add GPU compute.
- CPU-to-GPU transfers consume PCIe bandwidth and can contend with tensor parallelism.
- The filesystem L2 tier favors capacity and persistence over latency; use NVMe.
- Cached KV derives from prompts. Treat the volume as sensitive, isolate tenants with
  cache salts when adding multi-tenancy, and define retention.
- Upgrade both LMCache images together, then run cold-cache correctness and performance
  tests.

Upstream references: [LMCache MP quick start](https://docs.lmcache.ai/mp/quickstart.html),
[MP metrics](https://docs.lmcache.ai/mp/observability/metrics.html), and
[vLLM LMCache examples](https://github.com/vllm-project/vllm/tree/main/examples/disaggregated/lmcache).

