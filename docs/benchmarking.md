# Benchmark methodology

No hardware result is committed until it has been measured on the target workstation. This avoids presenting laptop or synthetic numbers as A5000 performance.

## Reproducible run

Warm the model, then sweep concurrency while keeping model, prompt, output cap, vLLM version, dtype, context limit, and GPU clocks unchanged:

```bash
./scripts/smoke_test.sh
mkdir -p benchmarks/results
for c in 1 2 4 8 16 32; do
  python benchmarks/load_test.py \
    --url http://localhost:8080 --model default \
    --requests 200 --concurrency "$c" --max-tokens 256 \
    --output "benchmarks/results/qwen7b-c${c}.json"
done
```

Install the benchmark extra first with `pip install -e '.[benchmark]'`. Run at least three trials per point and report the median. Do not benchmark across the public internet.

## What is measured

- Request throughput and output-token throughput.
- End-to-end p50/p95/p99 latency.
- Streaming time to first non-empty token (TTFT).
- GPU utilization and framebuffer memory from the Grafana dashboard.
- vLLM KV-cache occupancy, running requests, and waiting requests.

The load tool requests streaming usage data so output throughput uses server token counts. If a model server does not return usage in its final stream event, token throughput will show zero rather than estimating tokens inaccurately.

## Results template

| Model / dtype | Layout | Input / output | Concurrency | req/s | output tok/s | p50 TTFT | p95 latency | peak GPU memory |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| _measure me_ | TP=2 | _tokens_ | 1 | — | — | — | — | — |

Capture `docker compose images`, `nvidia-smi`, the exact command, and result JSON with every published table. KV-cache **occupancy** is available across vLLM releases; prefix-cache hit-rate metric names are version-dependent and must be verified from the live `/metrics` endpoint before claiming that measure.

