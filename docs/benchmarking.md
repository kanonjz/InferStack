# Benchmark methodology

## Reproducible run

### 1. Start the service and verify it
Start InferStack:
```
docker compose up -d
docker compose ps
```
Wait until the vllm service is healthy, then load the local environment values and run the smoke test:
```bash
set -a
source .env
set +a
./scripts/smoke_test.sh
```
The smoke test must complete successfully before benchmarking. It also warms the model, but I recommend sending several additional requests if the service has only just started.
Inspect the logs for model initialization errors, dtype, context size, and GPU allocation:
```bash
docker compose logs vllm
```
Pay particular attention to the resolved dtype. The Compose configuration does not explicitly pass --dtype, so vLLM selects it automatically. Do not guess float16 or bfloat16; use the value reported by vLLM during startup.

### 2. Install the benchmark dependency
Use an isolated Python environment:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[benchmark]'
```
The only optional dependency required by the load generator is aiohttp.

### 3. Capture the required environment evidence
Create an artifact directory for this benchmark session:
```bash
mkdir -p benchmarks/results/qwen7b-tp2
```
Capture the exact images:
```bash
docker compose images > benchmarks/results/qwen7b-tp2/compose-images.txt
```
Capture the resolved Compose configuration. This is useful because it records substitutions from .env, but inspect the file before publishing because resolved configuration can contain secrets:
```bash
docker compose config > benchmarks/results/qwen7b-tp2/compose-config.txt
```
Capture GPU identity, memory, driver, and current state:
```bash
nvidia-smi -L > benchmarks/results/qwen7b-tp2/nvidia-smi-list.txt
nvidia-smi > benchmarks/results/qwen7b-tp2/nvidia-smi.txt
nvidia-smi topo -m > benchmarks/results/qwen7b-tp2/nvidia-topology.txt
```
Capture the vLLM startup log:
```bash
docker compose logs --no-color vllm \
  > benchmarks/results/qwen7b-tp2/vllm-startup.log
```
Also record the repository revision:
```bash
git rev-parse HEAD > benchmarks/results/qwen7b-tp2/git-commit.txt
git status --short > benchmarks/results/qwen7b-tp2/git-status.txt
```
A non-empty git-status.txt is acceptable, but the changes must be described when publishing the results.

### 4. Run three trials at every concurrency
Use concurrency values:
1, 2, 4, 8, 16, 32
Each trial should contain 200 requests. Use unique filenames so no result is overwritten:
```bash
for trial in 1 2 3; do
  for concurrency in 1 2 4 8 16 32; do
    python benchmarks/load_test.py \
      --url http://localhost:8080 \
      --model default \
      --requests 200 \
      --concurrency "$concurrency" \
      --max-tokens 256 \
      --api-key "$PUBLIC_API_KEY" \
      --output "benchmarks/results/qwen7b-tp2/c${concurrency}-trial${trial}.json"
  done
done
```
If authentication is disabled, remove:
```bash
--api-key "$PUBLIC_API_KEY"
```
Save the exact command in the artifact directory, for example in benchmark-command.txt. Make sure the saved version does not expose an API key; represent it as $PUBLIC_API_KEY.
For cleaner comparisons:
- Do not run unrelated GPU workloads.
- Do not restart the server between ordinary trials.
- Do not alter GPU clocks, power limit, model parameters, or prompt.
- Run the client on the same workstation or local network.
- Do not benchmark through a public endpoint.
- Prefer interleaving trials by concurrency if thermal drift is a concern.
- Wait briefly after failures or thermal throttling, and document any discarded run.
### 5. Record peak GPU memory
The JSON does not contain GPU memory. Measure it separately while each trial runs.
For each trial, start a one-second GPU memory sample:
```bash
nvidia-smi \
  --query-gpu=timestamp,index,name,memory.used,utilization.gpu \
  --format=csv,noheader,nounits \
  --loop=1 \
  > benchmarks/results/qwen7b-tp2/c8-trial1-gpu.csv
```
Run the matching load test in another terminal. When it finishes, stop the sampler with Ctrl-C.
Repeat with the correct filename for each concurrency and trial.
For the table, report peak absolute framebuffer memory, normally the highest memory.used value on any participating GPU. With TP=2, a clear representation is:
22,814 MiB/GPU

### 6. KV-cache occupancy
Find the metric from Prometheus:
```bash
vllm:gpu_cache_usage_perc
```

## What is measured

- Request throughput and output-token throughput.
- End-to-end p50/p95/p99 latency.
- Streaming time to first non-empty token (TTFT).
- GPU utilization.
- vLLM KV-cache occupancy: occupied KV blocks / total KV-cache blocks.

For LMCache-specific cold/warm testing and cache-hit verification, see
[LMCache integration](lmcache.md). Keep LMCache disabled for the baseline and enable
the Compose override for the treatment run.

The load tool requests streaming usage data so output throughput uses server token counts. If a model server does not return usage in its final stream event, token throughput will show zero rather than estimating tokens inaccurately.

## Results

| Model / dtype | Layout | Input / output tokens | Concurrency | req/s | output tok/s | p50 TTFT (s) | p95 latency (s) | peak GPU memory | KV-cache occ.
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen/Qwen2.5-7B-Instruct / float16 | TP=2 | 38/256 | 1 | 0.255 | 65.270 | 0.028 | 3.927 | 29968 MiB | 0.041%|
| Qwen/Qwen2.5-7B-Instruct / float16 | TP=2 | 38/256 | 4 | 1.134 | 244.541 | 0.045 | 3.983 | 29968 MiB | 0.118%|
| Qwen/Qwen2.5-7B-Instruct / float16 | TP=2 | 38/256 | 8 | 2.161 | 468.184 | 0.048 | 4.249 | 29968 MiB | 0.192%|
| Qwen/Qwen2.5-7B-Instruct / float16 | TP=2 | 38/256 | 16 | 3.665 | 867.478 | 0.082 | 4.525 | 29968 MiB | 0.366%|

The measurements are conducted on a server with two NVIDIA RTX 5000 Ada Generation GPUs (32GB).
