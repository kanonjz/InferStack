# Multi-GPU and scaling guide

## Recommended two-A5000 layout

The default uses one vLLM process with `--tensor-parallel-size=2`. This is the safe choice when a model or its KV-cache target does not fit comfortably on one GPU, and it makes both GPUs cooperate on every request.

```bash
cp .env.example .env
# Edit MODEL_ID and optional HUGGING_FACE_HUB_TOKEN
make up
```

Verify topology with `nvidia-smi topo -m`. PCIe-only peer traffic can make tensor parallelism slower than a single GPU for smaller models. Benchmark both layouts.

## Throughput-oriented replica layout

For models that fit on one 32 GiB GPU, two independent `--tensor-parallel-size=1` vLLM replicas can provide higher aggregate throughput and fault isolation. Add `vllm-0` and `vllm-1` services pinned with `NVIDIA_VISIBLE_DEVICES=0` and `1`, then place a load balancer in front. The current gateway has one upstream URL, so use NGINX/Envoy as that upstream rather than pretending Docker Compose can safely scale a GPU-pinned service automatically.

| Layout | Best for | Trade-off |
|---|---|---|
| 1 replica, TP=2 | Larger models, longer context | Cross-GPU communication; one failure domain |
| 2 replicas, TP=1 | Small/quantized models, throughput | Each request sees only 32 GiB; load balancing required |

## Autoscaling

Autoscaling cannot add capacity to a workstation already using both GPUs. On this machine, useful controls are admission limits, queue backpressure, and scheduled shutdown. Horizontal autoscaling becomes meaningful on a multi-node GPU cluster. A production Kubernetes policy should scale model replicas from queue depth and running-request metrics, use one GPU resource allocation per replica, and allow several minutes for model loading. CPU-driven HPA alone reacts to the wrong bottleneck.

Tune in this order:

1. Choose TP=1 replicas versus TP=2 from model fit and a benchmark.
2. Increase vLLM token capacity (`max-num-batched-tokens`) if GPU utilization is low.
3. Raise gateway concurrency until throughput stops improving or p95 latency violates the SLO.
4. Size the queue from the acceptable wait budget, not available RAM.

