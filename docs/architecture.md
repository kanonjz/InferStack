# Architecture and design decisions

```mermaid
flowchart LR
    C[OpenAI SDK / client] -->|HTTP or SSE| G[FastAPI gateway]
    G --> A[Bounded admission queue]
    A --> V[vLLM OpenAI server]
    V -->|tensor parallel| GPU0[RTX 5000 Ada GPU 0]
    V -->|tensor parallel| GPU1[RTX 5000 Ada GPU 1]
    V <-->|optional KV load/store| L[LMCache MP server]
    L --> RAM[(CPU cache)]
    L --> DISK[(Disk cache)]
    G -->|/metrics| P[Prometheus]
    V -->|/metrics| P
    D[DCGM exporter] -->|GPU metrics| P
    GPU0 --> D
    GPU1 --> D
    P --> GF[Grafana dashboard]
```

## Responsibility boundaries

| Layer | Owns | Deliberately does not own |
|---|---|---|
| FastAPI gateway | Authentication, bounded admission, overload responses, API telemetry, streaming proxy | Token scheduling and model execution |
| vLLM | Continuous batching, paged KV cache, tensor parallelism, prefix caching, OpenAI model API | External request policy |
| LMCache (optional) | Reusable KV offload/retrieval in CPU memory and disk | GPU compute and request scheduling |
| Prometheus/Grafana | Time-series collection and presentation | Request logs or traces |
| DCGM exporter | Device utilization, memory, power, temperature | Model-level attribution |

Duplicating batching in Python would fight vLLM's scheduler and usually reduce throughput. The gateway therefore controls how many requests may enter vLLM, while vLLM dynamically batches tokens internally.

## Queue semantics

At most `MAX_CONCURRENT_REQUESTS` calls are admitted. Up to `MAX_QUEUE_SIZE` additional calls wait for a slot for `QUEUE_TIMEOUT_SECONDS`. A full queue returns HTTP 429; an expired wait returns HTTP 503. The slot remains occupied until a streaming response is closed, including client disconnects.

This is per gateway process. Run one Uvicorn worker unless admission state is moved to a shared system such as Redis. The default is intentionally one worker.

## Availability scope

Compose is a single-host deployment, not high availability. A vLLM process failure makes readiness fail and Docker restarts it. True HA requires multiple GPU hosts, a load balancer, and at least two model replicas.
