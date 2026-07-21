from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter(
    "inferstack_requests_total",
    "Requests received by the gateway",
    ["route", "method", "status"],
)
REQUEST_DURATION = Histogram(
    "inferstack_request_duration_seconds",
    "End-to-end request duration including queue time",
    ["route", "stream"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300),
)
UPSTREAM_DURATION = Histogram(
    "inferstack_upstream_duration_seconds",
    "Time spent receiving the upstream response",
    ["route", "stream"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300),
)
TIME_TO_FIRST_BYTE = Histogram(
    "inferstack_time_to_first_byte_seconds",
    "Time from gateway receipt to first upstream response byte",
    ["route"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
)
QUEUE_WAIT = Histogram(
    "inferstack_queue_wait_seconds",
    "Time spent waiting for an admission slot",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
)
IN_FLIGHT = Gauge("inferstack_in_flight_requests", "Requests admitted to the upstream")
QUEUED = Gauge("inferstack_queued_requests", "Requests waiting for admission")
REJECTIONS = Counter(
    "inferstack_admission_rejections_total",
    "Requests rejected by bounded admission control",
    ["reason"],
)
TOKENS = Counter(
    "inferstack_tokens_total",
    "Tokens reported by non-streaming OpenAI responses",
    ["type"],
)
"""Prometheus instruments exposed by the gateway.

Labels are intentionally restricted to small controlled sets. User IDs, request IDs,
model prompts, and arbitrary paths would create unbounded time-series cardinality and
can also leak sensitive information.
"""
