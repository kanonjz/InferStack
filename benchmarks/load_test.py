#!/usr/bin/env python3
"""Dependency-light OpenAI chat-completions load generator with streaming metrics."""

import argparse
import asyncio
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import aiohttp


@dataclass
class Sample:
    """Measurements for one logical request, retained in the raw result artifact."""

    ok: bool
    latency_s: float
    ttft_s: float | None
    output_tokens: int
    error: str | None = None


def percentile(values: list[float], quantile: float) -> float | None:
    """Return the nearest-rank percentile, or ``None`` for an empty sample set.

    Nearest-rank is easy to reproduce in other tools and does not interpolate values
    that were never observed. Large benchmark runs should use a histogram/HDR tool if
    exact tail analysis is required.
    """
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1)
    return ordered[max(index, 0)]


async def request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    api_key: str | None,
) -> Sample:
    """Issue one streaming completion and measure latency and first-token time."""
    started = time.perf_counter()
    ttft = None
    output_tokens = 0
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    try:
        async with session.post(
            f"{url}/v1/chat/completions", json=payload, headers=headers
        ) as response:
            if response.status != 200:
                return Sample(False, time.perf_counter() - started, None, 0, await response.text())
            # OpenAI streaming uses SSE lines. Chunk boundaries are normally aligned
            # by vLLM, but blank/unknown lines are harmless and deliberately skipped.
            async for raw_line in response.content:
                line = raw_line.decode(errors="replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                try:
                    event = json.loads(line[6:])
                except json.JSONDecodeError:
                    continue
                choices = event.get("choices", [])
                if choices and choices[0].get("delta", {}).get("content") and ttft is None:
                    # TTFT means the first non-empty generated content token, rather
                    # than the earlier role-only SSE event some servers emit.
                    ttft = time.perf_counter() - started
                usage = event.get("usage") or {}
                # Usage is cumulative and typically appears only in the final event;
                # max also remains correct for servers that repeat cumulative usage.
                output_tokens = max(output_tokens, int(usage.get("completion_tokens", 0)))
    except (aiohttp.ClientError, TimeoutError) as exc:
        return Sample(False, time.perf_counter() - started, ttft, output_tokens, str(exc))
    return Sample(True, time.perf_counter() - started, ttft, output_tokens)


async def run(args: argparse.Namespace) -> dict[str, object]:
    """Execute a closed-loop workload and aggregate successful request statistics.

    The semaphore caps client-side concurrency. Completing one request immediately
    permits another, approximating a fixed number of continuously active clients.
    """
    semaphore = asyncio.Semaphore(args.concurrency)
    timeout = aiohttp.ClientTimeout(total=args.timeout)

    async with aiohttp.ClientSession(timeout=timeout) as session:

        async def limited() -> Sample:
            async with semaphore:
                return await request(
                    session,
                    args.url.rstrip("/"),
                    args.model,
                    args.prompt,
                    args.max_tokens,
                    args.api_key,
                )

        started = time.perf_counter()
        samples = await asyncio.gather(*(limited() for _ in range(args.requests)))
        duration = time.perf_counter() - started

    successes = [sample for sample in samples if sample.ok]
    latencies = [sample.latency_s for sample in successes]
    ttfts = [sample.ttft_s for sample in successes if sample.ttft_s is not None]
    total_tokens = sum(sample.output_tokens for sample in successes)
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "configuration": {
            "url": args.url,
            "model": args.model,
            "requests": args.requests,
            "concurrency": args.concurrency,
            "max_tokens": args.max_tokens,
            "prompt": args.prompt,
        },
        "results": {
            "duration_s": duration,
            "successful_requests": len(successes),
            "failed_requests": len(samples) - len(successes),
            "request_throughput_rps": len(successes) / duration,
            "output_throughput_tokens_s": total_tokens / duration,
            "output_tokens": total_tokens,
            "latency_s": {
                "mean": statistics.fmean(latencies) if latencies else None,
                "p50": percentile(latencies, 0.50),
                "p95": percentile(latencies, 0.95),
                "p99": percentile(latencies, 0.99),
            },
            "ttft_s": {
                "mean": statistics.fmean(ttfts) if ttfts else None,
                "p50": percentile(ttfts, 0.50),
                "p95": percentile(ttfts, 0.95),
                "p99": percentile(ttfts, 0.99),
            },
            "errors": [sample.error for sample in samples if sample.error][:10],
        },
        "samples": [asdict(sample) for sample in samples],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--model", default="default")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument(
        "--prompt", default="Explain continuous batching in three concise paragraphs."
    )
    parser.add_argument("--api-key")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = asyncio.run(run(args))
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
