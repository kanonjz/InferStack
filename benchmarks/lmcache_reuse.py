#!/usr/bin/env python3
"""Measure cold versus warm TTFT for a long prefix reusable through LMCache."""

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

import aiohttp
from load_test import Sample, request


async def run(args: argparse.Namespace) -> dict[str, object]:
    """Send sequential requests sharing all but their final suffix."""
    shared_prefix = (args.prefix_text + " ") * args.prefix_repetitions
    prompts = [
        shared_prefix + "\nCold request: summarize the central argument in one sentence.",
        shared_prefix + "\nWarm request: list the three most important implications.",
    ]
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        samples: list[Sample] = []
        for prompt in prompts:
            samples.append(
                await request(
                    session,
                    args.url.rstrip("/"),
                    args.model,
                    prompt,
                    args.max_tokens,
                    args.api_key,
                )
            )

    cold, warm = samples
    ttft_speedup = None
    if cold.ttft_s is not None and warm.ttft_s not in (None, 0):
        ttft_speedup = cold.ttft_s / warm.ttft_s
    return {
        "configuration": {
            "model": args.model,
            "prefix_repetitions": args.prefix_repetitions,
            "max_tokens": args.max_tokens,
        },
        "cold": asdict(cold),
        "warm": asdict(warm),
        "ttft_speedup": ttft_speedup,
        "interpretation": (
            "Confirm cache hits in LMCache Prometheus metrics; TTFT alone is not proof of reuse."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--model", default="default")
    parser.add_argument("--api-key")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--prefix-repetitions", type=int, default=500)
    parser.add_argument(
        "--prefix-text",
        default=(
            "InferStack serves language models with bounded admission control, "
            "continuous batching, streaming responses, and observable GPU resources."
        ),
    )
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
