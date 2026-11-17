"""Closed-loop load generator for an OpenAI-compatible server (``vllm serve``).

``concurrency`` workers each send one streaming chat request at a time until ``total`` requests
are done. Each request records:

* TTFT: time from sending the request to the first streamed token,
* TPOT: average time per output token after the first, ``(e2e - ttft) / (tokens - 1)``,
* e2e: total request latency.

Token counts come from the server's ``usage`` block (``stream_options.include_usage``), not from
counting chunks, because one chunk can carry more than one token.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any, Sequence

import httpx

from .stats import summarize


@dataclass(frozen=True)
class RequestResult:
    ok: bool
    ttft_s: float | None
    e2e_s: float
    output_tokens: int
    error: str | None = None

    @property
    def tpot_s(self) -> float | None:
        if not self.ok or self.ttft_s is None or self.output_tokens < 2:
            return None
        return (self.e2e_s - self.ttft_s) / (self.output_tokens - 1)


async def stream_one(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    ignore_eos: bool = True,
) -> RequestResult:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        body["ignore_eos"] = True  # vLLM extension: fixed output length for fair comparisons
    start = time.perf_counter()
    ttft: float | None = None
    tokens = 0
    try:
        async with client.stream("POST", url, json=body) as response:
            if response.status_code != 200:
                text = (await response.aread()).decode(errors="replace")[:200]
                return RequestResult(False, None, time.perf_counter() - start, 0, f"HTTP {response.status_code}: {text}")
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if ttft is None and any(
                    (choice.get("delta") or {}).get("content") for choice in chunk.get("choices", [])
                ):
                    ttft = time.perf_counter() - start
                usage = chunk.get("usage")
                if usage:
                    tokens = int(usage.get("completion_tokens", 0))
    except (httpx.HTTPError, json.JSONDecodeError) as exc:
        return RequestResult(False, ttft, time.perf_counter() - start, tokens, f"{type(exc).__name__}: {exc}")
    e2e = time.perf_counter() - start
    if ttft is None:
        return RequestResult(False, None, e2e, tokens, "stream ended without any content")
    return RequestResult(True, ttft, e2e, tokens)


async def run_load(
    base_url: str,
    model: str,
    prompts: Sequence[list[dict[str, str]]],
    concurrency: int,
    total: int,
    max_tokens: int,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    if concurrency < 1 or total < 1:
        raise ValueError("concurrency and total must be >= 1")
    if not prompts:
        raise ValueError("no prompts")
    url = base_url.rstrip("/") + "/v1/chat/completions"
    results: list[RequestResult | None] = [None] * total
    next_index = 0
    lock = asyncio.Lock()

    async def worker(client: httpx.AsyncClient) -> None:
        nonlocal next_index
        while True:
            async with lock:
                i = next_index
                if i >= total:
                    return
                next_index += 1
            results[i] = await stream_one(client, url, model, list(prompts[i % len(prompts)]), max_tokens)

    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    started = time.perf_counter()
    async with httpx.AsyncClient(timeout=timeout_s, limits=limits) as client:
        await asyncio.gather(*(worker(client) for _ in range(min(concurrency, total))))
    wall = time.perf_counter() - started
    return summarize_results([r for r in results if r is not None], wall, concurrency)


def summarize_results(results: Sequence[RequestResult], wall_s: float, concurrency: int) -> dict[str, Any]:
    ok = [r for r in results if r.ok]
    out: dict[str, Any] = {
        "concurrency": concurrency,
        "requests": len(results),
        "succeeded": len(ok),
        "failed": len(results) - len(ok),
        "errors": sorted({r.error for r in results if r.error})[:5],
        "wall_s": wall_s,
        "output_tokens": sum(r.output_tokens for r in ok),
        "output_tokens_per_s": sum(r.output_tokens for r in ok) / wall_s if wall_s > 0 else 0.0,
        "requests_per_s": len(ok) / wall_s if wall_s > 0 else 0.0,
    }
    if ok:
        out["ttft_ms"] = summarize([r.ttft_s * 1000 for r in ok if r.ttft_s is not None]).as_dict()
        out["e2e_ms"] = summarize([r.e2e_s * 1000 for r in ok]).as_dict()
        tpots = [r.tpot_s * 1000 for r in ok if r.tpot_s is not None]
        if tpots:
            out["tpot_ms"] = summarize(tpots).as_dict()
    return out
