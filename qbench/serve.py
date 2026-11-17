"""Start ``vllm serve`` for one variant, wait until it is healthy, load-test it, shut it down."""

from __future__ import annotations

import asyncio
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from . import gsm8k, loadgen
from .config import BenchConfig, Variant


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def serve_command(variant: Variant, port: int, max_model_len: int) -> list[str]:
    cmd = [
        str(Path(sys.executable).with_name("vllm")), "serve", variant.model,
        "--host", "127.0.0.1", "--port", str(port),
        "--max-model-len", str(max_model_len),
        "--served-model-name", variant.name,
    ]
    if variant.tokenizer:
        cmd += ["--tokenizer", variant.tokenizer]
    return cmd


def wait_healthy(base_url: str, proc: subprocess.Popen[bytes], timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited with code {proc.returncode} before becoming healthy")
        try:
            if httpx.get(base_url + "/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise TimeoutError(f"vllm serve not healthy after {timeout_s:.0f}s")


def stop(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGINT)
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def run(config: BenchConfig, variant: Variant, cache_dir: Path, log_path: Path) -> dict[str, Any]:
    problems = gsm8k.load(cache_dir)
    prompts = [gsm8k.chat_messages(p) for p in problems]
    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            serve_command(variant, port, config.max_model_len),
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            wait_healthy(base_url, proc, timeout_s=900)
            # Warm-up so the first measured request doesn't pay for compilation.
            asyncio.run(loadgen.run_load(base_url, variant.name, prompts[:2], 2, 2, 16))
            levels = []
            for concurrency in config.serve_concurrency:
                result = asyncio.run(
                    loadgen.run_load(
                        base_url, variant.name, prompts, concurrency,
                        total=max(config.serve_requests, concurrency),
                        max_tokens=config.output_tokens,
                    )
                )
                if result["failed"]:
                    raise RuntimeError(f"{variant.name} c={concurrency}: {result['failed']} failed: {result['errors']}")
                levels.append(result)
        finally:
            stop(proc)
    return {"variant": variant.name, "format": variant.format, "bits": variant.bits, "levels": levels}
