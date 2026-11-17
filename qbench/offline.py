"""Offline benchmark for one variant: batch throughput sweep plus the GSM8K quality check.

Run one variant per process (``python -m qbench offline ...``) so every variant starts with the
same free memory and no compiled graphs or caches left over from the previous one.

Throughput is measured with ``ignore_eos=True`` and a fixed output length, so every variant
generates exactly the same number of tokens per request. Otherwise a model that happens to stop
early would look faster.
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from . import gsm8k
from .config import BenchConfig, Variant
from .stats import summarize, wilson_interval


def weights_bytes(model_dir: Path, gguf_quant: str | None = None) -> int:
    """Size of the weight files actually loaded (safetensors, .bin, or the one GGUF file).

    A GGUF repo holds one file per quantization level and vLLM loads only the one named after
    the colon (``repo:Q4_K_M``), so only that file counts.
    """
    if gguf_quant:
        tag = gguf_quant.lower()
        return sum(p.stat().st_size for p in model_dir.rglob("*.gguf") if tag in p.name.lower())
    total = 0
    for pattern in ("*.safetensors", "*.bin"):
        total += sum(p.stat().st_size for p in model_dir.rglob(pattern))
    return total


def resolve_weights_bytes(variant: Variant) -> int | None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:  # pragma: no cover - always present alongside vLLM
        return None
    repo, _, quant = variant.model.partition(":")
    # A GGUF repo is only partly downloaded (one file per quant level), so ask for just that file.
    patterns = [f"*{quant.lower()}*.gguf", f"*{quant.upper()}*.gguf"] if quant else None
    path = Path(snapshot_download(repo, allow_patterns=patterns, local_files_only=True))
    return weights_bytes(path, quant or None)


def throughput_prompts(problems: list[gsm8k.Problem], n: int) -> list[list[dict[str, str]]]:
    """``n`` chat prompts drawn round-robin from GSM8K, so input lengths are realistic and fixed."""
    return [gsm8k.chat_messages(problems[i % len(problems)]) for i in range(n)]


def run(config: BenchConfig, variant: Variant, cache_dir: Path) -> dict[str, Any]:
    from vllm import LLM, SamplingParams  # imported here so the rest of the package needs no vLLM

    problems = gsm8k.load(cache_dir)
    started = time.perf_counter()
    llm = LLM(max_model_len=config.max_model_len, **variant.llm_kwargs())
    load_seconds = time.perf_counter() - started

    fixed = SamplingParams(temperature=0.0, max_tokens=config.output_tokens, ignore_eos=True)
    llm.chat(throughput_prompts(problems, 2), fixed, use_tqdm=False)  # warm-up: compile and allocate

    sweep = []
    for batch in config.batch_sizes:
        prompts = throughput_prompts(problems, batch)
        runs = []
        for _ in range(config.repeats):
            t0 = time.perf_counter()
            outputs = llm.chat(prompts, fixed, use_tqdm=False)
            elapsed = time.perf_counter() - t0
            generated = sum(len(o.outputs[0].token_ids) for o in outputs)
            if generated != batch * config.output_tokens:
                raise RuntimeError(
                    f"{variant.name}: expected {batch * config.output_tokens} tokens, got {generated}"
                )
            runs.append(generated / elapsed)
        sweep.append({"batch_size": batch, "output_tokens_per_s": summarize(runs).as_dict(), "runs": runs})

    quality_set = problems[: config.quality_limit] if config.quality_limit else problems
    greedy = SamplingParams(temperature=0.0, max_tokens=config.quality_max_tokens)
    t0 = time.perf_counter()
    outputs = llm.chat([gsm8k.chat_messages(p) for p in quality_set], greedy, use_tqdm=False)
    quality_seconds = time.perf_counter() - t0
    answers = [o.outputs[0].text for o in outputs]
    correct = [gsm8k.is_correct(text, p.answer) for text, p in zip(answers, quality_set)]
    low, high = wilson_interval(sum(correct), len(correct))

    return {
        "variant": asdict(variant) | {"bits": variant.bits},
        "weights_bytes": resolve_weights_bytes(variant),
        "load_seconds": load_seconds,
        "throughput": sweep,
        "quality": {
            "dataset": "gsm8k-test",
            "n": len(correct),
            "correct": sum(correct),
            "accuracy": sum(correct) / len(correct),
            "wilson95": [low, high],
            "seconds": quality_seconds,
            "per_question": correct,
            "extracted": [gsm8k.extract_answer(text) for text in answers],
        },
        "environment": environment(),
        "settings": {
            "output_tokens": config.output_tokens,
            "repeats": config.repeats,
            "max_model_len": config.max_model_len,
            "quality_max_tokens": config.quality_max_tokens,
        },
    }


def environment() -> dict[str, Any]:
    from importlib.metadata import PackageNotFoundError, version

    def ver(pkg: str) -> str | None:
        try:
            return version(pkg)
        except PackageNotFoundError:
            return None

    chip = platform.processor()
    try:
        import subprocess

        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return {
        "machine": chip,
        "os": platform.platform(),
        "python": platform.python_version(),
        "vllm": ver("vllm"),
        "vllm_metal": ver("vllm-metal"),
        "mlx": ver("mlx"),
    }


def write(result: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result['variant']['name']}.json"
    path.write_text(json.dumps(result, indent=2))
    return path
