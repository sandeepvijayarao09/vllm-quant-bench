"""Benchmark configuration: which model variants to compare and how hard to push them."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FORMATS = ("bf16", "mlx-int8", "mlx-int4", "awq-int4", "gguf-q8_0", "gguf-q4_k_m")
BITS = {"bf16": 16, "mlx-int8": 8, "mlx-int4": 4, "awq-int4": 4, "gguf-q8_0": 8, "gguf-q4_k_m": 4}


@dataclass(frozen=True)
class Variant:
    """One checkpoint of the same base model, in one weight format."""

    name: str
    model: str
    format: str
    tokenizer: str | None = None
    baseline: bool = False

    def __post_init__(self) -> None:
        if self.format not in FORMATS:
            raise ValueError(f"{self.name}: unknown format {self.format!r}; expected one of {FORMATS}")
        if self.format.startswith("gguf") and not self.tokenizer:
            raise ValueError(f"{self.name}: GGUF checkpoints need an explicit tokenizer repo")

    @property
    def bits(self) -> int:
        return BITS[self.format]

    def llm_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"model": self.model}
        if self.tokenizer:
            kwargs["tokenizer"] = self.tokenizer
        return kwargs


@dataclass(frozen=True)
class BenchConfig:
    base_model: str
    variants: tuple[Variant, ...]
    batch_sizes: tuple[int, ...] = (1, 8, 32, 64)
    output_tokens: int = 256
    repeats: int = 3
    quality_limit: int | None = None  # None = the full GSM8K test split
    quality_max_tokens: int = 512
    max_model_len: int = 2048
    serve_concurrency: tuple[int, ...] = (1, 4, 16)
    serve_requests: int = 64
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.variants:
            raise ValueError("config lists no variants")
        names = [v.name for v in self.variants]
        if len(set(names)) != len(names):
            raise ValueError(f"variant names must be unique: {names}")
        baselines = [v for v in self.variants if v.baseline]
        if len(baselines) != 1:
            raise ValueError(f"exactly one variant must be the baseline, found {len(baselines)}")
        if any(b < 1 for b in self.batch_sizes) or any(c < 1 for c in self.serve_concurrency):
            raise ValueError("batch sizes and concurrency levels must be >= 1")
        if self.repeats < 1 or self.output_tokens < 1:
            raise ValueError("repeats and output_tokens must be >= 1")

    @property
    def baseline(self) -> Variant:
        return next(v for v in self.variants if v.baseline)

    def variant(self, name: str) -> Variant:
        for v in self.variants:
            if v.name == name:
                return v
        raise KeyError(f"no variant named {name!r}; have {[v.name for v in self.variants]}")


def from_dict(raw: dict[str, Any]) -> BenchConfig:
    raw = dict(raw)
    variants = tuple(Variant(**v) for v in raw.pop("variants"))
    for key in ("batch_sizes", "serve_concurrency"):
        if key in raw:
            raw[key] = tuple(raw[key])
    known = set(BenchConfig.__dataclass_fields__) - {"variants", "extra"}
    extra = {k: raw.pop(k) for k in list(raw) if k not in known}
    return BenchConfig(variants=variants, extra=extra, **raw)


def load(path: Path) -> BenchConfig:
    return from_dict(json.loads(path.read_text()))
