import json
from pathlib import Path

import pytest

from qbench import config, report

ROOT = Path(__file__).resolve().parents[1]


def variants(**overrides):
    rows = [
        {"name": "bf16", "model": "m/bf16", "format": "bf16", "baseline": True},
        {"name": "int4", "model": "m/int4", "format": "mlx-int4"},
    ]
    return {"base_model": "m", "variants": rows, **overrides}


def test_shipped_configs_are_valid():
    paths = sorted((ROOT / "configs").glob("*.json"))
    assert paths, "no configs shipped"
    for path in paths:
        conf = config.load(path)
        assert conf.baseline.format == "bf16"


def test_config_validation():
    conf = config.from_dict(variants(batch_sizes=[1, 4]))
    assert conf.batch_sizes == (1, 4)
    assert conf.variant("int4").bits == 4
    with pytest.raises(KeyError):
        conf.variant("nope")

    no_baseline = variants()
    no_baseline["variants"][0]["baseline"] = False
    with pytest.raises(ValueError, match="baseline"):
        config.from_dict(no_baseline)

    dup = variants()
    dup["variants"][1]["name"] = "bf16"
    with pytest.raises(ValueError, match="unique"):
        config.from_dict(dup)

    with pytest.raises(ValueError, match="format"):
        config.Variant(name="x", model="m", format="fp8")
    with pytest.raises(ValueError, match="tokenizer"):
        config.Variant(name="x", model="m:Q8_0", format="gguf-q8_0")
    with pytest.raises(ValueError):
        config.from_dict(variants(batch_sizes=[0]))


def fake_result(name, fmt, bits, tps, correct, baseline=False):
    return {
        "variant": {"name": name, "model": name, "format": fmt, "tokenizer": None, "baseline": baseline, "bits": bits},
        "weights_bytes": int(bits * 1e8),
        "throughput": [
            {"batch_size": b, "output_tokens_per_s": {"p50": t}, "runs": [t]} for b, t in zip((1, 8), tps)
        ],
        "quality": {
            "n": len(correct),
            "correct": sum(correct),
            "accuracy": sum(correct) / len(correct),
            "wilson95": [0.1, 0.9],
            "per_question": correct,
        },
        "environment": {"machine": "Test Chip", "os": "test", "python": "3.12", "vllm": "x", "vllm_metal": "y", "mlx": "z"},
        "settings": {"repeats": 3, "output_tokens": 256},
    }


def test_report_speedups_and_paired_quality(tmp_path):
    base = fake_result("bf16", "bf16", 16, [100, 400], [True] * 8 + [False] * 2, baseline=True)
    int4 = fake_result("int4", "mlx-int4", 4, [250, 800], [True] * 6 + [False] * 2 + [True, False])
    assert report.speedups(int4, base) == {1: 2.5, 8: 2.0}

    for r in (int4, base):
        (tmp_path / f"{r['variant']['name']}.json").write_text(json.dumps(r))
    loaded = report.load_results(tmp_path)
    md = report.markdown(loaded)
    lines = md.splitlines()
    assert lines.index(next(l for l in lines if l.startswith("| bf16"))) < lines.index(
        next(l for l in lines if l.startswith("| int4"))
    ), "baseline is listed first"
    assert "250 (2.50×)" in md and "800 (2.00×)" in md
    assert "-10.0 pts" in md  # 8/10 -> 7/10
    assert "| 1 | 2 |" in md  # fixed 1, broke 2
    assert "Test Chip" in md

    svg = report.svg_chart(loaded)
    assert svg.startswith("<svg") and svg.count("<rect") == 1 + 4 + 2  # background + bars + legend


def test_report_requires_one_baseline(tmp_path):
    a = fake_result("a", "bf16", 16, [1, 1], [True])
    with pytest.raises(ValueError):
        report.baseline_of([a])
    with pytest.raises(FileNotFoundError):
        report.load_results(tmp_path)


def test_report_includes_serving_table():
    base = fake_result("bf16", "bf16", 16, [100, 400], [True], baseline=True)
    level = {
        "concurrency": 4, "output_tokens_per_s": 321.0,
        "ttft_ms": {"p50": 50, "p99": 90}, "tpot_ms": {"p50": 12.3, "p99": 15.0}, "e2e_ms": {"p50": 3000, "p99": 3500},
    }
    serve = {"settings": {"requests": 64, "output_tokens": 256}, "variants": [{"variant": "bf16", "levels": [level]}]}
    md = report.markdown([base], serve)
    assert "| bf16 | 4 | 321 | 50 / 90 | 12.3 / 15.0 | 3,000 / 3,500 |" in md
