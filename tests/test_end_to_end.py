"""End to end on real vLLM: the smoke config (Qwen2.5-0.5B, BF16 vs MLX 4-bit).

Slow and needs the weights, so it only runs with ``pytest -m vllm``.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.vllm


def run(*args, cwd):
    proc = subprocess.run([sys.executable, "-m", "qbench", *args], cwd=cwd, capture_output=True, text=True, timeout=1800)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


def test_sweep_and_serve_on_real_vllm(tmp_path):
    out = tmp_path / "results"
    run("sweep", "--config", "configs/smoke.json", "--out", str(out), cwd=ROOT)
    run("serve", "--config", "configs/smoke.json", "--variants", "mlx-int4", "--out", str(out), cwd=ROOT)
    run("report", "--out", str(out), cwd=ROOT)

    for name in ("bf16", "mlx-int4"):
        result = json.loads((out / f"{name}.json").read_text())
        assert [row["batch_size"] for row in result["throughput"]] == [1, 4]
        assert all(row["output_tokens_per_s"]["p50"] > 0 for row in result["throughput"])
        assert result["quality"]["n"] == 20 and len(result["quality"]["per_question"]) == 20
        assert result["weights_bytes"] > 0
        assert result["environment"]["vllm"]

    int4 = json.loads((out / "mlx-int4.json").read_text())
    bf16 = json.loads((out / "bf16.json").read_text())
    assert int4["weights_bytes"] < bf16["weights_bytes"] / 2, "4-bit weights are far smaller"

    serve = json.loads((out / "serve.json").read_text())
    levels = serve["variants"][0]["levels"]
    assert [lvl["concurrency"] for lvl in levels] == [1, 4]
    assert all(lvl["failed"] == 0 and lvl["ttft_ms"]["p50"] > 0 for lvl in levels)

    report = (out / "REPORT.md").read_text()
    assert "| bf16 |" in report and "| mlx-int4 |" in report and "## Serving" in report
    assert (out / "throughput.svg").read_text().startswith("<svg")
