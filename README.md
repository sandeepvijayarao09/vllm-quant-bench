# vllm-quant-bench: what quantization buys and costs in vLLM

A benchmark harness that serves the same model in six weight formats through vLLM and measures three things for each one:

1. **Throughput**: output tokens/s at batch sizes 1, 8, 32 and 64.
2. **Latency under load**: time to first token (TTFT), time per output token (TPOT) and end-to-end latency, measured against `vllm serve` at several concurrency levels.
3. **Accuracy**: the full GSM8K test set, all 1,319 questions. The accuracy change is tested question by question against the BF16 baseline.

The point is to never report a speedup without what it cost. A quantized model can be faster and worse, and "2× faster" means little unless you say at which batch size.

Built with Claude Code. All results below were measured on an Apple M5 Pro laptop, using vLLM with the [vllm-metal](https://github.com/vllm-project/vllm-metal) Apple-silicon plugin.

![Speedup over BF16 by batch size](results/throughput.svg)

## Results: Qwen2.5-1.5B-Instruct

### Throughput

Output tokens/s, median of 3 runs. Each request generates exactly 256 tokens. Speedup over BF16 at the same batch size is in brackets.

| Variant | Bits | Weights (GB) | batch 1 | batch 8 | batch 32 | batch 64 |
|---|---|---|---|---|---|---|
| bf16 (baseline) | 16 | 3.09 | 75 (1.00×) | 525 (1.00×) | 1,762 (1.00×) | 2,745 (1.00×) |
| gguf-q8_0 | 8 | 1.89 | 93 (1.24×) | 506 (0.97×) | 1,245 (0.71×) | 1,834 (0.67×) |
| mlx-int8 | 8 | 1.64 | 134 (1.78×) | 638 (1.22×) | 1,611 (0.91×) | 2,113 (0.77×) |
| awq-int4 | 4 | 1.61 | 148 (1.98×) | 586 (1.12×) | 1,477 (0.84×) | 1,984 (0.72×) |
| gguf-q4_k_m | 4 | 1.12 | 143 (1.90×) | 511 (0.97×) | 1,398 (0.79×) | 1,966 (0.72×) |
| mlx-int4 | 4 | 0.87 | 200 (2.66×) | 717 (1.37×) | 1,843 (1.05×) | 2,210 (0.81×) |

### Accuracy (GSM8K test, n = 1,319, greedy decoding)

| Variant | Accuracy | 95% CI | Δ vs BF16 | Fixed | Broke | McNemar p |
|---|---|---|---|---|---|---|
| bf16 (baseline) | 70.3% | 67.8–72.7% | — | — | — | — |
| gguf-q8_0 | 71.4% | 68.9–73.8% | +1.1 pts | 102 | 87 | 0.309 |
| mlx-int8 | 70.1% | 67.5–72.5% | −0.2 pts | 52 | 55 | 0.847 |
| awq-int4 | 67.9% | 65.4–70.4% | −2.4 pts | 112 | 143 | 0.060 |
| gguf-q4_k_m | 67.5% | 64.9–69.9% | −2.8 pts | 127 | 164 | 0.035 |
| mlx-int4 | 65.1% | 62.5–67.6% | −5.2 pts | 108 | 176 | <0.001 |

**Fixed** counts the questions BF16 got wrong and the variant got right. **Broke** counts the reverse. The McNemar test uses only those disagreements. A small p-value means the change is unlikely to be noise.

### Serving (`vllm serve`, streaming, 64 requests per level, 256 output tokens each)

| Variant | Concurrency | Output tok/s | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | e2e p50 / p99 (ms) |
|---|---|---|---|---|---|
| bf16 | 1 | 68 | 228 / 981 | 13.4 / 15.3 | 3,646 / 4,686 |
| bf16 | 4 | 293 | 73 / 224 | 13.3 / 13.6 | 3,480 / 3,682 |
| bf16 | 16 | 1,107 | 98 / 139 | 14.1 / 14.3 | 3,704 / 3,767 |
| mlx-int8 | 1 | 118 | 87 / 742 | 7.6 / 10.2 | 2,044 / 3,190 |
| mlx-int8 | 4 | 456 | 71 / 333 | 8.4 / 9.0 | 2,200 / 2,475 |
| mlx-int8 | 16 | 971 | 107 / 124 | 16.1 / 16.2 | 4,213 / 4,232 |
| mlx-int4 | 1 | 153 | 121 / 587 | 5.8 / 7.4 | 1,601 / 2,235 |
| mlx-int4 | 4 | 598 | 57 / 127 | 6.4 / 6.6 | 1,701 / 1,808 |
| mlx-int4 | 16 | 1,123 | 105 / 117 | 13.9 / 13.9 | 3,638 / 3,655 |
| awq-int4 | 1 | 107 | 81 / 548 | 8.4 / 10.7 | 2,222 / 3,165 |
| awq-int4 | 4 | 334 | 69 / 263 | 11.6 / 12.2 | 3,032 / 3,281 |
| awq-int4 | 16 | 616 | 118 / 258 | 24.3 / 31.0 | 6,309 / 8,112 |

Full machine-generated report: [`results/REPORT.md`](results/REPORT.md). Raw per-run numbers and per-question correctness: `results/*.json`.

## What the numbers say

- **Quantization speeds up small batches and slows down large ones.** At batch 1, decoding is limited by memory bandwidth: every token reads all the weights. Smaller weights mean fewer bytes per token, so MLX INT4 runs 2.66× faster than BF16. At batch 64 the same weights are reused across 64 sequences, so the work is limited by compute. There, the extra step of dequantizing weights before each matmul costs more than the bandwidth it saves, and every quantized format is 19–33% slower than BF16. Which format is "faster" depends on the workload.
- **The same bit width is not the same speed.** At batch 1, three 4-bit formats ran at 143–200 tokens/s, and the two 8-bit formats ran at 93 and 134. The kernel and the weight layout matter as much as the bit count. The MLX checkpoints run MLX's fused `quantized_matmul` with group size 64. The AWQ checkpoint is repacked into MLX's affine format at load time, with its own group size of 128. vllm-metal's GGUF path (`gguf/raw_block.py`) keeps the blocks packed. It then dequantizes each weight into a temporary dense copy for every matmul, which fits GGUF being slowest at large batches. I didn't profile further than reading that code.
- **8-bit is free on this task; 4-bit is not.** Both INT8 formats are within noise of BF16 (p = 0.85 and 0.31). Every 4-bit format lost accuracy: AWQ lost 2.4 points (p = 0.06), GGUF Q4_K_M 2.8 (p = 0.035) and MLX INT4 5.2 (p < 0.001). The fastest format is also the least accurate. AWQ and Q4_K_M, which are built to preserve accuracy, lost about half as much.
- **Latency under load follows the same curve.** With one user, MLX INT4 halves time per token (5.8 vs 13.4 ms) and end-to-end latency (1.6 vs 3.6 s). With 16 concurrent users, BF16 and MLX INT4 have the same throughput and latency, and MLX INT8 is slightly behind both. AWQ falls well behind at concurrency 16 (24 ms per token).
- **Choosing a format:** for a latency-bound single-user app on this hardware, MLX INT8 nearly doubles speed at no measured accuracy cost. For a throughput-bound batch job, BF16 is fastest if it fits in memory. INT4 is the right call only when memory is the binding constraint and a few points of accuracy are acceptable.

## How it measures

- **One process per variant.** `sweep` runs each variant in a fresh Python process, so none inherits compiled graphs, caches or fragmented memory from the one before.
- **Same work for every variant.** Throughput runs use `ignore_eos=True` with a fixed output length, so every format generates exactly `batch × 256` tokens. The harness checks the count and fails the run if it's off, so a model that stops early can't look faster. Prompts are real GSM8K questions in a fixed order.
- **Warm-up first.** A short warm-up runs before timing, so compilation and allocation aren't counted.
- **Repeats.** Each throughput cell is the median of 3 runs. Min and max are kept in the JSON. The max–min spread is within 13% of the median in most cells; the exceptions are BF16 at batch 32 (1,545–1,950), AWQ at batch 8 (475–604) and BF16 at batch 8 (441–528).
- **Quality.** Every variant answers all 1,319 GSM8K test questions with greedy decoding and the same system prompt. The dataset file is pinned by SHA-256. The answer extractor prefers "The answer is N", then `\boxed{N}`, then the last number. No variant left any question without a numeric answer. Confidence intervals are Wilson intervals. Comparisons use an exact McNemar test on the paired results.
- **Serving.** `serve` starts `vllm serve` for the variant and waits for `/health`. It then runs a closed-loop load generator: N workers, each sending one streaming chat request at a time. TTFT is measured to the first content chunk. Token counts come from the server's `usage` block, not the chunk count, because one chunk can carry several tokens. TPOT is `(e2e − TTFT) / (tokens − 1)`. Any failed request fails the run.

## Running it

vLLM has no prebuilt wheel for macOS on PyPI. Install the prebuilt macOS wheel from vLLM's GitHub release, then the vllm-metal plugin (Python 3.12, Apple silicon):

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install "https://github.com/vllm-project/vllm/releases/download/v0.33.0rc3/vllm-0.33.0%2Bcpu-cp38-abi3-macosx_11_0_arm64.whl"
uv pip install "https://github.com/vllm-project/vllm-metal/releases/download/v0.33.0/vllm_metal-0.33.0-cp312-cp312-macosx_15_0_arm64.whl"
uv pip install -e ".[dev]"
```

```bash
python -m qbench sweep --config configs/qwen2.5-1.5b.json --out results     # ~25 min for all six variants
python -m qbench serve --config configs/qwen2.5-1.5b.json --variants bf16 mlx-int8 mlx-int4 awq-int4 --out results
python -m qbench report --out results                                         # REPORT.md + throughput.svg
```

A config lists the variants, marks one as the baseline, and sets the batch sizes, output length, repeats and concurrency levels. `configs/smoke.json` runs a 0.5B model in about two minutes.

The code is split into small modules:

| Module | Role |
|---|---|
| `qbench/offline.py` | throughput sweep + GSM8K run for one variant |
| `qbench/loadgen.py` | async streaming load generator for any OpenAI-compatible server |
| `qbench/serve.py` | starts and stops `vllm serve` |
| `qbench/gsm8k.py` | dataset loading and answer grading |
| `qbench/stats.py` | percentiles, Wilson interval, exact McNemar test |
| `qbench/report.py` | Markdown tables and the SVG chart |

The only runtime dependency outside vLLM is `httpx`.

## Tests

38 tests (`pytest`; the end-to-end test runs with `pytest -m vllm`):

- **Statistics (7):**
  - percentile matches numpy's definition on 200 random samples;
  - Wilson interval matches a known value;
  - exact McNemar p-values, and paired-input checks.
- **Grading (14):** answer extraction across formats ("The answer is $1,250.", `\boxed{}`, bold, negative, decimals, a corrected answer), gold parsing, and rejection of a tampered dataset file.
- **Config and report (5):**
  - validation: exactly one baseline, unique names, known formats, GGUF needs a tokenizer;
  - speedups and paired-quality cells, computed from fake results;
  - SVG output.
- **Load generator (8), run against a fake streaming OpenAI-compatible server:**
  - measured TTFT and TPOT match the server's known delays;
  - tokens are counted from `usage` even when one chunk carries two tokens;
  - in-flight requests never exceed the concurrency limit;
  - more concurrency raises throughput;
  - HTTP 503s and refused connections are counted as failures, not dropped.
- **Weights accounting (3):** a GGUF repo cache holds several quant levels, and only the loaded file is counted.
- **End to end (1), on real vLLM:** the smoke config (BF16 vs MLX INT4 on Qwen2.5-0.5B) runs through `sweep`, `serve` and `report`. It checks the tables, that 4-bit weights are under half the BF16 size, and that no serving request failed.

CI runs the 37 unit tests on Linux without vLLM.

## Limits

- **One machine, one backend.** Everything here ran on an Apple M5 Pro through vllm-metal, which runs vLLM's engine, scheduler and OpenAI server with MLX as the compute backend. It did not run on NVIDIA GPUs or vLLM's CUDA kernels (Marlin, Machete, FP8), where the batch-size crossover can sit somewhere else. The harness only talks to vLLM's Python API and HTTP server, so the same configs should run on a CUDA machine with CUDA checkpoints, but that hasn't been tested.
- **One small model.** 1.5B parameters, with only 24 GB of unified memory shared with everything else on the laptop. Larger models are more memory-bound and usually tolerate quantization better.
- **One quality task.** GSM8K measures multi-step arithmetic reasoning, which is sensitive to quantization error. Other tasks may lose less, or more.
- **Weights only.** These formats quantize weights. Activations and the KV cache stay in 16-bit.
- **Laptop noise.** Background load moves the numbers by a few percent. Medians and min/max are reported for that reason, but single cells shouldn't be read to the last digit. TTFT p99 at concurrency 1 includes a few slow first requests while kernels for new shapes compile.
