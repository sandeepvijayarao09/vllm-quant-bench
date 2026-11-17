from qbench import gsm8k
from qbench.offline import throughput_prompts, weights_bytes


def touch(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * size)


def test_weights_bytes_counts_safetensors_and_bin(tmp_path):
    touch(tmp_path / "model-00001.safetensors", 100)
    touch(tmp_path / "sub" / "model-00002.safetensors", 50)
    touch(tmp_path / "pytorch_model.bin", 7)
    touch(tmp_path / "tokenizer.json", 999)
    assert weights_bytes(tmp_path) == 157


def test_weights_bytes_counts_only_the_loaded_gguf_file(tmp_path):
    # A shared GGUF repo snapshot holds every quantization level that was ever downloaded.
    touch(tmp_path / "qwen2.5-1.5b-instruct-q8_0.gguf", 80)
    touch(tmp_path / "qwen2.5-1.5b-instruct-q4_k_m.gguf", 40)
    assert weights_bytes(tmp_path, "Q4_K_M") == 40
    assert weights_bytes(tmp_path, "Q8_0") == 80
    assert weights_bytes(tmp_path) == 0, "GGUF files are not counted without a quant tag"


def test_throughput_prompts_cycle_through_problems():
    problems = [gsm8k.Problem(i, f"q{i}", str(i)) for i in range(3)]
    prompts = throughput_prompts(problems, 7)
    assert [p[1]["content"] for p in prompts] == ["q0", "q1", "q2", "q0", "q1", "q2", "q0"]
