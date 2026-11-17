"""The load generator, tested against a fake OpenAI-compatible streaming server.

The fake server streams a fixed number of tokens with a fixed delay, tracks how many requests are
in flight at once, and can be told to fail, so the measurements can be checked against known values.
"""

import asyncio
import json
import socket
import threading
import time

import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from qbench import loadgen

FIRST_TOKEN_DELAY = 0.05
TOKEN_DELAY = 0.01


class FakeServer:
    def __init__(self):
        self.app = FastAPI()
        self.in_flight = 0
        self.max_in_flight = 0
        self.bodies = []
        self.fail_every = 0
        self.lock = threading.Lock()
        self.app.post("/v1/chat/completions")(self.chat)

    async def chat(self, request: Request):
        body = await request.json()
        with self.lock:
            self.bodies.append(body)
            n = len(self.bodies)
        if self.fail_every and n % self.fail_every == 0:
            return JSONResponse({"error": "overloaded"}, status_code=503)
        tokens = body["max_tokens"]

        async def events():
            with self.lock:
                self.in_flight += 1
                self.max_in_flight = max(self.max_in_flight, self.in_flight)
            try:
                await asyncio.sleep(FIRST_TOKEN_DELAY)
                yield "data: " + json.dumps({"choices": [{"delta": {"role": "assistant"}}]}) + "\n\n"
                # Two tokens per chunk, as real servers sometimes do: counting chunks would be wrong.
                for _ in range(tokens // 2):
                    yield "data: " + json.dumps({"choices": [{"delta": {"content": "ab"}}]}) + "\n\n"
                    await asyncio.sleep(TOKEN_DELAY * 2)
                usage = {"prompt_tokens": 10, "completion_tokens": tokens, "total_tokens": 10 + tokens}
                yield "data: " + json.dumps({"choices": [], "usage": usage}) + "\n\n"
                yield "data: [DONE]\n\n"
            finally:
                with self.lock:
                    self.in_flight -= 1

        return StreamingResponse(events(), media_type="text/event-stream")


@pytest.fixture(scope="module")
def server():
    fake = FakeServer()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(fake.app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not srv.started:
        assert time.time() < deadline, "fake server did not start"
        time.sleep(0.02)
    yield fake, f"http://127.0.0.1:{port}"
    srv.should_exit = True
    thread.join(timeout=5)


@pytest.fixture(autouse=True)
def reset(server):
    fake, _ = server
    fake.bodies.clear()
    fake.max_in_flight = 0
    fake.fail_every = 0


PROMPTS = [[{"role": "user", "content": f"q{i}"}] for i in range(3)]


def test_measures_ttft_tpot_and_tokens(server):
    fake, url = server
    out = asyncio.run(loadgen.run_load(url, "m", PROMPTS, concurrency=1, total=3, max_tokens=20))
    assert (out["requests"], out["succeeded"], out["failed"]) == (3, 3, 0)
    assert out["output_tokens"] == 60, "tokens come from usage, not chunk count"
    assert out["ttft_ms"]["p50"] == pytest.approx(FIRST_TOKEN_DELAY * 1000, abs=40)
    assert out["tpot_ms"]["p50"] == pytest.approx(TOKEN_DELAY * 1000, abs=6)
    assert out["e2e_ms"]["min"] >= (FIRST_TOKEN_DELAY + 9 * TOKEN_DELAY * 2) * 1000


def test_sends_fixed_length_greedy_streaming_requests(server):
    fake, url = server
    asyncio.run(loadgen.run_load(url, "variant-a", PROMPTS, concurrency=2, total=4, max_tokens=8))
    assert len(fake.bodies) == 4
    body = fake.bodies[0]
    assert body["model"] == "variant-a" and body["stream"] is True and body["temperature"] == 0.0
    assert body["ignore_eos"] is True and body["stream_options"] == {"include_usage": True}
    assert sorted(b["messages"][0]["content"] for b in fake.bodies) == ["q0", "q0", "q1", "q2"]


def test_never_exceeds_the_concurrency_limit(server):
    fake, url = server
    out = asyncio.run(loadgen.run_load(url, "m", PROMPTS, concurrency=4, total=16, max_tokens=10))
    assert out["succeeded"] == 16
    assert fake.max_in_flight == 4


def test_concurrency_raises_throughput(server):
    _, url = server
    one = asyncio.run(loadgen.run_load(url, "m", PROMPTS, concurrency=1, total=8, max_tokens=10))
    eight = asyncio.run(loadgen.run_load(url, "m", PROMPTS, concurrency=8, total=8, max_tokens=10))
    assert eight["output_tokens_per_s"] > 3 * one["output_tokens_per_s"]


def test_counts_failures_instead_of_hiding_them(server):
    fake, url = server
    fake.fail_every = 2
    out = asyncio.run(loadgen.run_load(url, "m", PROMPTS, concurrency=1, total=6, max_tokens=4))
    assert (out["succeeded"], out["failed"]) == (3, 3)
    assert any("503" in e for e in out["errors"])
    assert out["output_tokens"] == 12


def test_connection_refused_is_a_failed_request():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = asyncio.run(loadgen.run_load(f"http://127.0.0.1:{port}", "m", PROMPTS, 1, 2, 4, timeout_s=2))
    assert (out["succeeded"], out["failed"]) == (0, 2)
    assert "ttft_ms" not in out


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        asyncio.run(loadgen.run_load("http://x", "m", PROMPTS, 0, 1, 1))
    with pytest.raises(ValueError):
        asyncio.run(loadgen.run_load("http://x", "m", [], 1, 1, 1))


def test_tpot_needs_two_tokens():
    assert loadgen.RequestResult(True, 0.1, 0.5, 1).tpot_s is None
    assert loadgen.RequestResult(True, 0.1, 0.5, 5).tpot_s == pytest.approx(0.1)
