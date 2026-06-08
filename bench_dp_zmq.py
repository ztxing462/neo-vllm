from __future__ import annotations

import argparse
import json
import math
import statistics
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import zmq


_thread_local = threading.local()

DEFAULT_PROMPTS = [
    "用一段话解释 continuous batching 的核心收益。",
    "What is the difference between prefill and decode in LLM inference?",
    "请说明 speculative decoding 为什么不一定加速。",
    "Write a concise note about KV cache memory pressure on multi-GPU inference.",
    "简述 data parallel inference 和 tensor parallel inference 的区别。",
]


def _get_socket(endpoint: str) -> zmq.Socket:
    sock = getattr(_thread_local, "socket", None)
    if sock is not None:
        return sock
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.DEALER)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.IDENTITY, f"bench-{uuid.uuid4().hex}".encode("utf-8"))
    sock.connect(endpoint)
    _thread_local.socket = sock
    return sock


def _recv_json(sock: zmq.Socket) -> dict[str, Any]:
    return json.loads(sock.recv().decode("utf-8"))


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    rank = (len(values) - 1) * p
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return values[lo]
    w = rank - lo
    return values[lo] * (1 - w) + values[hi] * w


def _healthz(endpoint: str, timeout_s: float) -> None:
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.DEALER)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, int(timeout_s * 1000))
    sock.setsockopt(zmq.SNDTIMEO, int(timeout_s * 1000))
    sock.setsockopt(zmq.IDENTITY, f"health-{uuid.uuid4().hex}".encode("utf-8"))
    sock.connect(endpoint)
    sock.send(json.dumps({"op": "healthz"}).encode("utf-8"))
    resp = _recv_json(sock)
    sock.close(0)
    if resp.get("status") != "ok":
        raise RuntimeError(f"healthz failed: {resp}")


def _build_payload(prompt: str, model: str, max_tokens: int, temperature: float, stream: bool) -> dict[str, Any]:
    return {
        "op": "generate",
        "prompt": prompt,
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }


def _do_request(endpoint: str, prompt: str, model: str, max_tokens: int, temperature: float, stream: bool) -> dict[str, Any]:
    sock = _get_socket(endpoint)
    payload = _build_payload(prompt, model, max_tokens, temperature, stream)
    start = time.perf_counter()
    sock.send(json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    first_token_at = None
    chunks = 0
    usage: dict[str, int] = {}
    text_parts: list[str] = []

    while True:
        event = _recv_json(sock)
        if "error" in event:
            raise RuntimeError(event["error"]["message"])

        choices = event.get("choices", [])
        if not choices:
            continue
        choice = choices[0]

        if stream:
            delta = choice.get("delta", {})
            piece = delta.get("content", "")
            if piece:
                text_parts.append(piece)
                chunks += 1
                if first_token_at is None:
                    first_token_at = time.perf_counter()
            if choice.get("finish_reason") is not None:
                break
        else:
            text = choice.get("text", "")
            if text:
                text_parts.append(text)
                chunks = max(chunks, 1)
            usage = event.get("usage", {})
            if first_token_at is None:
                first_token_at = time.perf_counter()
            break

    end = time.perf_counter()
    if first_token_at is None:
        first_token_at = end

    completion_tokens = int(usage.get("completion_tokens", 0))
    if stream and completion_tokens == 0:
        completion_tokens = max(0, chunks)

    return {
        "latency_s": end - start,
        "ttft_s": first_token_at - start,
        "completion_tokens": completion_tokens,
        "text": "".join(text_parts),
        "chunks": chunks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DP benchmark for nano-vLLM ZMQ server")
    parser.add_argument("--endpoint", type=str, default="tcp://127.0.0.1:8000")
    parser.add_argument("--model", type=str, default="local-model")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.01)
    parser.add_argument("--num-requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--healthz-timeout", type=float, default=5.0)
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--print-samples", type=int, default=3)
    args = parser.parse_args()

    _healthz(args.endpoint, args.healthz_timeout)

    prompts = DEFAULT_PROMPTS if not args.prompt else [args.prompt]

    print(
        f"Benchmarking {args.endpoint} | requests={args.num_requests} | concurrency={args.concurrency} | stream={args.stream}",
        flush=True,
    )

    for i in range(max(0, args.warmup)):
        prompt = prompts[i % len(prompts)] + f" [warmup={i}]"
        print(args.temperature)
        _do_request(args.endpoint, prompt, args.model, args.max_tokens, args.temperature, args.stream)

    latencies: list[float] = []
    ttfts: list[float] = []
    completion_tokens: list[int] = []
    samples: list[str] = []
    failures = 0

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = []
        for i in range(args.num_requests):
            prompt = prompts[i % len(prompts)] + f" [req={i}]"
            futures.append(
                executor.submit(
                    _do_request,
                    args.endpoint,
                    prompt,
                    args.model,
                    args.max_tokens,
                    args.temperature,
                    args.stream,
                )
            )

        for fut in as_completed(futures):
            try:
                result = fut.result()
                latencies.append(result["latency_s"])
                ttfts.append(result["ttft_s"])
                completion_tokens.append(result["completion_tokens"])
                if len(samples) < max(0, args.print_samples):
                    samples.append(result["text"][:200])
            except Exception as exc:
                failures += 1
                print(f"request failed: {exc}")
    wall = time.perf_counter() - started

    latencies.sort()
    ttfts.sort()

    print("\n===== summary =====")
    print(f"completed: {len(latencies)}")
    print(f"failed:    {failures}")
    print(f"wall time: {wall:.4f}s")
    if wall > 0:
        print(f"throughput req/s: {len(latencies) / wall:.2f}")
        print(f"throughput tok/s: {sum(completion_tokens) / wall:.2f}")
    if latencies:
        print(
            "latency p50 / p95 / p99: "
            f"{_percentile(latencies, 0.50):.4f}s / "
            f"{_percentile(latencies, 0.95):.4f}s / "
            f"{_percentile(latencies, 0.99):.4f}s"
        )
        print(
            "ttft    p50 / p95 / p99: "
            f"{_percentile(ttfts, 0.50):.4f}s / "
            f"{_percentile(ttfts, 0.95):.4f}s / "
            f"{_percentile(ttfts, 0.99):.4f}s"
        )
        print(f"mean latency: {statistics.mean(latencies):.4f}s")
        print(f"avg completion tokens/request: {statistics.mean(completion_tokens):.2f}")
    if samples:
        print("\n===== samples =====")
        for i, sample in enumerate(samples, 1):
            print(f"[{i}] {sample}")


if __name__ == "__main__":
    main()
