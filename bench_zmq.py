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


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    rank = (len(values) - 1) * p
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return values[low]
    weight = rank - low
    return values[low] * (1 - weight) + values[high] * weight


def _stream_request(endpoint: str, prompt: str, model: str, max_tokens: int, temperature: float) -> dict[str, Any]:
    sock = _get_socket(endpoint)
    payload = {
        "op": "generate",
        "prompt": prompt,
        "stream": True,
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    start = time.perf_counter()
    sock.send(json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    first_token_at = None
    chunks = 0
    completion_text = []
    while True:
        event = json.loads(sock.recv().decode("utf-8"))
        if "error" in event:
            raise RuntimeError(event["error"]["message"])
        choice = event["choices"][0]
        delta = choice.get("delta", {})
        piece = delta.get("content", "")
        if piece:
            completion_text.append(piece)
            chunks += 1
            if first_token_at is None:
                first_token_at = time.perf_counter()
        if choice.get("finish_reason") is not None:
            break

    end = time.perf_counter()
    if first_token_at is None:
        first_token_at = end
    return {
        "latency_s": end - start,
        "ttft_s": first_token_at - start,
        "chunks": chunks,
        "text": "".join(completion_text),
    }


def _nonstream_request(endpoint: str, prompt: str, model: str, max_tokens: int, temperature: float) -> dict[str, Any]:
    sock = _get_socket(endpoint)
    payload = {
        "op": "generate",
        "prompt": prompt,
        "stream": False,
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    start = time.perf_counter()
    sock.send(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    event = json.loads(sock.recv().decode("utf-8"))
    end = time.perf_counter()
    if "error" in event:
        raise RuntimeError(event["error"]["message"])
    usage = event.get("usage", {})
    choices = event.get("choices", [])
    text = choices[0].get("text", "") if choices else ""
    return {
        "latency_s": end - start,
        "ttft_s": end - start,
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "total_tokens": int(usage.get("total_tokens", 0)),
        "text": text,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrent benchmark for nanoVLLM ZMQ server")
    parser.add_argument("--endpoint", type=str, default="tcp://127.0.0.1:8000")
    parser.add_argument("--model", type=str, default="local-model")
    parser.add_argument("--prompt", type=str, default="Write a short paragraph about speculative decoding.")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--num-requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--print-samples", type=int, default=0)
    args = parser.parse_args()

    request_fn = _stream_request if args.stream else _nonstream_request

    print(
        f"Benchmarking {args.endpoint} | requests={args.num_requests} | concurrency={args.concurrency} | stream={args.stream}",
        flush=True,
    )

    warmup_count = max(0, args.warmup)
    for i in range(warmup_count):
        print(f"warmup {i + 1}/{warmup_count}...", flush=True)
        request_fn(args.endpoint, args.prompt, args.model, args.max_tokens, args.temperature)

    print("submitting benchmark requests...", flush=True)

    latencies: list[float] = []
    ttfb: list[float] = []
    completion_tokens: list[int] = []
    samples: list[str] = []
    started = time.perf_counter()
    failures = 0

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [
            executor.submit(
                request_fn,
                args.endpoint,
                f"{args.prompt} [req={i}]",
                args.model,
                args.max_tokens,
                args.temperature,
            )
            for i in range(args.num_requests)
        ]
        for future in as_completed(futures):
            try:
                result = future.result()
                latencies.append(result["latency_s"])
                ttfb.append(result["ttft_s"])
                if not args.stream:
                    completion_tokens.append(result["completion_tokens"])
                if len(samples) < max(0, args.print_samples):
                    samples.append(result.get("text", ""))
            except Exception as exc:
                failures += 1
                print(f"request failed: {exc}")

    wall = time.perf_counter() - started
    latencies.sort()
    ttfb.sort()

    print("\n===== summary =====")
    print(f"completed: {len(latencies)}")
    print(f"failed:    {failures}")
    print(f"wall time: {wall:.3f}s")
    if wall > 0:
        print(f"throughput: {len(latencies) / wall:.2f} req/s")
    if latencies:
        print(f"latency p50 / p95 / p99: {_percentile(latencies, 0.50):.4f}s / {_percentile(latencies, 0.95):.4f}s / {_percentile(latencies, 0.99):.4f}s")
        print(f"ttft    p50 / p95 / p99: {_percentile(ttfb, 0.50):.4f}s / {_percentile(ttfb, 0.95):.4f}s / {_percentile(ttfb, 0.99):.4f}s")
        print(f"mean latency: {statistics.mean(latencies):.4f}s")
    if completion_tokens and wall > 0:
        total_completion_tokens = sum(completion_tokens)
        print(f"completion tokens/s: {total_completion_tokens / wall:.2f}")
        print(f"avg completion tokens/request: {statistics.mean(completion_tokens):.2f}")
    if samples:
        print("\n===== samples =====")
        for i, text in enumerate(samples, start=1):
            print(f"[{i}] {text[:200]}")


if __name__ == "__main__":
    main()
