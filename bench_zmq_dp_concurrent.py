#!/usr/bin/env python3
"""
High-concurrency ZMQ benchmark for nano-vLLM DP server.

Features
--------
- High concurrency with one ZMQ socket per worker thread
- Supports two request schemas:
  1) chat/messages mode
  2) legacy prompt mode
- Supports stream / non-stream
- Measures:
  - success rate
  - requests/sec
  - average / p50 / p95 / p99 latency
  - TTFT (best effort, only if stream responses expose chunks)
  - output tokens/sec (rough estimate by whitespace split unless server returns usage)

Examples
--------
# 2-GPU DP server benchmark, chat/messages protocol, non-stream
python bench_zmq_dp_concurrent.py \\
  --endpoint tcp://127.0.0.1:8000 \\
  --model local-model \\
  --protocol chat \\
  --num-requests 200 \\
  --concurrency 32 \\
  --warmup 16 \\
  --max-tokens 64

# Streaming benchmark
python bench_zmq_dp_concurrent.py \\
  --endpoint tcp://127.0.0.1:8000 \\
  --model local-model \\
  --protocol chat \\
  --stream \\
  --num-requests 200 \\
  --concurrency 32 \\
  --warmup 16 \\
  --max-tokens 64

# Legacy prompt protocol
python bench_zmq_dp_concurrent.py \\
  --endpoint tcp://127.0.0.1:8000 \\
  --model local-model \\
  --protocol prompt \\
  --num-requests 200 \\
  --concurrency 32
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import random
import statistics
import string
import threading
import time
from dataclasses import dataclass, asdict
from typing import Any

import zmq


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    if len(values) == 1:
        return values[0]
    arr = sorted(values)
    k = (len(arr) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return arr[int(k)]
    d0 = arr[f] * (c - k)
    d1 = arr[c] * (k - f)
    return d0 + d1


def estimate_tokens(text: str) -> int:
    text = (text or "").strip()
    if not text:
        return 0
    # rough fallback; if server returns usage tokens we prefer those
    return len(text.split())


def random_suffix(n: int = 8) -> str:
    return "".join(random.choice(string.ascii_lowercase + string.digits) for _ in range(n))


@dataclass
class RequestResult:
    ok: bool
    latency_s: float
    ttft_s: float | None
    output_tokens: int
    error: str | None = None
    request_id: str | None = None
    text_preview: str | None = None


class ZMQClient:
    def __init__(self, endpoint: str, timeout_ms: int = 120_000, linger_ms: int = 0) -> None:
        self.ctx = zmq.Context.instance()
        self.socket = self.ctx.socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, linger_ms)
        self.socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
        self.socket.connect(endpoint)

    def close(self) -> None:
        try:
            self.socket.close(0)
        except Exception:
            pass

    def send_json(self, payload: dict[str, Any]) -> None:
        self.socket.send_json(payload)

    def recv_json(self) -> Any:
        return self.socket.recv_json()

    def recv_raw(self) -> bytes:
        return self.socket.recv()


def build_payload(
    protocol: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    stream: bool,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any]
    if protocol == "chat":
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": stream,
        }
    elif protocol == "prompt":
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": stream,
        }
    else:
        raise ValueError(f"Unsupported protocol: {protocol}")

    if extra_body:
        payload.update(extra_body)
    return payload


def extract_text_and_tokens(obj: Any) -> tuple[str, int]:
    """
    Tries to normalize several possible server response shapes.
    """
    text = ""
    output_tokens = 0

    if isinstance(obj, str):
        text = obj
        return text, estimate_tokens(text)

    if not isinstance(obj, dict):
        return text, 0

    # common usage fields
    usage = obj.get("usage") or {}
    for k in ("completion_tokens", "output_tokens", "generated_tokens"):
        if isinstance(usage, dict) and isinstance(usage.get(k), int):
            output_tokens = usage[k]
            break

    # OpenAI-ish non-stream response
    choices = obj.get("choices")
    if isinstance(choices, list) and choices:
        choice0 = choices[0]
        if isinstance(choice0, dict):
            msg = choice0.get("message") or {}
            if isinstance(msg, dict):
                text = msg.get("content") or text
            text = choice0.get("text", text)
            delta = choice0.get("delta") or {}
            if isinstance(delta, dict):
                text = delta.get("content", text)

    # legacy fields
    for k in ("text", "content", "response", "output"):
        if k in obj and isinstance(obj[k], str):
            text = obj[k]
            break

    if not output_tokens:
        output_tokens = estimate_tokens(text)
    return text, output_tokens


def parse_stream_response(raw: Any, start_t: float) -> tuple[float | None, str, int]:
    """
    Best-effort stream parser.

    Supports:
    - list of chunk dicts
    - dict with 'chunks'
    - dict with concatenated final text
    - newline-delimited JSON string/bytes
    """
    ttft_s: float | None = None
    all_text_parts: list[str] = []
    output_tokens = 0

    def on_chunk(chunk: Any) -> None:
        nonlocal ttft_s, output_tokens
        if ttft_s is None:
            ttft_s = time.perf_counter() - start_t
        text, toks = extract_text_and_tokens(chunk)
        if text:
            all_text_parts.append(text)
        output_tokens = max(output_tokens, toks)

    if isinstance(raw, dict):
        if isinstance(raw.get("chunks"), list):
            for chunk in raw["chunks"]:
                on_chunk(chunk)
        else:
            on_chunk(raw)
    elif isinstance(raw, list):
        for chunk in raw:
            on_chunk(chunk)
    elif isinstance(raw, bytes):
        try:
            raw = raw.decode("utf-8", errors="replace")
        except Exception:
            raw = ""
    if isinstance(raw, str):
        # try newline-delimited json first
        lines = [x.strip() for x in raw.splitlines() if x.strip()]
        parsed_any = False
        for line in lines:
            line = line.removeprefix("data:").strip()
            if line == "[DONE]":
                continue
            try:
                obj = json.loads(line)
                on_chunk(obj)
                parsed_any = True
            except Exception:
                pass
        if not parsed_any and raw.strip():
            # treat as final plain text payload
            if ttft_s is None:
                ttft_s = time.perf_counter() - start_t
            all_text_parts.append(raw.strip())

    text = "".join(all_text_parts)
    if not output_tokens:
        output_tokens = estimate_tokens(text)
    return ttft_s, text, output_tokens


def run_one_request(
    client: ZMQClient,
    protocol: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    stream: bool,
    request_id: str,
    extra_body: dict[str, Any] | None = None,
) -> RequestResult:
    payload = build_payload(
        protocol=protocol,
        model=model,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        stream=stream,
        extra_body=extra_body,
    )
    payload["request_id"] = request_id

    start_t = time.perf_counter()
    try:
        client.send_json(payload)
        if stream:
            # best effort: servers vary a lot here
            try:
                raw = client.recv_json()
            except Exception:
                raw = client.recv_raw()
            ttft_s, text, output_tokens = parse_stream_response(raw, start_t)
        else:
            obj = client.recv_json()
            ttft_s = None
            text, output_tokens = extract_text_and_tokens(obj)
        end_t = time.perf_counter()
        return RequestResult(
            ok=True,
            latency_s=end_t - start_t,
            ttft_s=ttft_s,
            output_tokens=output_tokens,
            request_id=request_id,
            text_preview=(text[:120] if text else ""),
        )
    except Exception as e:
        end_t = time.perf_counter()
        return RequestResult(
            ok=False,
            latency_s=end_t - start_t,
            ttft_s=None,
            output_tokens=0,
            error=repr(e),
            request_id=request_id,
        )


def make_prompts(num_requests: int, prompt_len: int) -> list[str]:
    base_tasks = [
        "Explain continuous batching in LLM serving.",
        "Write a Python function for binary search.",
        "Summarize why data parallelism improves throughput.",
        "Explain TTFT and throughput trade-offs in inference.",
        "Describe how KV cache works in transformer decoding.",
        "Give three tips to reduce GPU memory fragmentation.",
        "Write a short answer on why int8 can be slower than fp16.",
        "Explain tensor parallelism vs data parallelism.",
    ]
    prompts = []
    for i in range(num_requests):
        base = base_tasks[i % len(base_tasks)]
        filler = " ".join(["detail"] * max(0, prompt_len - len(base.split())))
        prompts.append(f"[req-{i}] {base} {filler}".strip())
    return prompts


def worker_loop(
    worker_id: int,
    endpoint: str,
    protocol: str,
    model: str,
    tasks_q: queue.Queue[tuple[int, str] | None],
    results_q: queue.Queue[RequestResult],
    timeout_ms: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    stream: bool,
    extra_body: dict[str, Any] | None,
) -> None:
    client = ZMQClient(endpoint=endpoint, timeout_ms=timeout_ms)
    try:
        while True:
            item = tasks_q.get()
            if item is None:
                break
            idx, prompt = item
            req_id = f"w{worker_id}-r{idx}-{random_suffix(6)}"
            result = run_one_request(
                client=client,
                protocol=protocol,
                model=model,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stream=stream,
                request_id=req_id,
                extra_body=extra_body,
            )
            results_q.put(result)
    finally:
        client.close()


def summarize(results: list[RequestResult], total_wall_s: float) -> dict[str, Any]:
    ok_results = [r for r in results if r.ok]
    err_results = [r for r in results if not r.ok]
    lats = [r.latency_s for r in ok_results]
    ttfts = [r.ttft_s for r in ok_results if r.ttft_s is not None]
    total_output_tokens = sum(r.output_tokens for r in ok_results)

    summary = {
        "total_requests": len(results),
        "success_requests": len(ok_results),
        "failed_requests": len(err_results),
        "success_rate": (len(ok_results) / len(results) if results else 0.0),
        "wall_time_s": total_wall_s,
        "requests_per_s": (len(ok_results) / total_wall_s if total_wall_s > 0 else 0.0),
        "avg_latency_ms": (statistics.mean(lats) * 1000 if lats else float("nan")),
        "p50_latency_ms": (percentile(lats, 0.50) * 1000 if lats else float("nan")),
        "p95_latency_ms": (percentile(lats, 0.95) * 1000 if lats else float("nan")),
        "p99_latency_ms": (percentile(lats, 0.99) * 1000 if lats else float("nan")),
        "avg_ttft_ms": (statistics.mean(ttfts) * 1000 if ttfts else float("nan")),
        "p50_ttft_ms": (percentile(ttfts, 0.50) * 1000 if ttfts else float("nan")),
        "p95_ttft_ms": (percentile(ttfts, 0.95) * 1000 if ttfts else float("nan")),
        "total_output_tokens": total_output_tokens,
        "output_tokens_per_s": (total_output_tokens / total_wall_s if total_wall_s > 0 else 0.0),
    }
    if err_results:
        summary["sample_errors"] = [r.error for r in err_results[:5]]
    return summary


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    random.seed(args.seed)
    prompts = make_prompts(args.num_requests, args.prompt_len)

    extra_body = {}
    if args.extra_json:
        extra_body = json.loads(args.extra_json)

    # optional warmup
    if args.warmup > 0:
        warm_prompts = prompts[: min(args.warmup, len(prompts))]
        warm_client = ZMQClient(endpoint=args.endpoint, timeout_ms=args.timeout_ms)
        try:
            for i, prompt in enumerate(warm_prompts):
                _ = run_one_request(
                    client=warm_client,
                    protocol=args.protocol,
                    model=args.model,
                    prompt=prompt,
                    max_tokens=min(args.max_tokens, 32),
                    temperature=args.temperature,
                    top_p=args.top_p,
                    stream=args.stream,
                    request_id=f"warm-{i}-{random_suffix(4)}",
                    extra_body=extra_body,
                )
        finally:
            warm_client.close()

    tasks_q: queue.Queue[tuple[int, str] | None] = queue.Queue()
    results_q: queue.Queue[RequestResult] = queue.Queue()

    for i, prompt in enumerate(prompts):
        tasks_q.put((i, prompt))
    for _ in range(args.concurrency):
        tasks_q.put(None)

    threads = []
    start_t = time.perf_counter()
    for wid in range(args.concurrency):
        t = threading.Thread(
            target=worker_loop,
            args=(
                wid,
                args.endpoint,
                args.protocol,
                args.model,
                tasks_q,
                results_q,
                args.timeout_ms,
                args.max_tokens,
                args.temperature,
                args.top_p,
                args.stream,
                extra_body,
            ),
            daemon=True,
        )
        t.start()
        threads.append(t)

    results: list[RequestResult] = []
    while len(results) < args.num_requests:
        results.append(results_q.get())

    for t in threads:
        t.join()

    total_wall_s = time.perf_counter() - start_t
    summary = summarize(results, total_wall_s)
    return {
        "config": vars(args),
        "summary": summary,
        "sample_results": [asdict(r) for r in results[: min(5, len(results))]],
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="High-concurrency ZMQ benchmark for DP server")
    p.add_argument("--endpoint", type=str, required=True, help="ZMQ endpoint, e.g. tcp://127.0.0.1:8000")
    p.add_argument("--model", type=str, default="local-model")
    p.add_argument("--protocol", type=str, choices=["chat", "prompt"], default="chat")
    p.add_argument("--stream", action="store_true")
    p.add_argument("--num-requests", type=int, default=200)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--warmup", type=int, default=16)
    p.add_argument("--prompt-len", type=int, default=24, help="approximate prompt length in words")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--timeout-ms", type=int, default=120000)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--extra-json", type=str, default="", help="extra JSON body to merge into each request")
    p.add_argument("--save-json", type=str, default="", help="optional path to save results JSON")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    result = run_benchmark(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.save_json:
        out_path = os.path.abspath(args.save_json)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\nSaved results to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
