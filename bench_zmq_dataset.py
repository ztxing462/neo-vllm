from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import zmq

try:
    from transformers import AutoTokenizer
except Exception:
    AutoTokenizer = None

_thread_local = threading.local()


def _get_socket(endpoint: str, timeout_ms: int) -> zmq.Socket:
    sock = getattr(_thread_local, "socket", None)
    if sock is not None:
        return sock
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.DEALER)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
    sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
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


def _extract_prompt(sample: dict[str, Any]) -> str:
    if isinstance(sample.get("prompt"), str):
        return sample["prompt"]

    if isinstance(sample.get("instruction"), str):
        instruction = sample.get("instruction", "")
        input_text = sample.get("input", "")
        if input_text:
            return f"{instruction}\n\n{input_text}"
        return instruction

    conv = sample.get("conversations") or sample.get("messages")
    if isinstance(conv, list):
        parts: list[str] = []
        for item in conv:
            if not isinstance(item, dict):
                continue
            role = str(item.get("from") or item.get("role") or "user")
            value = item.get("value") or item.get("content") or ""
            if not value:
                continue
            role = "user" if role in {"human", "user"} else role
            if role == "assistant":
                if parts:
                    break
                continue
            parts.append(str(value))
        if parts:
            return "\n\n".join(parts)

    for key in ("question_id", "category", "turns"):
        if isinstance(sample.get(key), str):
            return sample[key]

    raise ValueError(f"Cannot extract prompt from sample keys={list(sample.keys())[:10]}")


def _load_dataset(path: str, max_samples: int | None, shuffle: bool, seed: int) -> list[str]:
    path = os.path.expanduser(path)
    prompts: list[str] = []

    if path.endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                sample = json.loads(line)
                prompts.append(_extract_prompt(sample))
    elif path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            prompts = [_extract_prompt(x) for x in data]
        elif isinstance(data, dict):
            items = None
            for key in ("data", "items", "examples", "records"):
                if isinstance(data.get(key), list):
                    items = data[key]
                    break
            if items is None:
                raise ValueError("JSON file must be a list or contain one of: data/items/examples/records")
            prompts = [_extract_prompt(x) for x in items]
        else:
            raise ValueError("Unsupported JSON structure")
    else:
        raise ValueError("Dataset must be .json or .jsonl")

    prompts = [p.strip() for p in prompts if isinstance(p, str) and p.strip()]
    if shuffle:
        rnd = random.Random(seed)
        rnd.shuffle(prompts)
    if max_samples is not None:
        prompts = prompts[: max(0, max_samples)]
    return prompts


class TokenCounter:
    def __init__(self, tokenizer_path: str | None = None):
        self.tokenizer = None
        self.mode = "whitespace"
        if tokenizer_path and AutoTokenizer is not None:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
            self.mode = "hf"

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        return len(text.split())


def _merge_text(prev: str, new: str) -> str:
    if not new:
        return prev
    if not prev:
        return new
    if new.startswith(prev):
        return new
    return prev + new


def _recv_json(sock: zmq.Socket) -> dict[str, Any]:
    return json.loads(sock.recv().decode("utf-8"))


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


def _build_payload(
    prompt: str,
    model: str,
    protocol: str,
    max_tokens: int,
    temperature: float,
    stream: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "op": "generate",
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    if protocol == "chat":
        payload["messages"] = [{"role": "user", "content": prompt}]
    else:
        payload["prompt"] = prompt
    return payload


def _extract_piece(event: dict[str, Any], protocol: str, stream: bool) -> str:
    choices = event.get("choices", [])
    if not choices:
        return ""
    choice = choices[0]
    if stream:
        delta = choice.get("delta", {})
        if isinstance(delta, dict) and isinstance(delta.get("content"), str):
            return delta["content"]
        if isinstance(choice.get("text"), str):
            return choice["text"]
        return ""

    if protocol == "chat":
        message = choice.get("message", {})
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            return message["content"]
    if isinstance(choice.get("text"), str):
        return choice["text"]
    return ""


def _request_once(
    endpoint: str,
    prompt: str,
    model: str,
    protocol: str,
    max_tokens: int,
    temperature: float,
    timeout_ms: int,
    token_counter: TokenCounter,
    stream: bool,
) -> dict[str, Any]:
    sock = _get_socket(endpoint, timeout_ms)
    payload = _build_payload(
        prompt=prompt,
        model=model,
        protocol=protocol,
        max_tokens=max_tokens,
        temperature=temperature,
        stream=stream,
    )
    start = time.perf_counter()
    sock.send(json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    first_token_at = None
    chunks = 0
    text = ""
    prompt_tokens = token_counter.count(prompt)
    completion_tokens = 0

    if stream:
        while True:
            event = _recv_json(sock)
            if "error" in event:
                raise RuntimeError(event["error"]["message"])
            piece = _extract_piece(event, protocol=protocol, stream=True)
            if piece:
                text = _merge_text(text, piece)
                chunks += 1
                if first_token_at is None:
                    first_token_at = time.perf_counter()
            choices = event.get("choices", [])
            if choices and choices[0].get("finish_reason") is not None:
                break
        completion_tokens = token_counter.count(text)
        end = time.perf_counter()
        if first_token_at is None:
            first_token_at = end
    else:
        event = _recv_json(sock)
        end = time.perf_counter()
        if "error" in event:
            raise RuntimeError(event["error"]["message"])
        text = _extract_piece(event, protocol=protocol, stream=False)
        if text:
            chunks = 1
        usage = event.get("usage", {})
        prompt_tokens = int(usage.get("prompt_tokens", 0)) or prompt_tokens
        completion_tokens = int(usage.get("completion_tokens", 0)) or token_counter.count(text)
        first_token_at = end

    return {
        "latency_s": end - start,
        "ttft_s": first_token_at - start,
        "chunks": chunks,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prompt_preview": prompt[:120],
        "text": text,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dataset benchmark for nanoVLLM ZMQ server")
    parser.add_argument("--endpoint", type=str, default="tcp://127.0.0.1:8000")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--model", type=str, default="local-model")
    parser.add_argument("--protocol", type=str, choices=["prompt", "chat"], default="prompt")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--tokenizer", type=str, default=None, help="HF tokenizer/model path for accurate token counts")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num-requests", type=int, default=0, help="0 means use all loaded samples")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--timeout-ms", type=int, default=60000)
    parser.add_argument("--healthz-timeout", type=float, default=5.0)
    parser.add_argument("--print-samples", type=int, default=2)
    args = parser.parse_args()

    if args.healthz_timeout > 0:
        _healthz(args.endpoint, args.healthz_timeout)

    prompts = _load_dataset(args.dataset, args.max_samples, args.shuffle, args.seed)
    if not prompts:
        raise SystemExit("No valid prompts found in dataset")
    if args.num_requests > 0:
        prompts = prompts[: args.num_requests]

    token_counter = TokenCounter(args.tokenizer)

    print(
        f"Benchmarking {args.endpoint} | dataset={args.dataset} | samples={len(prompts)} | "
        f"concurrency={args.concurrency} | protocol={args.protocol} | stream={args.stream} | "
        f"tokenizer_mode={token_counter.mode}"
    )

    for i in range(min(args.warmup, len(prompts))):
        print(f"warmup {i+1}/{args.warmup} ...")
        _request_once(
            args.endpoint,
            prompts[i],
            args.model,
            args.protocol,
            args.max_tokens,
            args.temperature,
            args.timeout_ms,
            token_counter,
            args.stream,
        )

    latencies: list[float] = []
    ttft: list[float] = []
    prompt_tokens: list[int] = []
    completion_tokens: list[int] = []
    chunks_list: list[int] = []
    failures = 0
    samples: list[tuple[str, str]] = []

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [
            executor.submit(
                _request_once,
                args.endpoint,
                prompt,
                args.model,
                args.protocol,
                args.max_tokens,
                args.temperature,
                args.timeout_ms,
                token_counter,
                args.stream,
            )
            for prompt in prompts
        ]

        for idx, future in enumerate(as_completed(futures), start=1):
            try:
                result = future.result()
                latencies.append(result["latency_s"])
                ttft.append(result["ttft_s"])
                prompt_tokens.append(result["prompt_tokens"])
                completion_tokens.append(result["completion_tokens"])
                chunks_list.append(result["chunks"])
                if len(samples) < max(0, args.print_samples):
                    samples.append((result["prompt_preview"], result["text"][:240]))
            except Exception as exc:
                failures += 1
                print(f"request failed: {exc}")
            if idx % 20 == 0 or idx == len(futures):
                print(f"progress: {idx}/{len(futures)} done")

    wall = time.perf_counter() - started
    latencies.sort()
    ttft.sort()

    print("\n===== summary =====")
    print(f"completed: {len(latencies)}")
    print(f"failed:    {failures}")
    print(f"wall time: {wall:.3f}s")
    if wall > 0:
        print(f"throughput: {len(latencies) / wall:.2f} req/s")
        print(f"prompt tokens/s: {sum(prompt_tokens) / wall:.2f}")
        print(f"completion tokens/s: {sum(completion_tokens) / wall:.2f}")
        print(f"total tokens/s: {(sum(prompt_tokens) + sum(completion_tokens)) / wall:.2f}")
    if latencies:
        print(
            f"latency p50 / p95 / p99: {_percentile(latencies, 0.50):.4f}s / "
            f"{_percentile(latencies, 0.95):.4f}s / {_percentile(latencies, 0.99):.4f}s"
        )
        print(
            f"ttft    p50 / p95 / p99: {_percentile(ttft, 0.50):.4f}s / "
            f"{_percentile(ttft, 0.95):.4f}s / {_percentile(ttft, 0.99):.4f}s"
        )
        print(f"mean latency: {statistics.mean(latencies):.4f}s")
        print(f"avg prompt tokens/request: {statistics.mean(prompt_tokens):.2f}")
        print(f"avg completion tokens/request: {statistics.mean(completion_tokens):.2f}")
        print(f"avg chunks/request: {statistics.mean(chunks_list):.2f}")

    if samples:
        print("\n===== samples =====")
        for i, (prompt, text) in enumerate(samples, start=1):
            print(f"[{i}] prompt: {prompt}")
            print(f"    output: {text}")


if __name__ == "__main__":
    main()
