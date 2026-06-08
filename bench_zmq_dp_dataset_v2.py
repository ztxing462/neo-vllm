#!/usr/bin/env python3
"""
Dataset-driven high-concurrency ZMQ benchmark for nano-vLLM DP server.

Supports:
- JSONL / JSON dataset input
- prompt field OR messages field OR turns field
- chat/messages protocol OR legacy prompt protocol
- stream / non-stream
- throughput / latency / TTFT stats
- optional save-json

Special support for records like:
{"question_id": 1, "category": "code", "turns": ["Please help me ..."]}

Examples
--------
# JSONL with turns field
python bench_zmq_dp_dataset_v2.py \
  --endpoint tcp://127.0.0.1:8000 \
  --model local-model \
  --dataset /path/to/data.jsonl \
  --dataset-format jsonl \
  --protocol chat \
  --turns-field turns \
  --turn-index 0 \
  --num-requests 200 \
  --concurrency 32

# JSONL with turns field, prompt protocol
python bench_zmq_dp_dataset_v2.py \
  --endpoint tcp://127.0.0.1:8000 \
  --model local-model \
  --dataset /path/to/data.jsonl \
  --dataset-format jsonl \
  --protocol prompt \
  --turns-field turns \
  --turn-index 0 \
  --num-requests 200 \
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
from pathlib import Path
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
    return arr[f] * (c - k) + arr[c] * (k - f)


def estimate_tokens(text: str) -> int:
    text = (text or "").strip()
    return len(text.split()) if text else 0


def random_suffix(n: int = 8) -> str:
    alphabet = string.ascii_lowercase + string.digits
    return "".join(random.choice(alphabet) for _ in range(n))


@dataclass
class Sample:
    prompt: str | None = None
    messages: list[dict[str, Any]] | None = None
    answer: Any = None
    meta: dict[str, Any] | None = None


@dataclass
class RequestResult:
    ok: bool
    latency_s: float
    ttft_s: float | None
    output_tokens: int
    speculative_proposed: int = 0
    speculative_accepted: int = 0
    speculative_acceptance_rate: float | None = None
    error: str | None = None
    request_id: str | None = None
    sample_index: int | None = None
    text_preview: str | None = None
    meta: dict[str, Any] | None = None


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


def normalize_messages(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError("messages field must be a list")
    out: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("each message must be a dict")
        role = item.get("role", "user")
        content = item.get("content", "")
        out.append({"role": role, "content": content})
    return out


def extract_turn_prompt(row: dict[str, Any], turns_field: str, turn_index: int) -> str | None:
    turns = row.get(turns_field)
    if turns is None:
        return None
    if not isinstance(turns, list) or not turns:
        raise ValueError(f"'{turns_field}' must be a non-empty list")
    if turn_index < 0 or turn_index >= len(turns):
        raise ValueError(
            f"turn_index={turn_index} out of range for '{turns_field}' with length {len(turns)}"
        )
    value = turns[turn_index]
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        # tolerate chat-like turn entries
        if "content" in value:
            return str(value["content"])
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def load_jsonl(path: Path) -> list[Any]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at line {lineno}: {e}") from e
    return rows


def load_json(path: Path) -> list[Any]:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for key in ("data", "items", "examples", "records"):
            if isinstance(obj.get(key), list):
                return obj[key]
    raise ValueError("JSON dataset must be a list, or a dict containing one of: data/items/examples/records")


def make_samples(
    rows: list[Any],
    prompt_field: str,
    messages_field: str,
    turns_field: str,
    turn_index: int,
    answer_field: str,
    system_prompt: str,
) -> list[Sample]:
    samples: list[Sample] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Dataset row {idx} is not a JSON object")

        prompt = None
        messages = None

        if messages_field and messages_field in row and row[messages_field] is not None:
            messages = normalize_messages(row[messages_field])
        elif turns_field and turns_field in row and row[turns_field] is not None:
            prompt = extract_turn_prompt(row, turns_field, turn_index)
        elif prompt_field and prompt_field in row and row[prompt_field] is not None:
            prompt = str(row[prompt_field])
        else:
            for key in ("prompt", "instruction", "question", "input", "text"):
                if key in row and row[key] is not None:
                    prompt = str(row[key])
                    break

        if messages is None and prompt is None:
            raise ValueError(
                f"Dataset row {idx} has neither usable '{prompt_field}', '{messages_field}', nor '{turns_field}' "
                "and no common fallback prompt field"
            )

        if messages is None and system_prompt:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt or ""},
            ]

        answer = row.get(answer_field) if answer_field else None
        meta = dict(row)
        samples.append(Sample(prompt=prompt, messages=messages, answer=answer, meta=meta))
    return samples


def extract_text_and_tokens(obj: Any) -> tuple[str, int]:
    text = ""
    output_tokens = 0

    if isinstance(obj, str):
        return obj, estimate_tokens(obj)
    if not isinstance(obj, dict):
        return text, 0

    usage = obj.get("usage") or {}
    if isinstance(usage, dict):
        for key in ("completion_tokens", "output_tokens", "generated_tokens"):
            if isinstance(usage.get(key), int):
                output_tokens = usage[key]
                break

    choices = obj.get("choices")
    if isinstance(choices, list) and choices:
        c0 = choices[0]
        if isinstance(c0, dict):
            msg = c0.get("message") or {}
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                text = msg["content"]
            if isinstance(c0.get("text"), str):
                text = c0["text"]
            delta = c0.get("delta") or {}
            if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                text = delta["content"]

    for key in ("text", "content", "response", "output"):
        if isinstance(obj.get(key), str):
            text = obj[key]
            break

    if not output_tokens:
        output_tokens = estimate_tokens(text)
    return text, output_tokens


def extract_speculative_stats(obj: Any) -> tuple[int, int, float | None]:
    if not isinstance(obj, dict):
        return 0, 0, None

    def _from_payload(payload: Any) -> tuple[int, int] | None:
        if not isinstance(payload, dict):
            return None
        proposed = payload.get("proposed")
        accepted = payload.get("accepted")
        if not isinstance(proposed, int) or not isinstance(accepted, int):
            return None
        return proposed, accepted

    usage = obj.get("usage") or {}
    if isinstance(usage, dict):
        usage_spec = _from_payload(usage.get("speculative"))
        if usage_spec is not None:
            proposed, accepted = usage_spec
            rate = (accepted / proposed) if proposed > 0 else None
            return proposed, accepted, rate

    total_proposed = 0
    total_accepted = 0
    found = False
    choices = obj.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            choice_spec = _from_payload(choice.get("speculative"))
            if choice_spec is None:
                continue
            proposed, accepted = choice_spec
            total_proposed += proposed
            total_accepted += accepted
            found = True

    if not found:
        return 0, 0, None

    rate = (total_accepted / total_proposed) if total_proposed > 0 else None
    return total_proposed, total_accepted, rate


def parse_stream_response(raw: Any, start_t: float) -> tuple[float | None, str, int, int, int, float | None]:
    ttft_s: float | None = None
    text_parts: list[str] = []
    output_tokens = 0
    speculative_proposed = 0
    speculative_accepted = 0

    def on_chunk(chunk: Any) -> None:
        nonlocal ttft_s, output_tokens, speculative_proposed, speculative_accepted
        if ttft_s is None:
            ttft_s = time.perf_counter() - start_t
        text, toks = extract_text_and_tokens(chunk)
        if text:
            text_parts.append(text)
        output_tokens = max(output_tokens, toks)
        proposed, accepted, _ = extract_speculative_stats(chunk)
        speculative_proposed = max(speculative_proposed, proposed)
        speculative_accepted = max(speculative_accepted, accepted)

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
            if ttft_s is None:
                ttft_s = time.perf_counter() - start_t
            text_parts.append(raw.strip())

    text = "".join(text_parts)
    if not output_tokens:
        output_tokens = estimate_tokens(text)
    acceptance_rate = (
        speculative_accepted / speculative_proposed
        if speculative_proposed > 0
        else None
    )
    return ttft_s, text, output_tokens, speculative_proposed, speculative_accepted, acceptance_rate


def build_payload(
    protocol: str,
    model: str,
    sample: Sample,
    max_tokens: int,
    temperature: float,
    top_p: float,
    stream: bool,
    extra_body: dict[str, Any] | None,
) -> dict[str, Any]:
    if protocol == "chat":
        if sample.messages is not None:
            messages = sample.messages
        else:
            messages = [{"role": "user", "content": sample.prompt or ""}]
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": stream,
        }
    elif protocol == "prompt":
        prompt = sample.prompt
        if prompt is None and sample.messages is not None:
            parts = []
            for m in sample.messages:
                role = m.get("role", "user")
                content = m.get("content", "")
                parts.append(f"{role}: {content}")
            prompt = "\n".join(parts)
        payload = {
            "model": model,
            "prompt": prompt or "",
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


def run_one_request(
    client: ZMQClient,
    protocol: str,
    model: str,
    sample: Sample,
    sample_index: int,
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
        sample=sample,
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
            try:
                raw = client.recv_json()
            except Exception:
                raw = client.recv_raw()
            (
                ttft_s,
                text,
                output_tokens,
                speculative_proposed,
                speculative_accepted,
                speculative_acceptance_rate,
            ) = parse_stream_response(raw, start_t)
        else:
            obj = client.recv_json()
            ttft_s = None
            text, output_tokens = extract_text_and_tokens(obj)
            (
                speculative_proposed,
                speculative_accepted,
                speculative_acceptance_rate,
            ) = extract_speculative_stats(obj)
        end_t = time.perf_counter()
        return RequestResult(
            ok=True,
            latency_s=end_t - start_t,
            ttft_s=ttft_s,
            output_tokens=output_tokens,
            speculative_proposed=speculative_proposed,
            speculative_accepted=speculative_accepted,
            speculative_acceptance_rate=speculative_acceptance_rate,
            request_id=request_id,
            sample_index=sample_index,
            text_preview=text[:120] if text else "",
            meta=sample.meta,
        )
    except Exception as e:
        end_t = time.perf_counter()
        return RequestResult(
            ok=False,
            latency_s=end_t - start_t,
            ttft_s=None,
            output_tokens=0,
            speculative_proposed=0,
            speculative_accepted=0,
            speculative_acceptance_rate=None,
            error=repr(e),
            request_id=request_id,
            sample_index=sample_index,
            meta=sample.meta,
        )


def worker_loop(
    worker_id: int,
    endpoint: str,
    protocol: str,
    model: str,
    tasks_q: queue.Queue[tuple[int, Sample] | None],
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
            sample_index, sample = item
            req_id = f"w{worker_id}-s{sample_index}-{random_suffix(6)}"
            result = run_one_request(
                client=client,
                protocol=protocol,
                model=model,
                sample=sample,
                sample_index=sample_index,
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
    total_speculative_proposed = sum(r.speculative_proposed for r in ok_results)
    total_speculative_accepted = sum(r.speculative_accepted for r in ok_results)
    speculative_acceptance_rate = (
        total_speculative_accepted / total_speculative_proposed
        if total_speculative_proposed > 0
        else None
    )

    out = {
        "total_requests": len(results),
        "success_requests": len(ok_results),
        "failed_requests": len(err_results),
        "success_rate": len(ok_results) / len(results) if results else 0.0,
        "wall_time_s": total_wall_s,
        "requests_per_s": len(ok_results) / total_wall_s if total_wall_s > 0 else 0.0,
        "avg_latency_ms": statistics.mean(lats) * 1000 if lats else float("nan"),
        "p50_latency_ms": percentile(lats, 0.50) * 1000 if lats else float("nan"),
        "p95_latency_ms": percentile(lats, 0.95) * 1000 if lats else float("nan"),
        "p99_latency_ms": percentile(lats, 0.99) * 1000 if lats else float("nan"),
        "avg_ttft_ms": statistics.mean(ttfts) * 1000 if ttfts else float("nan"),
        "p50_ttft_ms": percentile(ttfts, 0.50) * 1000 if ttfts else float("nan"),
        "p95_ttft_ms": percentile(ttfts, 0.95) * 1000 if ttfts else float("nan"),
        "total_output_tokens": total_output_tokens,
        "output_tokens_per_s": total_output_tokens / total_wall_s if total_wall_s > 0 else 0.0,
        "total_speculative_proposed": total_speculative_proposed,
        "total_speculative_accepted": total_speculative_accepted,
        "speculative_acceptance_rate": speculative_acceptance_rate,
    }
    if err_results:
        out["sample_errors"] = [r.error for r in err_results[:5]]
    return out


def sample_dataset(
    samples: list[Sample],
    num_requests: int,
    shuffle: bool,
    seed: int,
) -> list[Sample]:
    if not samples:
        raise ValueError("Dataset is empty")
    indices = list(range(len(samples)))
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(indices)

    selected: list[Sample] = []
    if num_requests <= len(indices):
        for idx in indices[:num_requests]:
            selected.append(samples[idx])
    else:
        for i in range(num_requests):
            selected.append(samples[indices[i % len(indices)]])
    return selected


def load_dataset(args: argparse.Namespace) -> list[Sample]:
    path = Path(args.dataset)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if args.dataset_format.lower() == "jsonl":
        rows = load_jsonl(path)
    elif args.dataset_format.lower() == "json":
        rows = load_json(path)
    else:
        raise ValueError(f"Unsupported dataset format: {args.dataset_format}")

    return make_samples(
        rows=rows,
        prompt_field=args.prompt_field,
        messages_field=args.messages_field,
        turns_field=args.turns_field,
        turn_index=args.turn_index,
        answer_field=args.answer_field,
        system_prompt=args.system_prompt,
    )


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    random.seed(args.seed)
    all_samples = load_dataset(args)
    selected_samples = sample_dataset(
        samples=all_samples,
        num_requests=args.num_requests,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    indexed_samples = list(enumerate(selected_samples))
    extra_body = json.loads(args.extra_json) if args.extra_json else {}

    if args.warmup > 0:
        warm_client = ZMQClient(endpoint=args.endpoint, timeout_ms=args.timeout_ms)
        try:
            for sample_index, sample in indexed_samples[: min(args.warmup, len(indexed_samples))]:
                _ = run_one_request(
                    client=warm_client,
                    protocol=args.protocol,
                    model=args.model,
                    sample=sample,
                    sample_index=sample_index,
                    max_tokens=min(args.max_tokens, 32),
                    temperature=args.temperature,
                    top_p=args.top_p,
                    stream=args.stream,
                    request_id=f"warm-{sample_index}-{random_suffix(4)}",
                    extra_body=extra_body,
                )
        finally:
            warm_client.close()

    tasks_q: queue.Queue[tuple[int, Sample] | None] = queue.Queue()
    results_q: queue.Queue[RequestResult] = queue.Queue()

    for item in indexed_samples:
        tasks_q.put(item)
    for _ in range(args.concurrency):
        tasks_q.put(None)

    threads = []
    start_t = time.perf_counter()
    for worker_id in range(args.concurrency):
        t = threading.Thread(
            target=worker_loop,
            args=(
                worker_id,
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
    while len(results) < len(indexed_samples):
        results.append(results_q.get())

    for t in threads:
        t.join()

    total_wall_s = time.perf_counter() - start_t
    return {
        "config": vars(args),
        "dataset_size": len(all_samples),
        "benchmark_size": len(indexed_samples),
        "summary": summarize(results, total_wall_s),
        "sample_results": [asdict(r) for r in results[: min(5, len(results))]],
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Dataset-driven high-concurrency ZMQ benchmark for DP server")
    p.add_argument("--endpoint", type=str, required=True, help="ZMQ endpoint, e.g. tcp://127.0.0.1:8000")
    p.add_argument("--model", type=str, default="local-model")
    p.add_argument("--dataset", type=str, required=True, help="Path to JSONL/JSON dataset")
    p.add_argument("--dataset-format", type=str, choices=["jsonl", "json"], default="jsonl")
    p.add_argument("--protocol", type=str, choices=["chat", "prompt"], default="chat")
    p.add_argument("--prompt-field", type=str, default="prompt")
    p.add_argument("--messages-field", type=str, default="messages")
    p.add_argument("--turns-field", type=str, default="turns")
    p.add_argument("--turn-index", type=int, default=0, help="Which turn in 'turns' to use as the prompt")
    p.add_argument("--answer-field", type=str, default="")
    p.add_argument("--system-prompt", type=str, default="")
    p.add_argument("--stream", action="store_true")
    p.add_argument("--num-requests", type=int, default=200)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--warmup", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--timeout-ms", type=int, default=120000)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--extra-json", type=str, default="", help="Extra JSON body merged into each request")
    p.add_argument("--save-json", type=str, default="", help="Optional path to save results JSON")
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
