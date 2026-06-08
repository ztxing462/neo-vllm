#!/usr/bin/env python3
"""
Unified launcher for the main online/ZMQ benchmark scenarios.

This mirrors bench_suite.py on the offline side and provides one consistent
entrypoint for the most common online benchmarks:

- basic concurrent prompt benchmark
- DP-oriented prompt benchmark with healthz check
- high-concurrency prompt/chat benchmark
- dataset-driven online benchmark
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent


def _run(cmd: list[str], dry_run: bool) -> int:
    print(f"$ {shlex.join(cmd)}", flush=True)
    if dry_run:
        return 0
    completed = subprocess.run(cmd, check=False)
    return int(completed.returncode)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified launcher for nano-vllm-plus online benchmark scenarios."
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used to launch the underlying benchmark script.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved command without executing it.",
    )
    subparsers = parser.add_subparsers(dest="scenario", required=True)

    basic = subparsers.add_parser(
        "basic",
        help="Run the basic concurrent online benchmark against the ZMQ server.",
    )
    basic.add_argument("--endpoint", default="tcp://127.0.0.1:8000")
    basic.add_argument("--model", default="local-model")
    basic.add_argument(
        "--prompt",
        default="Write a short paragraph about speculative decoding.",
    )
    basic.add_argument("--max-tokens", type=int, default=64)
    basic.add_argument("--temperature", type=float, default=0.7)
    basic.add_argument("--num-requests", type=int, default=100)
    basic.add_argument("--concurrency", type=int, default=16)
    basic.add_argument("--warmup", type=int, default=5)
    basic.add_argument("--stream", action="store_true")
    basic.add_argument("--print-samples", type=int, default=0)

    dp = subparsers.add_parser(
        "dp",
        help="Run the DP-oriented online benchmark with prompt rotation and healthz.",
    )
    dp.add_argument("--endpoint", default="tcp://127.0.0.1:8000")
    dp.add_argument("--model", default="local-model")
    dp.add_argument("--max-tokens", type=int, default=64)
    dp.add_argument("--temperature", type=float, default=0.01)
    dp.add_argument("--num-requests", type=int, default=100)
    dp.add_argument("--concurrency", type=int, default=16)
    dp.add_argument("--warmup", type=int, default=10)
    dp.add_argument("--stream", action="store_true")
    dp.add_argument("--healthz-timeout", type=float, default=5.0)
    dp.add_argument("--prompt", default="")
    dp.add_argument("--print-samples", type=int, default=3)

    concurrent = subparsers.add_parser(
        "concurrent",
        help="Run the high-concurrency prompt/chat online benchmark.",
    )
    concurrent.add_argument("--endpoint", required=True)
    concurrent.add_argument("--model", default="local-model")
    concurrent.add_argument("--protocol", choices=["chat", "prompt"], default="chat")
    concurrent.add_argument("--stream", action="store_true")
    concurrent.add_argument("--num-requests", type=int, default=200)
    concurrent.add_argument("--concurrency", type=int, default=32)
    concurrent.add_argument("--warmup", type=int, default=16)
    concurrent.add_argument("--prompt-len", type=int, default=24)
    concurrent.add_argument("--max-tokens", type=int, default=64)
    concurrent.add_argument("--temperature", type=float, default=0.0)
    concurrent.add_argument("--top-p", type=float, default=1.0)
    concurrent.add_argument("--timeout-ms", type=int, default=120000)
    concurrent.add_argument("--seed", type=int, default=1234)
    concurrent.add_argument("--extra-json", default="")
    concurrent.add_argument("--save-json", default="")

    dataset = subparsers.add_parser(
        "dataset",
        help="Run the dataset-driven online benchmark against the ZMQ server.",
    )
    dataset.add_argument("--endpoint", default="tcp://127.0.0.1:8000")
    dataset.add_argument("--dataset", required=True)
    dataset.add_argument("--model", default="local-model")
    dataset.add_argument("--protocol", choices=["prompt", "chat"], default="prompt")
    dataset.add_argument("--stream", action="store_true")
    dataset.add_argument("--tokenizer", default=None)
    dataset.add_argument("--max-samples", type=int, default=200)
    dataset.add_argument("--shuffle", action="store_true")
    dataset.add_argument("--seed", type=int, default=42)
    dataset.add_argument("--max-tokens", type=int, default=64)
    dataset.add_argument("--temperature", type=float, default=0.0)
    dataset.add_argument("--num-requests", type=int, default=0)
    dataset.add_argument("--concurrency", type=int, default=16)
    dataset.add_argument("--warmup", type=int, default=0)
    dataset.add_argument("--timeout-ms", type=int, default=60000)
    dataset.add_argument("--healthz-timeout", type=float, default=5.0)
    dataset.add_argument("--print-samples", type=int, default=2)

    return parser


def _handle_basic(args: argparse.Namespace) -> int:
    cmd = [
        args.python,
        str(REPO_ROOT / "bench_zmq.py"),
        "--endpoint",
        args.endpoint,
        "--model",
        args.model,
        "--prompt",
        args.prompt,
        "--max-tokens",
        str(args.max_tokens),
        "--temperature",
        str(args.temperature),
        "--num-requests",
        str(args.num_requests),
        "--concurrency",
        str(args.concurrency),
        "--warmup",
        str(args.warmup),
        "--print-samples",
        str(args.print_samples),
    ]
    if args.stream:
        cmd.append("--stream")
    return _run(cmd, args.dry_run)


def _handle_dp(args: argparse.Namespace) -> int:
    cmd = [
        args.python,
        str(REPO_ROOT / "bench_dp_zmq.py"),
        "--endpoint",
        args.endpoint,
        "--model",
        args.model,
        "--max-tokens",
        str(args.max_tokens),
        "--temperature",
        str(args.temperature),
        "--num-requests",
        str(args.num_requests),
        "--concurrency",
        str(args.concurrency),
        "--warmup",
        str(args.warmup),
        "--healthz-timeout",
        str(args.healthz_timeout),
        "--prompt",
        args.prompt,
        "--print-samples",
        str(args.print_samples),
    ]
    if args.stream:
        cmd.append("--stream")
    return _run(cmd, args.dry_run)


def _handle_concurrent(args: argparse.Namespace) -> int:
    cmd = [
        args.python,
        str(REPO_ROOT / "bench_zmq_dp_concurrent.py"),
        "--endpoint",
        args.endpoint,
        "--model",
        args.model,
        "--protocol",
        args.protocol,
        "--num-requests",
        str(args.num_requests),
        "--concurrency",
        str(args.concurrency),
        "--warmup",
        str(args.warmup),
        "--prompt-len",
        str(args.prompt_len),
        "--max-tokens",
        str(args.max_tokens),
        "--temperature",
        str(args.temperature),
        "--top-p",
        str(args.top_p),
        "--timeout-ms",
        str(args.timeout_ms),
        "--seed",
        str(args.seed),
    ]
    if args.stream:
        cmd.append("--stream")
    if args.extra_json:
        cmd.extend(["--extra-json", args.extra_json])
    if args.save_json:
        cmd.extend(["--save-json", args.save_json])
    return _run(cmd, args.dry_run)


def _handle_dataset(args: argparse.Namespace) -> int:
    cmd = [
        args.python,
        str(REPO_ROOT / "bench_zmq_dataset.py"),
        "--endpoint",
        args.endpoint,
        "--dataset",
        args.dataset,
        "--model",
        args.model,
        "--protocol",
        args.protocol,
        "--max-samples",
        str(args.max_samples),
        "--seed",
        str(args.seed),
        "--max-tokens",
        str(args.max_tokens),
        "--temperature",
        str(args.temperature),
        "--num-requests",
        str(args.num_requests),
        "--concurrency",
        str(args.concurrency),
        "--warmup",
        str(args.warmup),
        "--timeout-ms",
        str(args.timeout_ms),
        "--healthz-timeout",
        str(args.healthz_timeout),
        "--print-samples",
        str(args.print_samples),
    ]
    if args.tokenizer:
        cmd.extend(["--tokenizer", args.tokenizer])
    if args.stream:
        cmd.append("--stream")
    if args.shuffle:
        cmd.append("--shuffle")
    return _run(cmd, args.dry_run)


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    handlers = {
        "basic": _handle_basic,
        "dp": _handle_dp,
        "concurrent": _handle_concurrent,
        "dataset": _handle_dataset,
    }
    return handlers[args.scenario](args)


if __name__ == "__main__":
    raise SystemExit(main())
