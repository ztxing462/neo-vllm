#!/usr/bin/env python3
"""
Local benchmark for nano-vLLM DP/TP configurations on a single machine.

This script is intended for validating and stress testing executor changes
without introducing server or network overhead. It talks to `nanovllm.LLM`
directly, so the measured time mainly reflects:

- model loading / warmup after startup
- scheduler + executor behavior
- DP/TP parallel execution
- generation throughput on local GPUs

Recommended 4-GPU examples
--------------------------
Benchmark the new DP+TP path on 4 GPUs with 2 DP replicas x 2 TP ranks:

python3 bench_local_dp_tp.py \
  --model /path/to/model \
  --gpu-ids 0,1,2,3 \
  --data-parallel-size 2 \
  --tensor-parallel-size 2 \
  --num-requests 128 \
  --input-len 512 \
  --output-len 128

Compare against pure TP on the same 4 GPUs:

python3 bench_local_dp_tp.py \
  --model /path/to/model \
  --gpu-ids 0,1,2,3 \
  --data-parallel-size 1 \
  --tensor-parallel-size 4 \
  --num-requests 128 \
  --input-len 512 \
  --output-len 128
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
from dataclasses import asdict, dataclass
from typing import Any

from nanovllm.sampling_params import SamplingParams


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    if len(values) == 1:
        return values[0]
    arr = sorted(values)
    rank = (len(arr) - 1) * p
    lo = int(rank)
    hi = min(lo + 1, len(arr) - 1)
    frac = rank - lo
    return arr[lo] * (1.0 - frac) + arr[hi] * frac


def parse_gpu_ids(raw: str) -> list[int]:
    raw = raw.strip()
    if not raw:
        return []
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def build_prompt_token_ids(
    num_requests: int,
    input_len: int,
    input_len_jitter: int,
    vocab_upper_bound: int,
    seed: int,
) -> tuple[list[list[int]], list[int]]:
    """
    Build synthetic token-id prompts.

    We intentionally use token IDs instead of text prompts so the benchmark
    focuses on the inference stack rather than tokenizer overhead.
    """
    rng = random.Random(seed)
    prompts: list[list[int]] = []
    lengths: list[int] = []
    low = 100
    high = max(low + 1, vocab_upper_bound - 1)

    for _ in range(num_requests):
        jitter = rng.randint(-input_len_jitter, input_len_jitter) if input_len_jitter > 0 else 0
        length = max(1, input_len + jitter)
        prompt = [rng.randint(low, high) for _ in range(length)]
        prompts.append(prompt)
        lengths.append(length)

    return prompts, lengths


def _extract_humaneval_prompt(sample: dict[str, Any]) -> str:
    turns = sample.get("turns")
    if isinstance(turns, list):
        for turn in turns:
            if turn is None:
                continue
            prompt = str(turn).strip()
            if prompt:
                return prompt

    for key in ("prompt", "instruction", "question", "text"):
        value = sample.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    raise ValueError(f"Cannot extract HumanEval prompt from keys={list(sample.keys())[:10]}")


def load_humaneval_prompts(
    dataset_path: str,
    num_requests: int,
    shuffle: bool,
    seed: int,
    tokenizer,
) -> tuple[list[str], list[int], list[Any]]:
    dataset_path = os.path.expanduser(dataset_path)
    rows: list[dict[str, Any]] = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    prompts_with_meta: list[tuple[Any, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            prompt = _extract_humaneval_prompt(row)
        except Exception:
            continue
        sample_id = row.get("task_id") or row.get("question_id") or row.get("id") or len(prompts_with_meta)
        prompts_with_meta.append((sample_id, prompt))

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(prompts_with_meta)

    prompts_with_meta = prompts_with_meta[: max(0, num_requests)]
    if not prompts_with_meta:
        raise ValueError(f"No usable prompts found in HumanEval dataset: {dataset_path}")

    sample_ids = [sample_id for sample_id, _ in prompts_with_meta]
    prompts = [prompt for _, prompt in prompts_with_meta]
    prompt_lengths = [
        len(tokenizer.encode(prompt, add_special_tokens=False))
        for prompt in prompts
    ]
    return prompts, prompt_lengths, sample_ids


def build_sampling_params(
    num_requests: int,
    output_len: int,
    output_len_jitter: int,
    temperature: float,
    ignore_eos: bool,
    seed: int,
) -> tuple[list[SamplingParams], list[int]]:
    rng = random.Random(seed + 1)
    params: list[SamplingParams] = []
    lengths: list[int] = []

    for _ in range(num_requests):
        jitter = rng.randint(-output_len_jitter, output_len_jitter) if output_len_jitter > 0 else 0
        max_tokens = max(1, output_len + jitter)
        params.append(
            SamplingParams(
                temperature=temperature,
                max_tokens=max_tokens,
                ignore_eos=ignore_eos,
            )
        )
        lengths.append(max_tokens)

    return params, lengths


@dataclass
class IterationMetrics:
    iteration: int
    elapsed_s: float
    num_requests: int
    prompt_tokens: int
    output_tokens: int
    req_per_s: float
    output_tok_per_s: float
    total_tok_per_s: float


def run_one_iteration(
    llm,
    prompts: list[str] | list[list[int]],
    sampling_params: list[SamplingParams],
    prompt_lengths: list[int],
    iteration: int,
    print_samples: int,
) -> tuple[IterationMetrics, list[str]]:
    start = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
    elapsed = time.perf_counter() - start

    output_tokens = sum(len(output["token_ids"]) for output in outputs)
    prompt_tokens = sum(prompt_lengths)
    elapsed = max(elapsed, 1e-9)

    samples = [
        output["text"].replace("\n", " ")[:160]
        for output in outputs[: max(0, print_samples)]
    ]
    metrics = IterationMetrics(
        iteration=iteration,
        elapsed_s=elapsed,
        num_requests=len(prompts),
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        req_per_s=len(prompts) / elapsed,
        output_tok_per_s=output_tokens / elapsed,
        total_tok_per_s=(prompt_tokens + output_tokens) / elapsed,
    )
    return metrics, samples


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local DP/TP benchmark for nano-vLLM on a single machine."
    )
    parser.add_argument(
        "--model",
        "--model-path",
        dest="model",
        required=True,
        help="Local model directory.",
    )
    parser.add_argument(
        "--gpu-ids",
        type=str,
        default="0,1,2,3",
        help="Comma-separated physical GPU IDs exposed through CUDA_VISIBLE_DEVICES.",
    )
    parser.add_argument("--data-parallel-size", type=int, default=2)
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument(
        "--prompt-source",
        choices=("synthetic", "human_eval"),
        default="synthetic",
        help="Choose between synthetic token IDs and prompts loaded from HumanEval.",
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=128,
        help="Number of requests submitted together in one generate() call.",
    )
    parser.add_argument("--input-len", type=int, default=512)
    parser.add_argument("--input-len-jitter", type=int, default=32)
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument("--output-len-jitter", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--ignore-eos",
        dest="ignore_eos",
        action="store_true",
        help="Ignore EOS so output length is controlled mainly by max_tokens.",
    )
    parser.add_argument(
        "--respect-eos",
        dest="ignore_eos",
        action="store_false",
        help="Stop generation when EOS is produced.",
    )
    parser.set_defaults(ignore_eos=True)
    parser.add_argument("--warmup-iters", type=int, default=1)
    parser.add_argument("--benchmark-iters", type=int, default=3)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--enable-chunked-prefill", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--print-samples", type=int, default=2)
    parser.add_argument(
        "--vocab-upper-bound",
        type=int,
        default=10000,
        help="Upper bound used when generating synthetic prompt token IDs.",
    )
    parser.add_argument(
        "--human-eval-path",
        type=str,
        default="data/HumanEval.jsonl",
        help="Path to the HumanEval-style JSONL dataset used when --prompt-source=human_eval.",
    )
    parser.add_argument(
        "--shuffle-dataset",
        action="store_true",
        help="Shuffle HumanEval samples before taking the first num_requests rows.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable summary JSON at the end.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    from nanovllm import LLM

    gpu_ids = parse_gpu_ids(args.gpu_ids)
    world_size = args.data_parallel_size * args.tensor_parallel_size
    if gpu_ids and len(gpu_ids) != world_size:
        raise ValueError(
            f"gpu_ids count ({len(gpu_ids)}) must equal "
            f"data_parallel_size * tensor_parallel_size ({world_size})."
        )
    if gpu_ids:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu_id) for gpu_id in gpu_ids)

    sample_ids: list[Any] = []
    if args.prompt_source == "human_eval":
        from transformers import AutoTokenizer

        dataset_tokenizer = AutoTokenizer.from_pretrained(
            args.model,
            use_fast=True,
            trust_remote_code=True,
        )
        prompts, prompt_lengths, sample_ids = load_humaneval_prompts(
            dataset_path=args.human_eval_path,
            num_requests=args.num_requests,
            shuffle=args.shuffle_dataset,
            seed=args.seed,
            tokenizer=dataset_tokenizer,
        )
        max_prompt_len = max(prompt_lengths)
        required_model_len = (
            max_prompt_len
            + args.output_len
            + max(0, args.output_len_jitter)
            + 32
        )
        request_shape_line = (
            "Dataset shape "
            f"| source=human_eval "
            f"| dataset_path={os.path.expanduser(args.human_eval_path)} "
            f"| requests={len(prompts)} "
            f"| prompt_tokens mean/max="
            f"{statistics.mean(prompt_lengths):.1f}/{max_prompt_len} "
            f"| output_len~{args.output_len}±{args.output_len_jitter}"
        )
    else:
        prompts, prompt_lengths = build_prompt_token_ids(
            num_requests=args.num_requests,
            input_len=args.input_len,
            input_len_jitter=args.input_len_jitter,
            vocab_upper_bound=args.vocab_upper_bound,
            seed=args.seed,
        )
        required_model_len = (
            args.input_len
            + max(0, args.input_len_jitter)
            + args.output_len
            + max(0, args.output_len_jitter)
            + 32
        )
        request_shape_line = (
            "Request shape "
            f"| input_len~{args.input_len}±{args.input_len_jitter} "
            f"| output_len~{args.output_len}±{args.output_len_jitter}"
        )

    effective_max_model_len = max(args.max_model_len, required_model_len)

    sampling_params, target_output_lengths = build_sampling_params(
        num_requests=len(prompts),
        output_len=args.output_len,
        output_len_jitter=args.output_len_jitter,
        temperature=args.temperature,
        ignore_eos=args.ignore_eos,
        seed=args.seed,
    )

    print(
        "Launching benchmark "
        f"| dp={args.data_parallel_size} "
        f"| tp={args.tensor_parallel_size} "
        f"| world_size={world_size} "
        f"| requests={len(prompts)} "
        f"| prompt_source={args.prompt_source}",
        flush=True,
    )
    print(
        request_shape_line
        + " "
        f"| effective_max_model_len={effective_max_model_len}",
        flush=True,
    )

    llm = None
    try:
        llm = LLM(
            args.model,
            data_parallel_size=args.data_parallel_size,
            tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=effective_max_model_len,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enable_chunked_prefill=args.enable_chunked_prefill,
            enforce_eager=args.enforce_eager,
        )

        # Warmup is important because model init, cudagraph capture, and cache
        # allocation can make the first measured round unrepresentative.
        for warmup_idx in range(args.warmup_iters):
            _, _ = run_one_iteration(
                llm=llm,
                prompts=prompts,
                sampling_params=sampling_params,
                prompt_lengths=prompt_lengths,
                iteration=-(warmup_idx + 1),
                print_samples=0,
            )
            print(f"warmup {warmup_idx + 1}/{args.warmup_iters} finished", flush=True)

        metrics_list: list[IterationMetrics] = []
        samples: list[str] = []
        for iteration in range(1, args.benchmark_iters + 1):
            metrics, iteration_samples = run_one_iteration(
                llm=llm,
                prompts=prompts,
                sampling_params=sampling_params,
                prompt_lengths=prompt_lengths,
                iteration=iteration,
                print_samples=args.print_samples if iteration == 1 else 0,
            )
            metrics_list.append(metrics)
            if iteration == 1:
                samples = iteration_samples

            print(
                f"iter={iteration} "
                f"| elapsed={metrics.elapsed_s:.3f}s "
                f"| req/s={metrics.req_per_s:.2f} "
                f"| out_tok/s={metrics.output_tok_per_s:.2f} "
                f"| total_tok/s={metrics.total_tok_per_s:.2f}",
                flush=True,
            )

        elapsed_values = [item.elapsed_s for item in metrics_list]
        req_per_s_values = [item.req_per_s for item in metrics_list]
        output_tok_per_s_values = [item.output_tok_per_s for item in metrics_list]
        total_tok_per_s_values = [item.total_tok_per_s for item in metrics_list]
        output_tokens_values = [item.output_tokens for item in metrics_list]

        summary = {
            "config": {
                "model": args.model,
                "gpu_ids": gpu_ids,
                "data_parallel_size": args.data_parallel_size,
                "tensor_parallel_size": args.tensor_parallel_size,
                "num_requests": len(prompts),
                "prompt_source": args.prompt_source,
                "input_len": args.input_len,
                "input_len_jitter": args.input_len_jitter,
                "output_len": args.output_len,
                "output_len_jitter": args.output_len_jitter,
                "temperature": args.temperature,
                "ignore_eos": args.ignore_eos,
                "warmup_iters": args.warmup_iters,
                "benchmark_iters": args.benchmark_iters,
                "max_model_len": effective_max_model_len,
                "max_num_seqs": args.max_num_seqs,
                "max_num_batched_tokens": args.max_num_batched_tokens,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "enable_chunked_prefill": args.enable_chunked_prefill,
                "enforce_eager": args.enforce_eager,
                "seed": args.seed,
                "human_eval_path": os.path.expanduser(args.human_eval_path) if args.prompt_source == "human_eval" else None,
                "shuffle_dataset": args.shuffle_dataset if args.prompt_source == "human_eval" else None,
            },
            "prompt_tokens_per_round": sum(prompt_lengths),
            "target_output_tokens_per_round": sum(target_output_lengths),
            "measured_output_tokens_mean": statistics.mean(output_tokens_values),
            "dataset_sample_ids": sample_ids if args.prompt_source == "human_eval" else None,
            "elapsed_s": {
                "mean": statistics.mean(elapsed_values),
                "p50": percentile(elapsed_values, 0.50),
                "p95": percentile(elapsed_values, 0.95),
            },
            "req_per_s": {
                "mean": statistics.mean(req_per_s_values),
                "p50": percentile(req_per_s_values, 0.50),
                "p95": percentile(req_per_s_values, 0.95),
            },
            "output_tok_per_s": {
                "mean": statistics.mean(output_tok_per_s_values),
                "p50": percentile(output_tok_per_s_values, 0.50),
                "p95": percentile(output_tok_per_s_values, 0.95),
            },
            "total_tok_per_s": {
                "mean": statistics.mean(total_tok_per_s_values),
                "p50": percentile(total_tok_per_s_values, 0.50),
                "p95": percentile(total_tok_per_s_values, 0.95),
            },
            "iterations": [asdict(item) for item in metrics_list],
            "samples": samples,
        }

        print("\n===== summary =====")
        print(
            f"elapsed mean/p50/p95: "
            f"{summary['elapsed_s']['mean']:.3f}s / "
            f"{summary['elapsed_s']['p50']:.3f}s / "
            f"{summary['elapsed_s']['p95']:.3f}s"
        )
        print(
            f"req/s mean/p50/p95: "
            f"{summary['req_per_s']['mean']:.2f} / "
            f"{summary['req_per_s']['p50']:.2f} / "
            f"{summary['req_per_s']['p95']:.2f}"
        )
        print(
            f"out tok/s mean/p50/p95: "
            f"{summary['output_tok_per_s']['mean']:.2f} / "
            f"{summary['output_tok_per_s']['p50']:.2f} / "
            f"{summary['output_tok_per_s']['p95']:.2f}"
        )
        print(
            f"total tok/s mean/p50/p95: "
            f"{summary['total_tok_per_s']['mean']:.2f} / "
            f"{summary['total_tok_per_s']['p50']:.2f} / "
            f"{summary['total_tok_per_s']['p95']:.2f}"
        )

        if samples:
            print("\n===== samples =====")
            for idx, sample in enumerate(samples, 1):
                print(f"[{idx}] {sample}")

        if args.json:
            print("\n===== json =====")
            print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        if llm is not None:
            llm.exit()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
