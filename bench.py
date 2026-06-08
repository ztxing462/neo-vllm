"""
Offline generation benchmark for nano-vllm-plus.

The structure follows the simpler CLI-style benchmark in
``~/downloads/nano-vllm-moe-main/bench.py`` while keeping a few runtime knobs
that are specific to this repo.

Examples:

    python bench.py --model-path ~/huggingface/Qwen3-1.7B
    python bench.py --model-path ~/huggingface/Qwen3-1.7B --random-lens --warmup
    python bench.py \
        --model-path ~/huggingface/Qwen3-1.7B \
        --speculative-model ~/huggingface/Qwen3-0.6B \
        --num-speculative-tokens 5
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nanovllm import SamplingParams


def _try_read_quant_config(model_dir: str) -> dict | None:
    config_path = Path(model_dir) / "config.json"
    if not config_path.is_file():
        return None
    try:
        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return config.get("quantization_config") or config.get("compression_config")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="nano-vllm-plus offline generation throughput benchmark"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to the main model checkpoint",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="",
        help="Optional label printed in the final report line",
    )
    parser.add_argument(
        "--num-seqs",
        type=int,
        default=256,
        help="Parallel sequences in the benchmark batch",
    )
    parser.add_argument(
        "--input-len",
        type=int,
        default=1024,
        help="Prompt length when not using --random-lens",
    )
    parser.add_argument(
        "--output-len",
        type=int,
        default=1024,
        help="max_tokens per sequence when not using --random-lens",
    )
    parser.add_argument(
        "--random-lens",
        action="store_true",
        help="Sample prompt/output lengths uniformly in [min-len, max-len]",
    )
    parser.add_argument(
        "--min-len",
        type=int,
        default=100,
        help="Lower bound used by --random-lens",
    )
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument(
        "--ignore-eos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ignore EOS during generation",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Run one untimed full batch before the timed run",
    )
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--data-parallel-size", type=int, default=1)
    parser.add_argument("--enable-chunked-prefill", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument(
        "--speculative-model",
        type=str,
        default=None,
        help="Optional draft model path for speculative decoding",
    )
    parser.add_argument(
        "--num-speculative-tokens",
        type=int,
        default=0,
        help="Draft tokens proposed per speculative decoding step",
    )
    args = parser.parse_args()

    if args.num_seqs < 1:
        parser.error("--num-seqs must be >= 1")
    if args.input_len < 1:
        parser.error("--input-len must be >= 1")
    if args.output_len < 1:
        parser.error("--output-len must be >= 1")
    if args.min_len < 1:
        parser.error("--min-len must be >= 1")
    if args.max_num_seqs < 1:
        parser.error("--max-num-seqs must be >= 1")
    if args.max_num_batched_tokens < args.max_model_len:
        parser.error("--max-num-batched-tokens must be >= --max-model-len")
    if args.num_speculative_tokens < 0:
        parser.error("--num-speculative-tokens must be >= 0")
    if args.num_speculative_tokens > 0 and not args.speculative_model:
        parser.error("--speculative-model is required when --num-speculative-tokens > 0")

    return args


def _build_batch(
    args: argparse.Namespace,
) -> tuple[list[list[int]], list[SamplingParams], int, int]:
    from nanovllm import SamplingParams

    rng = random.Random(args.seed)
    vocab_upper = 10000

    if args.random_lens:
        min_input_len = min(args.min_len, args.input_len)
        min_output_len = min(args.min_len, args.output_len)
        prompt_token_ids = [
            [rng.randint(0, vocab_upper) for _ in range(rng.randint(min_input_len, args.input_len))]
            for _ in range(args.num_seqs)
        ]
        sampling_params = [
            SamplingParams(
                temperature=args.temperature,
                ignore_eos=args.ignore_eos,
                max_tokens=rng.randint(min_output_len, args.output_len),
            )
            for _ in range(args.num_seqs)
        ]
    else:
        prompt_token_ids = [
            [rng.randint(0, vocab_upper) for _ in range(args.input_len)]
            for _ in range(args.num_seqs)
        ]
        shared_sampling_params = SamplingParams(
            temperature=args.temperature,
            ignore_eos=args.ignore_eos,
            max_tokens=args.output_len,
        )
        sampling_params = [shared_sampling_params] * args.num_seqs

    total_prompt_tokens = sum(len(prompt) for prompt in prompt_token_ids)
    requested_output_tokens = sum(sp.max_tokens for sp in sampling_params)
    return prompt_token_ids, sampling_params, total_prompt_tokens, requested_output_tokens


def main() -> None:
    args = _parse_args()
    import torch

    from nanovllm import LLM

    model_path = os.path.expanduser(args.model_path)
    speculative_model_path = (
        os.path.expanduser(args.speculative_model)
        if args.speculative_model
        else None
    )
    tag = args.label or Path(model_path).name

    prompt_token_ids, sampling_params, total_prompt_tokens, requested_output_tokens = (
        _build_batch(args)
    )

    print(f"model_path={model_path}")
    print(f"label={tag}")
    print(
        "batch_config="
        f"num_seqs={args.num_seqs}, "
        f"input_len={args.input_len}, "
        f"output_len={args.output_len}, "
        f"random_lens={args.random_lens}, "
        f"temperature={args.temperature}, "
        f"ignore_eos={args.ignore_eos}"
    )
    print(
        "runtime_config="
        f"max_model_len={args.max_model_len}, "
        f"max_num_seqs={args.max_num_seqs}, "
        f"max_num_batched_tokens={args.max_num_batched_tokens}, "
        f"tp={args.tensor_parallel_size}, "
        f"dp={args.data_parallel_size}, "
        f"chunked_prefill={args.enable_chunked_prefill}"
    )
    if speculative_model_path:
        print(
            "speculative_config="
            f"model={speculative_model_path}, "
            f"num_speculative_tokens={args.num_speculative_tokens}"
        )

    quant_config = _try_read_quant_config(model_path)
    if quant_config:
        print(f"quantization_config={quant_config}")

    llm = None

    try:
        llm = LLM(
            model_path,
            enforce_eager=args.enforce_eager,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            tensor_parallel_size=args.tensor_parallel_size,
            data_parallel_size=args.data_parallel_size,
            enable_chunked_prefill=args.enable_chunked_prefill,
            speculative_model=speculative_model_path,
            num_speculative_tokens=args.num_speculative_tokens,
        )
        if args.warmup:
            llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        t0 = perf_counter()
        outputs = llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_time = perf_counter() - t0
    finally:
        if llm is not None:
            llm.exit()

    total_gen_tokens = sum(len(item["token_ids"]) for item in outputs)
    total_proposed = sum(item.get("proposed", 0) for item in outputs)
    total_accepted = sum(item.get("accepted", 0) for item in outputs)
    throughput = total_gen_tokens / max(wall_time, 1e-9)

    print(
        f"\n[{tag}] wall_time={wall_time:.3f}s  "
        f"prompt_tokens={total_prompt_tokens}  "
        f"requested_output_tokens={requested_output_tokens}  "
        f"total_gen_tokens={total_gen_tokens}  "
        f"throughput={throughput:.2f}tok/s"
    )
    if total_proposed > 0:
        accept_rate = total_accepted / total_proposed
        print(
            f"[{tag}] speculative_accept_rate={accept_rate:.4f}  "
            f"accepted={total_accepted}  proposed={total_proposed}"
        )


if __name__ == "__main__":
    main()
