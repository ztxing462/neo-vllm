#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Any


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    if len(values) == 1:
        return values[0]
    arr = sorted(values)
    rank = (len(arr) - 1) * p
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return arr[lo]
    weight = rank - lo
    return arr[lo] * (1.0 - weight) + arr[hi] * weight


def _try_read_quant_config(model_dir: str) -> dict[str, Any] | None:
    config_path = Path(model_dir) / "config.json"
    if not config_path.is_file():
        return None
    try:
        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    quant_config = config.get("quantization_config") or config.get("compression_config")
    return quant_config if isinstance(quant_config, dict) else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect offline step-level metrics from nano-vllm-plus."
    )
    parser.add_argument("--model", "--model-path", dest="model_path", required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--gpu-ids", default="", help="Visible GPU ids, e.g. 0,1,2,3")
    parser.add_argument("--model-runner-version", default="v1", choices=["v1", "v2"])
    parser.add_argument("--quantization", default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--data-parallel-size", type=int, default=1)
    parser.add_argument("--base-dist-port", type=int, default=2333)
    parser.add_argument("--num-seqs", type=int, default=128)
    parser.add_argument("--input-len", type=int, default=1024)
    parser.add_argument("--output-len", type=int, default=256)
    parser.add_argument("--random-lens", action="store_true")
    parser.add_argument("--min-len", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--ignore-eos",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parser.add_argument("--max-num-partial-prefills", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(
        "--enable-chunked-prefill",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--speculative-model", default=None)
    parser.add_argument("--num-speculative-tokens", type=int, default=0)
    parser.add_argument("--print-samples", type=int, default=0)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    if args.num_seqs < 1:
        parser.error("--num-seqs must be >= 1")
    if args.input_len < 1 or args.output_len < 1 or args.min_len < 1:
        parser.error("Lengths must be >= 1")
    if args.runs < 1:
        parser.error("--runs must be >= 1")
    if args.num_speculative_tokens < 0:
        parser.error("--num-speculative-tokens must be >= 0")
    if args.num_speculative_tokens > 0 and not args.speculative_model:
        parser.error("--speculative-model is required when --num-speculative-tokens > 0")

    speculative_headroom = args.num_speculative_tokens if args.num_speculative_tokens > 0 else 0
    required_max_model_len = args.input_len + args.output_len + speculative_headroom
    if args.max_model_len < required_max_model_len:
        detail = f"{args.input_len} + {args.output_len}"
        if speculative_headroom:
            detail += f" + {speculative_headroom}"
        parser.error(
            f"--max-model-len ({args.max_model_len}) must be >= worst-case sequence length "
            f"({detail} = {required_max_model_len}). "
            "Increase --max-model-len or reduce --input-len/--output-len/"
            "--num-speculative-tokens."
        )
    return args


def build_batch(args: argparse.Namespace) -> tuple[list[list[int]], list[Any], int, int]:
    from transformers import AutoConfig
    from nanovllm import SamplingParams

    cfg = AutoConfig.from_pretrained(os.path.expanduser(args.model_path), trust_remote_code=True)
    vocab_size = int(getattr(cfg, "vocab_size", 32000))
    low = min(100, max(1, vocab_size // 1000))
    high = max(low + 1, vocab_size - 1)
    rng = random.Random(args.seed)

    prompt_token_ids: list[list[int]] = []
    sampling_params: list[SamplingParams] = []
    total_prompt_tokens = 0
    total_requested_output_tokens = 0

    for _ in range(args.num_seqs):
        if args.random_lens:
            prompt_len = rng.randint(min(args.min_len, args.input_len), args.input_len)
            output_len = rng.randint(min(args.min_len, args.output_len), args.output_len)
        else:
            prompt_len = args.input_len
            output_len = args.output_len
        prompt = [rng.randint(low, high) for _ in range(prompt_len)]
        prompt_token_ids.append(prompt)
        sampling_params.append(
            SamplingParams(
                temperature=args.temperature,
                max_tokens=output_len,
                ignore_eos=args.ignore_eos,
            )
        )
        total_prompt_tokens += prompt_len
        total_requested_output_tokens += output_len

    return prompt_token_ids, sampling_params, total_prompt_tokens, total_requested_output_tokens


def _sync_cuda() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


@contextmanager
def _nvtx_range(message: str):
    try:
        import torch

        torch.cuda.nvtx.range_push(message)
    except Exception:
        yield
        return
    try:
        yield
    finally:
        try:
            import torch

            torch.cuda.nvtx.range_pop()
        except Exception:
            pass


def clear_prefix_cache(block_manager: Any) -> None:
    block_manager.hash_to_block_id.clear()
    if getattr(block_manager, "hash_to_draft_block_id", None) is not None:
        block_manager.hash_to_draft_block_id.clear()


def run_iteration(
    llm,
    prompts: list[list[int]],
    sampling_params: list[Any],
    print_samples: int,
) -> dict[str, Any]:
    start_times: dict[int, float] = {}
    first_token_at: dict[int, float] = {}
    finish_at: dict[int, float] = {}
    outputs: dict[int, dict[str, Any]] = {}

    total_prefill_tokens = 0
    total_prefill_time = 0.0
    total_decode_tokens = 0
    total_decode_time = 0.0

    benchmark_t0 = perf_counter()
    for prompt, sp in zip(prompts, sampling_params):
        submit_t = perf_counter()
        seq_id = llm.add_request(prompt, sp)
        start_times[seq_id] = submit_t

    while not llm.is_finished():
        scheduled_batches = llm.scheduler.schedule_batches()
        for batch in scheduled_batches:
            seqs = batch.seqs
            is_prefill = batch.is_prefill
            if not seqs:
                continue

            old_completion_lens = [seq.num_completion_tokens for seq in seqs]
            batch_prefill_tokens = 0
            if is_prefill:
                batch_prefill_tokens = sum(
                    seq.num_tokens_to_process
                    if seq.num_tokens_to_process is not None
                    else max(0, seq.num_prompt_tokens - seq.num_processed_tokens)
                    for seq in seqs
                )

            phase = "prefill" if is_prefill else "decode"
            nvtx_label = (
                f"{phase}_batch"
                f"|seqs={len(seqs)}"
                f"|prefill_tokens={batch_prefill_tokens}"
            )
            batch_t0 = perf_counter()
            with _nvtx_range(nvtx_label):
                token_ids = llm._run_batch_dp(seqs, is_prefill)
                _sync_cuda()
            batch_elapsed = perf_counter() - batch_t0
            batch_done_at = perf_counter()

            llm.scheduler.postprocess(seqs, token_ids)
            if llm.data_parallel_size == 1 and llm.model_runner is not None:
                llm.model_runner.call("release_finished_state_slots", seqs)
            llm._cleanup_finished_mappings(seqs)

            batch_new_tokens = 0
            for seq, old_len in zip(seqs, old_completion_lens):
                new_len = seq.num_completion_tokens
                new_token_count = max(0, new_len - old_len)
                batch_new_tokens += new_token_count
                if new_token_count > 0 and seq.seq_id not in first_token_at:
                    first_token_at[seq.seq_id] = batch_done_at
                if seq.is_finished:
                    finish_at[seq.seq_id] = batch_done_at
                    outputs[seq.seq_id] = {
                        "token_ids": list(seq.completion_token_ids),
                        "proposed": int(getattr(seq, "num_speculative_proposed_total", 0)),
                        "accepted": int(getattr(seq, "num_speculative_accepted_total", 0)),
                    }

            if is_prefill:
                total_prefill_tokens += batch_prefill_tokens
                total_prefill_time += batch_elapsed
            else:
                total_decode_tokens += batch_new_tokens
                total_decode_time += batch_elapsed

    wall_time = perf_counter() - benchmark_t0

    ordered_seq_ids = sorted(outputs)
    completion_token_counts = [len(outputs[seq_id]["token_ids"]) for seq_id in ordered_seq_ids]
    ttfts_ms = [
        (first_token_at[seq_id] - start_times[seq_id]) * 1000.0
        for seq_id in ordered_seq_ids
        if seq_id in first_token_at
    ]
    latencies_ms = [
        (finish_at[seq_id] - start_times[seq_id]) * 1000.0
        for seq_id in ordered_seq_ids
        if seq_id in finish_at
    ]
    tpot_ms = []
    for seq_id in ordered_seq_ids:
        num_tokens = len(outputs[seq_id]["token_ids"])
        if num_tokens <= 1 or seq_id not in first_token_at or seq_id not in finish_at:
            continue
        tpot_ms.append(
            (finish_at[seq_id] - first_token_at[seq_id]) * 1000.0 / max(num_tokens - 1, 1)
        )

    total_completion_tokens = sum(completion_token_counts)
    total_proposed = sum(outputs[seq_id]["proposed"] for seq_id in ordered_seq_ids)
    total_accepted = sum(outputs[seq_id]["accepted"] for seq_id in ordered_seq_ids)
    accept_rate = total_accepted / total_proposed if total_proposed > 0 else None

    decoded_outputs = []
    for seq_id in ordered_seq_ids:
        token_ids = outputs[seq_id]["token_ids"]
        decoded_outputs.append(
            {
                "seq_id": seq_id,
                "text": llm.tokenizer.decode(token_ids, skip_special_tokens=True),
                "token_ids": token_ids,
            }
        )

    return {
        "wall_time_s": round(wall_time, 6),
        "completed_requests": len(ordered_seq_ids),
        "total_completion_tokens": total_completion_tokens,
        "prefill_tokens": total_prefill_tokens,
        "prefill_time_s": round(total_prefill_time, 6),
        "prefill_tok_s": round(total_prefill_tokens / max(total_prefill_time, 1e-9), 4),
        "decode_tokens": total_decode_tokens,
        "decode_time_s": round(total_decode_time, 6),
        "decode_tok_s": round(total_decode_tokens / max(total_decode_time, 1e-9), 4),
        "end_to_end_tok_s": round(total_completion_tokens / max(wall_time, 1e-9), 4),
        "ttft_ms_mean": round(statistics.mean(ttfts_ms), 4) if ttfts_ms else None,
        "ttft_ms_p50": round(percentile(ttfts_ms, 0.50), 4) if ttfts_ms else None,
        "ttft_ms_p95": round(percentile(ttfts_ms, 0.95), 4) if ttfts_ms else None,
        "tpot_ms_mean": round(statistics.mean(tpot_ms), 4) if tpot_ms else None,
        "tpot_ms_p50": round(percentile(tpot_ms, 0.50), 4) if tpot_ms else None,
        "tpot_ms_p95": round(percentile(tpot_ms, 0.95), 4) if tpot_ms else None,
        "latency_ms_mean": round(statistics.mean(latencies_ms), 4) if latencies_ms else None,
        "latency_ms_p50": round(percentile(latencies_ms, 0.50), 4) if latencies_ms else None,
        "latency_ms_p95": round(percentile(latencies_ms, 0.95), 4) if latencies_ms else None,
        "completion_tokens_mean": round(statistics.mean(completion_token_counts), 4)
        if completion_token_counts
        else 0.0,
        "spec_proposed": total_proposed,
        "spec_accepted": total_accepted,
        "accept_rate": round(accept_rate, 6) if accept_rate is not None else None,
        "samples": [item["text"][:200] for item in decoded_outputs[: max(print_samples, 0)]],
    }


def summarize_runs(run_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    def collect(key: str) -> list[float]:
        return [float(run[key]) for run in run_metrics if run.get(key) is not None]

    summary: dict[str, Any] = {
        "runs": len(run_metrics),
        "wall_time_s_mean": round(statistics.mean(collect("wall_time_s")), 6),
        "prefill_tok_s_mean": round(statistics.mean(collect("prefill_tok_s")), 4),
        "decode_tok_s_mean": round(statistics.mean(collect("decode_tok_s")), 4),
        "end_to_end_tok_s_mean": round(statistics.mean(collect("end_to_end_tok_s")), 4),
        "ttft_ms_mean": round(statistics.mean(collect("ttft_ms_mean")), 4)
        if collect("ttft_ms_mean")
        else None,
        "ttft_ms_p50_mean": round(statistics.mean(collect("ttft_ms_p50")), 4)
        if collect("ttft_ms_p50")
        else None,
        "tpot_ms_mean": round(statistics.mean(collect("tpot_ms_mean")), 4)
        if collect("tpot_ms_mean")
        else None,
        "latency_ms_mean": round(statistics.mean(collect("latency_ms_mean")), 4)
        if collect("latency_ms_mean")
        else None,
        "total_completion_tokens_mean": round(statistics.mean(collect("total_completion_tokens")), 4),
        "completed_requests_mean": round(statistics.mean(collect("completed_requests")), 4),
        "spec_accept_rate_mean": round(statistics.mean(collect("accept_rate")), 6)
        if collect("accept_rate")
        else None,
    }
    return summary


def print_run_report(index: int, run: dict[str, Any]) -> None:
    print(f"\n=== run {index} ===")
    print(f"wall_time_s        : {run['wall_time_s']}")
    print(f"prefill_tok_s      : {run['prefill_tok_s']}")
    print(f"decode_tok_s       : {run['decode_tok_s']}")
    print(f"end_to_end_tok_s   : {run['end_to_end_tok_s']}")
    print(f"ttft_ms_mean       : {run['ttft_ms_mean']}")
    print(f"ttft_ms_p50        : {run['ttft_ms_p50']}")
    print(f"ttft_ms_p95        : {run['ttft_ms_p95']}")
    print(f"tpot_ms_mean       : {run['tpot_ms_mean']}")
    print(f"tpot_ms_p50        : {run['tpot_ms_p50']}")
    print(f"tpot_ms_p95        : {run['tpot_ms_p95']}")
    print(f"latency_ms_mean    : {run['latency_ms_mean']}")
    print(f"completion_tokens  : {run['total_completion_tokens']}")
    if run["accept_rate"] is not None:
        print(f"accept_rate        : {run['accept_rate']}")
    for i, sample in enumerate(run.get("samples", []), start=1):
        print(f"sample[{i}]         : {sample}")


def main() -> int:
    args = parse_args()

    if args.gpu_ids:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_ids

    from nanovllm import LLM

    model_path = os.path.expanduser(args.model_path)
    speculative_model = (
        os.path.expanduser(args.speculative_model) if args.speculative_model else None
    )
    label = args.label or Path(model_path).name

    prompts, sampling_params, total_prompt_tokens, requested_output_tokens = build_batch(args)
    quant_config = _try_read_quant_config(model_path)

    report: dict[str, Any] = {
        "label": label,
        "model_path": model_path,
        "speculative_model": speculative_model,
        "model_runner_version": args.model_runner_version,
        "runtime_config": {
            "tensor_parallel_size": args.tensor_parallel_size,
            "data_parallel_size": args.data_parallel_size,
            "base_dist_port": args.base_dist_port,
            "max_model_len": args.max_model_len,
            "max_num_seqs": args.max_num_seqs,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "enable_chunked_prefill": args.enable_chunked_prefill,
            "max_num_partial_prefills": args.max_num_partial_prefills,
            "enforce_eager": args.enforce_eager,
            "quantization": args.quantization,
            "visible_gpu_ids": args.gpu_ids,
        },
        "request_config": {
            "num_seqs": args.num_seqs,
            "input_len": args.input_len,
            "output_len": args.output_len,
            "random_lens": args.random_lens,
            "min_len": args.min_len,
            "temperature": args.temperature,
            "ignore_eos": args.ignore_eos,
            "seed": args.seed,
            "total_prompt_tokens": total_prompt_tokens,
            "requested_output_tokens": requested_output_tokens,
        },
        "quantization_config": quant_config,
        "runs": [],
        "summary": {},
    }

    print(f"model_path={model_path}")
    print(f"label={label}")
    print(f"model_runner_version={args.model_runner_version}")
    print(
        "runtime_config="
        f"tp={args.tensor_parallel_size}, "
        f"dp={args.data_parallel_size}, "
        f"max_model_len={args.max_model_len}, "
        f"max_num_seqs={args.max_num_seqs}, "
        f"max_num_batched_tokens={args.max_num_batched_tokens}, "
        f"chunked_prefill={args.enable_chunked_prefill}, "
        f"enforce_eager={args.enforce_eager}"
    )
    print(
        "request_config="
        f"num_seqs={args.num_seqs}, "
        f"input_len={args.input_len}, "
        f"output_len={args.output_len}, "
        f"random_lens={args.random_lens}, "
        f"temperature={args.temperature}, "
        f"ignore_eos={args.ignore_eos}"
    )
    if speculative_model:
        print(
            "speculative_config="
            f"model={speculative_model}, "
            f"num_speculative_tokens={args.num_speculative_tokens}"
        )
    if quant_config:
        print(f"quantization_config={quant_config}")

    llm = None
    try:
        llm = LLM(
            model_path,
            model_runner_version=args.model_runner_version,
            enforce_eager=args.enforce_eager,
            tensor_parallel_size=args.tensor_parallel_size,
            data_parallel_size=args.data_parallel_size,
            base_dist_port=args.base_dist_port,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_num_partial_prefills=args.max_num_partial_prefills,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enable_chunked_prefill=args.enable_chunked_prefill,
            speculative_model=speculative_model,
            num_speculative_tokens=args.num_speculative_tokens,
            quantization=args.quantization,
        )

        if args.warmup:
            _ = run_iteration(llm, prompts, sampling_params, print_samples=0)
            clear_prefix_cache(llm.scheduler.block_manager)

        for run_index in range(args.runs):
            clear_prefix_cache(llm.scheduler.block_manager)
            run = run_iteration(llm, prompts, sampling_params, args.print_samples)
            run["iteration"] = run_index + 1
            report["runs"].append(run)
            print_run_report(run_index + 1, run)
    finally:
        if llm is not None:
            llm.exit()

    report["summary"] = summarize_runs(report["runs"])
    print("\n=== summary ===")
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"saved_json={output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
