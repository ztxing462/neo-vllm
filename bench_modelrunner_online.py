#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter, sleep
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


def _sync_cuda() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def clear_prefix_cache(block_manager: Any) -> None:
    block_manager.hash_to_block_id.clear()
    if getattr(block_manager, "hash_to_draft_block_id", None) is not None:
        block_manager.hash_to_draft_block_id.clear()


@dataclass(frozen=True)
class PlannedRequest:
    request_index: int
    prompt_token_ids: list[int]
    output_len: int
    submit_offset_s: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a time-driven online benchmark against local nano-vllm-plus and compare "
            "model_runner v1 vs v2 under chunked prefill."
        )
    )
    parser.add_argument("--model", "--model-path", dest="model_path", required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--gpu-ids", default="", help="Visible GPU ids, e.g. 0,1")
    parser.add_argument(
        "--model-runner-version",
        default="both",
        choices=["v1", "v2", "both"],
        help="Run one version or both on the same request-arrival plan.",
    )
    parser.add_argument("--quantization", default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--data-parallel-size", type=int, default=1)
    parser.add_argument("--base-dist-port", type=int, default=2333)
    parser.add_argument("--num-requests", type=int, default=256)
    parser.add_argument("--arrival-batch-size", type=int, default=8)
    parser.add_argument("--arrival-interval-ms", type=float, default=50.0)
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
    parser.add_argument("--warmup-requests", type=int, default=16)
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
    parser.add_argument("--idle-sleep-ms", type=float, default=1.0)
    parser.add_argument("--print-samples", type=int, default=0)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    if args.num_requests < 1:
        parser.error("--num-requests must be >= 1")
    if args.arrival_batch_size < 1:
        parser.error("--arrival-batch-size must be >= 1")
    if args.arrival_interval_ms < 0:
        parser.error("--arrival-interval-ms must be >= 0")
    if args.input_len < 1 or args.output_len < 1 or args.min_len < 1:
        parser.error("Lengths must be >= 1")
    if args.runs < 1:
        parser.error("--runs must be >= 1")
    if args.warmup_requests < 1:
        parser.error("--warmup-requests must be >= 1")
    if args.idle_sleep_ms < 0:
        parser.error("--idle-sleep-ms must be >= 0")
    if args.num_speculative_tokens < 0:
        parser.error("--num-speculative-tokens must be >= 0")
    if args.num_speculative_tokens > 0 and not args.speculative_model:
        parser.error("--speculative-model is required when --num-speculative-tokens > 0")
    return args


def build_request_plan(
    args: argparse.Namespace,
) -> tuple[list[PlannedRequest], int, int]:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(os.path.expanduser(args.model_path), trust_remote_code=True)
    vocab_size = int(getattr(cfg, "vocab_size", 32000))
    low = min(100, max(1, vocab_size // 1000))
    high = max(low + 1, vocab_size - 1)
    rng = random.Random(args.seed)

    planned_requests: list[PlannedRequest] = []
    total_prompt_tokens = 0
    total_requested_output_tokens = 0
    for index in range(args.num_requests):
        if args.random_lens:
            prompt_len = rng.randint(min(args.min_len, args.input_len), args.input_len)
            output_len = rng.randint(min(args.min_len, args.output_len), args.output_len)
        else:
            prompt_len = args.input_len
            output_len = args.output_len

        prompt = [rng.randint(low, high) for _ in range(prompt_len)]
        submit_batch = index // args.arrival_batch_size
        submit_offset_s = submit_batch * (args.arrival_interval_ms / 1000.0)
        planned_requests.append(
            PlannedRequest(
                request_index=index,
                prompt_token_ids=prompt,
                output_len=output_len,
                submit_offset_s=submit_offset_s,
            )
        )
        total_prompt_tokens += prompt_len
        total_requested_output_tokens += output_len
    return planned_requests, total_prompt_tokens, total_requested_output_tokens


def build_warmup_plan(
    request_plan: list[PlannedRequest],
    warmup_requests: int,
) -> list[PlannedRequest]:
    count = min(warmup_requests, len(request_plan))
    return [replace(item, submit_offset_s=0.0) for item in request_plan[:count]]


def inject_ready_requests(
    llm,
    pending: list[PlannedRequest],
    next_index: int,
    benchmark_t0: float,
    temperature: float,
    ignore_eos: bool,
    submit_times: dict[int, float],
    seq_id_to_request_index: dict[int, int],
) -> tuple[int, int]:
    from nanovllm import SamplingParams

    injected = 0
    while next_index < len(pending):
        request = pending[next_index]
        if (perf_counter() - benchmark_t0) < request.submit_offset_s:
            break
        submit_t = perf_counter()
        seq_id = llm.add_request(
            request.prompt_token_ids,
            SamplingParams(
                temperature=temperature,
                max_tokens=request.output_len,
                ignore_eos=ignore_eos,
            ),
        )
        submit_times[seq_id] = submit_t
        seq_id_to_request_index[seq_id] = request.request_index
        next_index += 1
        injected += 1
    return next_index, injected


def run_online_iteration(
    llm,
    request_plan: list[PlannedRequest],
    *,
    temperature: float,
    ignore_eos: bool,
    idle_sleep_s: float,
    print_samples: int,
) -> dict[str, Any]:
    submit_times: dict[int, float] = {}
    first_scheduled_at: dict[int, float] = {}
    first_token_at: dict[int, float] = {}
    finish_at: dict[int, float] = {}
    seq_id_to_request_index: dict[int, int] = {}
    outputs: dict[int, dict[str, Any]] = {}

    total_prefill_tokens = 0
    total_prefill_time = 0.0
    total_decode_tokens = 0
    total_decode_time = 0.0

    max_waiting = 0
    max_running = 0
    max_active = 0
    num_steps = 0
    num_idle_sleeps = 0
    idle_sleep_time = 0.0

    next_request_index = 0
    benchmark_t0 = perf_counter()
    while next_request_index < len(request_plan) or not llm.is_finished():
        next_request_index, _ = inject_ready_requests(
            llm,
            request_plan,
            next_request_index,
            benchmark_t0,
            temperature,
            ignore_eos,
            submit_times,
            seq_id_to_request_index,
        )

        waiting_count = len(llm.scheduler.waiting)
        running_count = len(llm.scheduler.running)
        active_count = waiting_count + running_count
        max_waiting = max(max_waiting, waiting_count)
        max_running = max(max_running, running_count)
        max_active = max(max_active, active_count)

        if llm.is_finished():
            if next_request_index >= len(request_plan):
                break
            next_submit_offset = request_plan[next_request_index].submit_offset_s
            remaining = max(0.0, next_submit_offset - (perf_counter() - benchmark_t0))
            sleep_s = remaining if remaining > 0 else idle_sleep_s
            if sleep_s > 0:
                sleep(sleep_s)
                idle_sleep_time += sleep_s
                num_idle_sleeps += 1
            continue

        scheduled_batches = llm.scheduler.schedule_batches()
        if not scheduled_batches:
            raise RuntimeError("Scheduler made no progress while unfinished requests exist.")

        num_steps += 1
        for batch in scheduled_batches:
            seqs = batch.seqs
            is_prefill = batch.is_prefill
            if not seqs:
                continue

            dispatch_t = perf_counter()
            for seq in seqs:
                first_scheduled_at.setdefault(seq.seq_id, dispatch_t)

            old_completion_lens = [seq.num_completion_tokens for seq in seqs]
            batch_prefill_tokens = 0
            if is_prefill:
                batch_prefill_tokens = sum(
                    seq.num_tokens_to_process
                    if seq.num_tokens_to_process is not None
                    else max(0, seq.num_prompt_tokens - seq.num_processed_tokens)
                    for seq in seqs
                )

            batch_t0 = perf_counter()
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

    ordered_seq_ids = sorted(outputs, key=lambda seq_id: seq_id_to_request_index[seq_id])
    completion_token_counts = [len(outputs[seq_id]["token_ids"]) for seq_id in ordered_seq_ids]
    ttfts_ms = [
        (first_token_at[seq_id] - submit_times[seq_id]) * 1000.0
        for seq_id in ordered_seq_ids
        if seq_id in first_token_at
    ]
    queue_waits_ms = [
        (first_scheduled_at[seq_id] - submit_times[seq_id]) * 1000.0
        for seq_id in ordered_seq_ids
        if seq_id in first_scheduled_at
    ]
    latencies_ms = [
        (finish_at[seq_id] - submit_times[seq_id]) * 1000.0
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
    arrival_span_s = request_plan[-1].submit_offset_s if request_plan else 0.0

    decoded_outputs = []
    for seq_id in ordered_seq_ids:
        token_ids = outputs[seq_id]["token_ids"]
        decoded_outputs.append(
            {
                "request_index": seq_id_to_request_index[seq_id],
                "seq_id": seq_id,
                "text": llm.tokenizer.decode(token_ids, skip_special_tokens=True),
                "token_ids": token_ids,
            }
        )

    return {
        "wall_time_s": round(wall_time, 6),
        "arrival_span_s": round(arrival_span_s, 6),
        "completed_requests": len(ordered_seq_ids),
        "total_completion_tokens": total_completion_tokens,
        "request_s": round(len(ordered_seq_ids) / max(wall_time, 1e-9), 4),
        "prefill_tokens": total_prefill_tokens,
        "prefill_time_s": round(total_prefill_time, 6),
        "prefill_tok_s": round(total_prefill_tokens / max(total_prefill_time, 1e-9), 4),
        "decode_tokens": total_decode_tokens,
        "decode_time_s": round(total_decode_time, 6),
        "decode_tok_s": round(total_decode_tokens / max(total_decode_time, 1e-9), 4),
        "end_to_end_tok_s": round(total_completion_tokens / max(wall_time, 1e-9), 4),
        "queue_wait_ms_mean": round(statistics.mean(queue_waits_ms), 4) if queue_waits_ms else None,
        "queue_wait_ms_p50": round(percentile(queue_waits_ms, 0.50), 4) if queue_waits_ms else None,
        "queue_wait_ms_p95": round(percentile(queue_waits_ms, 0.95), 4) if queue_waits_ms else None,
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
        "max_waiting": max_waiting,
        "max_running": max_running,
        "max_active": max_active,
        "num_steps": num_steps,
        "idle_sleep_count": num_idle_sleeps,
        "idle_sleep_s": round(idle_sleep_time, 6),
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
        "request_s_mean": round(statistics.mean(collect("request_s")), 4),
        "prefill_tok_s_mean": round(statistics.mean(collect("prefill_tok_s")), 4),
        "decode_tok_s_mean": round(statistics.mean(collect("decode_tok_s")), 4),
        "end_to_end_tok_s_mean": round(statistics.mean(collect("end_to_end_tok_s")), 4),
        "queue_wait_ms_mean": round(statistics.mean(collect("queue_wait_ms_mean")), 4)
        if collect("queue_wait_ms_mean")
        else None,
        "ttft_ms_mean": round(statistics.mean(collect("ttft_ms_mean")), 4)
        if collect("ttft_ms_mean")
        else None,
        "ttft_ms_p95_mean": round(statistics.mean(collect("ttft_ms_p95")), 4)
        if collect("ttft_ms_p95")
        else None,
        "tpot_ms_mean": round(statistics.mean(collect("tpot_ms_mean")), 4)
        if collect("tpot_ms_mean")
        else None,
        "latency_ms_mean": round(statistics.mean(collect("latency_ms_mean")), 4)
        if collect("latency_ms_mean")
        else None,
        "latency_ms_p95_mean": round(statistics.mean(collect("latency_ms_p95")), 4)
        if collect("latency_ms_p95")
        else None,
        "max_waiting_mean": round(statistics.mean(collect("max_waiting")), 4)
        if collect("max_waiting")
        else None,
        "max_active_mean": round(statistics.mean(collect("max_active")), 4)
        if collect("max_active")
        else None,
        "num_steps_mean": round(statistics.mean(collect("num_steps")), 4)
        if collect("num_steps")
        else None,
        "total_completion_tokens_mean": round(statistics.mean(collect("total_completion_tokens")), 4),
        "completed_requests_mean": round(statistics.mean(collect("completed_requests")), 4),
        "spec_accept_rate_mean": round(statistics.mean(collect("accept_rate")), 6)
        if collect("accept_rate")
        else None,
    }
    return summary


def build_diff(report: dict[str, Any]) -> dict[str, Any]:
    if "v1" not in report["variants"] or "v2" not in report["variants"]:
        return {}
    v1 = report["variants"]["v1"]["summary"]
    v2 = report["variants"]["v2"]["summary"]
    diff_keys = [
        "wall_time_s_mean",
        "request_s_mean",
        "prefill_tok_s_mean",
        "decode_tok_s_mean",
        "end_to_end_tok_s_mean",
        "queue_wait_ms_mean",
        "ttft_ms_mean",
        "ttft_ms_p95_mean",
        "tpot_ms_mean",
        "latency_ms_mean",
        "latency_ms_p95_mean",
        "max_waiting_mean",
        "max_active_mean",
        "num_steps_mean",
    ]
    diffs: dict[str, Any] = {}
    for key in diff_keys:
        if v1.get(key) is None or v2.get(key) is None:
            continue
        diffs[key] = {
            "v1": v1[key],
            "v2": v2[key],
            "delta_v2_minus_v1": round(float(v2[key]) - float(v1[key]), 6),
        }
    return diffs


def print_run_report(version: str, index: int, run: dict[str, Any]) -> None:
    print(f"\n=== {version} run {index} ===")
    print(f"wall_time_s        : {run['wall_time_s']}")
    print(f"request_s          : {run['request_s']}")
    print(f"prefill_tok_s      : {run['prefill_tok_s']}")
    print(f"decode_tok_s       : {run['decode_tok_s']}")
    print(f"end_to_end_tok_s   : {run['end_to_end_tok_s']}")
    print(f"queue_wait_ms_mean : {run['queue_wait_ms_mean']}")
    print(f"queue_wait_ms_p95  : {run['queue_wait_ms_p95']}")
    print(f"ttft_ms_mean       : {run['ttft_ms_mean']}")
    print(f"ttft_ms_p95        : {run['ttft_ms_p95']}")
    print(f"tpot_ms_mean       : {run['tpot_ms_mean']}")
    print(f"latency_ms_mean    : {run['latency_ms_mean']}")
    print(f"latency_ms_p95     : {run['latency_ms_p95']}")
    print(f"max_waiting        : {run['max_waiting']}")
    print(f"max_running        : {run['max_running']}")
    print(f"max_active         : {run['max_active']}")
    print(f"num_steps          : {run['num_steps']}")
    for i, sample in enumerate(run.get("samples", []), start=1):
        print(f"sample[{i}]         : {sample}")


def print_variant_summary(version: str, summary: dict[str, Any]) -> None:
    print(f"\n=== {version} summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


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
    request_plan, total_prompt_tokens, requested_output_tokens = build_request_plan(args)
    quant_config = _try_read_quant_config(model_path)
    variants = ["v1", "v2"] if args.model_runner_version == "both" else [args.model_runner_version]

    report: dict[str, Any] = {
        "label": label,
        "model_path": model_path,
        "speculative_model": speculative_model,
        "variants": {},
        "diff": {},
        "runtime_config": {
            "tensor_parallel_size": args.tensor_parallel_size,
            "data_parallel_size": args.data_parallel_size,
            "base_dist_port": args.base_dist_port,
            "max_model_len": args.max_model_len,
            "max_num_seqs": args.max_num_seqs,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "max_num_partial_prefills": args.max_num_partial_prefills,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "enable_chunked_prefill": args.enable_chunked_prefill,
            "enforce_eager": args.enforce_eager,
            "quantization": args.quantization,
            "visible_gpu_ids": args.gpu_ids,
        },
        "workload_config": {
            "num_requests": args.num_requests,
            "arrival_batch_size": args.arrival_batch_size,
            "arrival_interval_ms": args.arrival_interval_ms,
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
    }

    print(f"model_path={model_path}")
    print(f"label={label}")
    print(f"model_runner_versions={','.join(variants)}")
    print(
        "runtime_config="
        f"tp={args.tensor_parallel_size}, "
        f"dp={args.data_parallel_size}, "
        f"max_model_len={args.max_model_len}, "
        f"max_num_seqs={args.max_num_seqs}, "
        f"max_num_batched_tokens={args.max_num_batched_tokens}, "
        f"chunked_prefill={args.enable_chunked_prefill}, "
        f"max_num_partial_prefills={args.max_num_partial_prefills}, "
        f"enforce_eager={args.enforce_eager}"
    )
    print(
        "workload_config="
        f"num_requests={args.num_requests}, "
        f"arrival_batch_size={args.arrival_batch_size}, "
        f"arrival_interval_ms={args.arrival_interval_ms}, "
        f"input_len={args.input_len}, "
        f"output_len={args.output_len}, "
        f"random_lens={args.random_lens}"
    )
    if speculative_model:
        print(
            "speculative_config="
            f"model={speculative_model}, "
            f"num_speculative_tokens={args.num_speculative_tokens}"
        )
    if quant_config:
        print(f"quantization_config={quant_config}")

    for variant_index, version in enumerate(variants):
        llm = None
        try:
            llm = LLM(
                model_path,
                model_runner_version=version,
                enforce_eager=args.enforce_eager,
                tensor_parallel_size=args.tensor_parallel_size,
                data_parallel_size=args.data_parallel_size,
                base_dist_port=args.base_dist_port + variant_index * 32,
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
                warmup_plan = build_warmup_plan(request_plan, args.warmup_requests)
                _ = run_online_iteration(
                    llm,
                    warmup_plan,
                    temperature=args.temperature,
                    ignore_eos=args.ignore_eos,
                    idle_sleep_s=args.idle_sleep_ms / 1000.0,
                    print_samples=0,
                )
                clear_prefix_cache(llm.scheduler.block_manager)

            variant_report = {"runs": [], "summary": {}}
            for run_index in range(args.runs):
                clear_prefix_cache(llm.scheduler.block_manager)
                run = run_online_iteration(
                    llm,
                    request_plan,
                    temperature=args.temperature,
                    ignore_eos=args.ignore_eos,
                    idle_sleep_s=args.idle_sleep_ms / 1000.0,
                    print_samples=args.print_samples,
                )
                run["iteration"] = run_index + 1
                variant_report["runs"].append(run)
                print_run_report(version, run_index + 1, run)
            variant_report["summary"] = summarize_runs(variant_report["runs"])
            report["variants"][version] = variant_report
            print_variant_summary(version, variant_report["summary"])
        finally:
            if llm is not None:
                llm.exit()

    report["diff"] = build_diff(report)
    if report["diff"]:
        print("\n=== v1 vs v2 diff ===")
        print(json.dumps(report["diff"], indent=2, ensure_ascii=False))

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
