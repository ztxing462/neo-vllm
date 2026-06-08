#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Optional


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


def _sync_cuda() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def clear_prefix_cache(block_manager: Any) -> None:
    block_manager.hash_to_block_id.clear()
    if getattr(block_manager, "hash_to_draft_block_id", None) is not None:
        block_manager.hash_to_draft_block_id.clear()


def build_exact_token_ids(tokenizer, label: str, target_len: int) -> list[int]:
    if target_len <= 0:
        raise ValueError("target_len must be > 0")

    pieces: list[int] = []
    segment = 0
    while len(pieces) < target_len:
        text = (
            f"[{label}] scheduler benchmark segment {segment}. "
            "This prompt is intentionally deterministic so that token lengths stay stable. "
            "It mixes short and long requests to expose decode-first scheduling behavior. "
        )
        pieces.extend(tokenizer.encode(text, add_special_tokens=False))
        segment += 1
    return pieces[:target_len]


@dataclass
class SeqSnapshot:
    label: str
    seq_id: int
    status: str
    prompt_tokens: int
    processed_tokens: int
    cached_tokens: int
    completion_tokens: int
    tokens_to_process: Optional[int]
    blocks: int


@dataclass
class BatchTrace:
    phase: str
    seqs: list[SeqSnapshot]
    prefill_tokens: int
    new_completion_tokens: int
    elapsed_ms: float


@dataclass
class StepTrace:
    step: int
    injected_labels: list[str]
    waiting_before: list[str]
    running_before: list[str]
    batches: list[BatchTrace]
    waiting_after: list[str]
    running_after: list[str]
    active_after: list[SeqSnapshot]


class TraceState:
    def __init__(self):
        self.seq_id_to_label: dict[int, str] = {}
        self.submit_times: dict[int, float] = {}
        self.first_token_at: dict[int, float] = {}
        self.finish_at: dict[int, float] = {}
        self.completion_steps: dict[int, list[int]] = {}
        self.step_traces: list[StepTrace] = []
        self.prefill_tokens = 0
        self.decode_tokens = 0

    def label(self, seq_id: int) -> str:
        return self.seq_id_to_label.get(seq_id, f"seq_{seq_id}")


def seq_snapshot(state: TraceState, seq) -> SeqSnapshot:
    return SeqSnapshot(
        label=state.label(seq.seq_id),
        seq_id=seq.seq_id,
        status=seq.status.name,
        prompt_tokens=seq.num_prompt_tokens,
        processed_tokens=seq.num_processed_tokens,
        cached_tokens=seq.num_cached_tokens,
        completion_tokens=seq.num_completion_tokens,
        tokens_to_process=seq.num_tokens_to_process,
        blocks=len(seq.block_table),
    )


def add_named_request(llm, state: TraceState, label: str, prompt_token_ids: list[int], max_tokens: int) -> int:
    from nanovllm import SamplingParams

    sampling_params = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    seq_id = llm.add_request(prompt_token_ids, sampling_params)
    state.seq_id_to_label[seq_id] = label
    state.submit_times[seq_id] = perf_counter()
    state.completion_steps[seq_id] = []
    return seq_id


def run_one_step(llm, state: TraceState, step: int, injected_labels: Optional[list[str]] = None) -> None:
    injected_labels = injected_labels or []
    waiting_before = [state.label(seq.seq_id) for seq in llm.scheduler.waiting]
    running_before = [state.label(seq.seq_id) for seq in llm.scheduler.running]
    scheduled_batches = llm.scheduler.schedule_batches()

    batch_traces: list[BatchTrace] = []
    for batch in scheduled_batches:
        seqs = batch.seqs
        if not seqs:
            continue
        is_prefill = batch.is_prefill
        snapshots = [seq_snapshot(state, seq) for seq in seqs]
        batch_prefill_tokens = 0
        if is_prefill:
            batch_prefill_tokens = sum(
                seq.num_tokens_to_process
                if seq.num_tokens_to_process is not None
                else max(0, seq.num_prompt_tokens - seq.num_processed_tokens)
                for seq in seqs
            )

        old_completion_lens = [seq.num_completion_tokens for seq in seqs]
        t0 = perf_counter()
        token_ids = llm._run_batch_dp(seqs, is_prefill)
        _sync_cuda()
        elapsed_ms = (perf_counter() - t0) * 1000.0
        completed_at = perf_counter()

        llm.scheduler.postprocess(seqs, token_ids)
        if llm.data_parallel_size == 1 and llm.model_runner is not None:
            llm.model_runner.call("release_finished_state_slots", seqs)
        llm._cleanup_finished_mappings(seqs)

        batch_new_completion_tokens = 0
        for seq, old_len in zip(seqs, old_completion_lens):
            new_len = seq.num_completion_tokens
            new_tokens = max(0, new_len - old_len)
            batch_new_completion_tokens += new_tokens
            if new_tokens > 0:
                if seq.seq_id not in state.first_token_at:
                    state.first_token_at[seq.seq_id] = completed_at
                state.completion_steps.setdefault(seq.seq_id, []).extend([step] * new_tokens)
            if seq.is_finished:
                state.finish_at[seq.seq_id] = completed_at

        if is_prefill:
            state.prefill_tokens += batch_prefill_tokens
        else:
            state.decode_tokens += batch_new_completion_tokens

        batch_traces.append(
            BatchTrace(
                phase="prefill" if is_prefill else "decode",
                seqs=snapshots,
                prefill_tokens=batch_prefill_tokens,
                new_completion_tokens=batch_new_completion_tokens,
                elapsed_ms=round(elapsed_ms, 3),
            )
        )

    waiting_after = [state.label(seq.seq_id) for seq in llm.scheduler.waiting]
    running_after = [state.label(seq.seq_id) for seq in llm.scheduler.running]
    active_after = [seq_snapshot(state, seq) for seq in llm.scheduler.running]
    state.step_traces.append(
        StepTrace(
            step=step,
            injected_labels=list(injected_labels),
            waiting_before=waiting_before,
            running_before=running_before,
            batches=batch_traces,
            waiting_after=waiting_after,
            running_after=running_after,
            active_after=active_after,
        )
    )


def mean_nth_completion_step(state: TraceState, seq_ids: list[int], token_index: int) -> Optional[float]:
    steps: list[int] = []
    nth = token_index - 1
    for seq_id in seq_ids:
        hist = state.completion_steps.get(seq_id, [])
        if len(hist) > nth:
            steps.append(hist[nth])
    if not steps:
        return None
    return round(statistics.mean(steps), 4)


def ttft_summary_ms(state: TraceState, seq_ids: list[int]) -> dict[str, Optional[float]]:
    values: list[float] = []
    for seq_id in seq_ids:
        if seq_id not in state.first_token_at:
            continue
        values.append((state.first_token_at[seq_id] - state.submit_times[seq_id]) * 1000.0)
    if not values:
        return {"mean": None, "p50": None, "p95": None}
    return {
        "mean": round(statistics.mean(values), 4),
        "p50": round(percentile(values, 0.50), 4),
        "p95": round(percentile(values, 0.95), 4),
    }


def first_seq_batch(step_trace: StepTrace, label: str) -> Optional[BatchTrace]:
    for batch in step_trace.batches:
        for seq in batch.seqs:
            if seq.label == label:
                return batch
    return None


def first_seq_snapshot(step_trace: StepTrace, label: str) -> Optional[SeqSnapshot]:
    for batch in step_trace.batches:
        for seq in batch.seqs:
            if seq.label == label:
                return seq
    return None


def select_trace_window(step_traces: list[StepTrace], focus_step: Optional[int], limit: int) -> list[dict[str, Any]]:
    if not step_traces or limit <= 0:
        return []
    if focus_step is None:
        return [asdict(item) for item in step_traces[:limit]]
    start = max(0, focus_step - 2)
    end = min(len(step_traces), start + limit)
    return [asdict(item) for item in step_traces[start:end]]


def make_runtime_kwargs(args: argparse.Namespace, enable_chunked_prefill: bool) -> dict[str, Any]:
    kwargs = {
        "model_runner_version": args.model_runner_version,
        "enforce_eager": args.enforce_eager,
        "tensor_parallel_size": args.tensor_parallel_size,
        "data_parallel_size": args.data_parallel_size,
        "base_dist_port": args.base_dist_port,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "max_num_partial_prefills": args.max_num_partial_prefills,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enable_chunked_prefill": enable_chunked_prefill,
        "quantization": args.quantization,
    }
    return kwargs


def ensure_idle(llm) -> None:
    if not llm.is_finished():
        raise RuntimeError("Expected engine to be idle before starting the next scenario.")


def run_mixed_arrival(llm, tokenizer, args: argparse.Namespace, variant_label: str) -> dict[str, Any]:
    ensure_idle(llm)
    clear_prefix_cache(llm.scheduler.block_manager)
    state = TraceState()

    initial_seq_ids: list[int] = []
    for i in range(args.decode_seqs):
        prompt = build_exact_token_ids(tokenizer, f"{variant_label}-decode-{i}", args.decode_prompt_len)
        seq_id = add_named_request(llm, state, f"decode_{i}", prompt, args.decode_output_len)
        initial_seq_ids.append(seq_id)

    step = 1
    run_one_step(llm, state, step)

    long_prompt = build_exact_token_ids(tokenizer, f"{variant_label}-long", args.long_prompt_len)
    long_seq_id = add_named_request(llm, state, "long_waiting", long_prompt, args.long_output_len)
    step += 1
    run_one_step(llm, state, step, injected_labels=["long_waiting"])

    while not llm.is_finished():
        step += 1
        run_one_step(llm, state, step)

    contention_step = state.step_traces[1] if len(state.step_traces) > 1 else None
    contention_phases = [batch.phase for batch in contention_step.batches] if contention_step else []
    long_batch = first_seq_batch(contention_step, "long_waiting") if contention_step else None
    long_snapshot = first_seq_snapshot(contention_step, "long_waiting") if contention_step else None

    return {
        "scenario": "mixed_arrival",
        "variant": variant_label,
        "total_steps": len(state.step_traces),
        "prefill_tokens": state.prefill_tokens,
        "decode_tokens": state.decode_tokens,
        "initial_decode_ttft_ms": ttft_summary_ms(state, initial_seq_ids),
        "long_request_ttft_ms": ttft_summary_ms(state, [long_seq_id]),
        "initial_decode_second_token_step_mean": mean_nth_completion_step(state, initial_seq_ids, 2),
        "initial_decode_third_token_step_mean": mean_nth_completion_step(state, initial_seq_ids, 3),
        "long_request_first_token_step": mean_nth_completion_step(state, [long_seq_id], 1),
        "contention_step": {
            "step": contention_step.step if contention_step else None,
            "phases": contention_phases,
            "long_prefill_tokens": long_batch.prefill_tokens if long_batch and long_batch.phase == "prefill" else 0,
            "long_blocks": long_snapshot.blocks if long_snapshot else None,
            "long_cached_tokens": long_snapshot.cached_tokens if long_snapshot else None,
            "long_tokens_to_process": long_snapshot.tokens_to_process if long_snapshot else None,
        },
        "steps": select_trace_window(
            state.step_traces,
            contention_step.step if contention_step else None,
            args.trace_steps,
        ),
    }


def run_until_idle(llm, state: TraceState, start_step: int) -> int:
    step = start_step
    while not llm.is_finished():
        step += 1
        run_one_step(llm, state, step)
    return step


def run_prefix_probe(
    llm,
    tokenizer,
    args: argparse.Namespace,
    variant_label: str,
    *,
    warm_prefix: bool,
) -> dict[str, Any]:
    ensure_idle(llm)
    clear_prefix_cache(llm.scheduler.block_manager)
    state = TraceState()

    prefix_ids = build_exact_token_ids(tokenizer, f"{variant_label}-prefix", args.prefix_len)
    suffix_ids = build_exact_token_ids(tokenizer, f"{variant_label}-suffix", args.prefix_suffix_len)

    step = 0
    if warm_prefix:
        warmup_state = TraceState()
        warmup_id = add_named_request(llm, warmup_state, "warmup_prefix", prefix_ids, 1)
        _ = run_until_idle(llm, warmup_state, step)
        if warmup_id not in warmup_state.finish_at:
            raise RuntimeError("Warmup prefix request did not finish as expected.")
        state = TraceState()
        step = 0

    bg_seq_ids: list[int] = []
    for i in range(args.prefix_background_decode_seqs):
        prompt = build_exact_token_ids(
            tokenizer,
            f"{variant_label}-prefix-bg-{i}",
            args.decode_prompt_len,
        )
        seq_id = add_named_request(llm, state, f"bg_decode_{i}", prompt, args.decode_output_len)
        bg_seq_ids.append(seq_id)

    step += 1
    run_one_step(llm, state, step)

    probe_prompt = prefix_ids + suffix_ids
    probe_seq_id = add_named_request(llm, state, "probe", probe_prompt, args.long_output_len)
    step += 1
    run_one_step(llm, state, step, injected_labels=["probe"])

    while not llm.is_finished():
        step += 1
        run_one_step(llm, state, step)

    contention_step = None
    for item in state.step_traces:
        if "probe" in item.injected_labels:
            contention_step = item
            break

    probe_batch = first_seq_batch(contention_step, "probe") if contention_step else None
    probe_snapshot = first_seq_snapshot(contention_step, "probe") if contention_step else None
    contention_phases = [batch.phase for batch in contention_step.batches] if contention_step else []

    return {
        "scenario": "prefix_probe",
        "variant": variant_label,
        "warm_prefix": warm_prefix,
        "total_steps": len(state.step_traces),
        "prefill_tokens": state.prefill_tokens,
        "decode_tokens": state.decode_tokens,
        "background_decode_second_token_step_mean": mean_nth_completion_step(state, bg_seq_ids, 2),
        "probe_ttft_ms": ttft_summary_ms(state, [probe_seq_id]),
        "probe_first_token_step": mean_nth_completion_step(state, [probe_seq_id], 1),
        "contention_step": {
            "step": contention_step.step if contention_step else None,
            "phases": contention_phases,
            "probe_prefill_tokens": probe_batch.prefill_tokens if probe_batch and probe_batch.phase == "prefill" else 0,
            "probe_cached_tokens": probe_snapshot.cached_tokens if probe_snapshot else None,
            "probe_blocks": probe_snapshot.blocks if probe_snapshot else None,
            "probe_tokens_to_process": probe_snapshot.tokens_to_process if probe_snapshot else None,
        },
        "steps": select_trace_window(
            state.step_traces,
            contention_step.step if contention_step else None,
            args.trace_steps,
        ),
    }


def diff_mixed_results(baseline: dict[str, Any], unified: dict[str, Any]) -> dict[str, Any]:
    return {
        "contention_step_phases": {
            "baseline": baseline["contention_step"]["phases"],
            "unified": unified["contention_step"]["phases"],
        },
        "initial_decode_second_token_step_mean": {
            "baseline": baseline["initial_decode_second_token_step_mean"],
            "unified": unified["initial_decode_second_token_step_mean"],
        },
        "long_request_first_token_step": {
            "baseline": baseline["long_request_first_token_step"],
            "unified": unified["long_request_first_token_step"],
        },
        "long_prefill_tokens_on_contention_step": {
            "baseline": baseline["contention_step"]["long_prefill_tokens"],
            "unified": unified["contention_step"]["long_prefill_tokens"],
        },
        "long_blocks_on_contention_step": {
            "baseline": baseline["contention_step"]["long_blocks"],
            "unified": unified["contention_step"]["long_blocks"],
        },
        "initial_decode_ttft_ms_mean": {
            "baseline": baseline["initial_decode_ttft_ms"]["mean"],
            "unified": unified["initial_decode_ttft_ms"]["mean"],
        },
        "long_request_ttft_ms_mean": {
            "baseline": baseline["long_request_ttft_ms"]["mean"],
            "unified": unified["long_request_ttft_ms"]["mean"],
        },
    }


def diff_prefix_results(cold: dict[str, Any], warm: dict[str, Any]) -> dict[str, Any]:
    return {
        "contention_step_phases": {
            "cold": cold["contention_step"]["phases"],
            "warm": warm["contention_step"]["phases"],
        },
        "probe_cached_tokens": {
            "cold": cold["contention_step"]["probe_cached_tokens"],
            "warm": warm["contention_step"]["probe_cached_tokens"],
        },
        "probe_prefill_tokens": {
            "cold": cold["contention_step"]["probe_prefill_tokens"],
            "warm": warm["contention_step"]["probe_prefill_tokens"],
        },
        "probe_first_token_step": {
            "cold": cold["probe_first_token_step"],
            "warm": warm["probe_first_token_step"],
        },
        "background_decode_second_token_step_mean": {
            "cold": cold["background_decode_second_token_step_mean"],
            "warm": warm["background_decode_second_token_step_mean"],
        },
    }


def print_mixed_summary(diff: dict[str, Any]) -> None:
    print("\n=== mixed-arrival AB ===")
    print(
        "contention_step_phases : "
        f"baseline={diff['contention_step_phases']['baseline']} "
        f"unified={diff['contention_step_phases']['unified']}"
    )
    print(
        "initial_decode_2nd_tok : "
        f"baseline={diff['initial_decode_second_token_step_mean']['baseline']} "
        f"unified={diff['initial_decode_second_token_step_mean']['unified']}"
    )
    print(
        "long_first_token_step  : "
        f"baseline={diff['long_request_first_token_step']['baseline']} "
        f"unified={diff['long_request_first_token_step']['unified']}"
    )
    print(
        "long_prefill_tokens    : "
        f"baseline={diff['long_prefill_tokens_on_contention_step']['baseline']} "
        f"unified={diff['long_prefill_tokens_on_contention_step']['unified']}"
    )
    print(
        "long_blocks_first_step : "
        f"baseline={diff['long_blocks_on_contention_step']['baseline']} "
        f"unified={diff['long_blocks_on_contention_step']['unified']}"
    )
    print(
        "decode_ttft_ms_mean    : "
        f"baseline={diff['initial_decode_ttft_ms_mean']['baseline']} "
        f"unified={diff['initial_decode_ttft_ms_mean']['unified']}"
    )
    print(
        "long_ttft_ms_mean      : "
        f"baseline={diff['long_request_ttft_ms_mean']['baseline']} "
        f"unified={diff['long_request_ttft_ms_mean']['unified']}"
    )


def print_prefix_summary(variant: str, diff: dict[str, Any]) -> None:
    print(f"\n=== prefix-probe ({variant}) ===")
    print(
        "contention_step_phases : "
        f"cold={diff['contention_step_phases']['cold']} "
        f"warm={diff['contention_step_phases']['warm']}"
    )
    print(
        "probe_cached_tokens    : "
        f"cold={diff['probe_cached_tokens']['cold']} "
        f"warm={diff['probe_cached_tokens']['warm']}"
    )
    print(
        "probe_prefill_tokens   : "
        f"cold={diff['probe_prefill_tokens']['cold']} "
        f"warm={diff['probe_prefill_tokens']['warm']}"
    )
    print(
        "probe_first_token_step : "
        f"cold={diff['probe_first_token_step']['cold']} "
        f"warm={diff['probe_first_token_step']['warm']}"
    )
    print(
        "bg_decode_2nd_tok      : "
        f"cold={diff['background_decode_second_token_step_mean']['cold']} "
        f"warm={diff['background_decode_second_token_step_mean']['warm']}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run real-model scheduler A/B tests and print step-level scheduling evidence."
    )
    parser.add_argument("--model", "--model-path", dest="model_path", required=True)
    parser.add_argument("--gpu-ids", default="", help="Visible GPU ids, e.g. 0 or 0,1")
    parser.add_argument("--model-runner-version", default="v1", choices=["v1", "v2"])
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--data-parallel-size", type=int, default=1)
    parser.add_argument("--base-dist-port", type=int, default=2333)
    parser.add_argument("--quantization", default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--decode-seqs", type=int, default=4)
    parser.add_argument("--decode-prompt-len", type=int, default=64)
    parser.add_argument("--decode-output-len", type=int, default=8)
    parser.add_argument("--long-prompt-len", type=int, default=1281)
    parser.add_argument("--long-output-len", type=int, default=6)
    parser.add_argument("--prefix-len", type=int, default=512)
    parser.add_argument("--prefix-suffix-len", type=int, default=48)
    parser.add_argument("--prefix-background-decode-seqs", type=int, default=2)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--max-num-batched-tokens", type=int, default=None)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--max-num-partial-prefills", type=int, default=1)
    parser.add_argument("--trace-steps", type=int, default=4)
    parser.add_argument("--skip-prefix-probe", action="store_true")
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    if args.decode_seqs < 1:
        parser.error("--decode-seqs must be >= 1")
    if args.decode_prompt_len < 1 or args.decode_output_len < 1:
        parser.error("decode lengths must be >= 1")
    if args.long_prompt_len < 1 or args.long_output_len < 1:
        parser.error("long lengths must be >= 1")
    if args.prefix_len < 256 or args.prefix_len % 256 != 0:
        parser.error("--prefix-len must be a multiple of 256 so full cached blocks can be reused")
    if args.prefix_suffix_len < 1:
        parser.error("--prefix-suffix-len must be >= 1")
    if args.prefix_background_decode_seqs < 1:
        parser.error("--prefix-background-decode-seqs must be >= 1")

    derived_max_model_len = max(
        args.long_prompt_len,
        args.prefix_len + args.prefix_suffix_len,
        args.decode_prompt_len,
    )
    if args.max_model_len is None:
        args.max_model_len = derived_max_model_len
    if args.max_model_len < derived_max_model_len:
        parser.error("--max-model-len is smaller than one of the scenario prompt lengths")

    if args.max_num_batched_tokens is None:
        args.max_num_batched_tokens = args.max_model_len
    if args.max_num_batched_tokens < args.max_model_len:
        parser.error("--max-num-batched-tokens must be >= --max-model-len")
    return args


def main() -> int:
    args = parse_args()
    if args.gpu_ids:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_ids

    from transformers import AutoTokenizer
    from nanovllm import LLM

    model_path = os.path.expanduser(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)

    report: dict[str, Any] = {
        "model_path": model_path,
        "model_runner_version": args.model_runner_version,
        "runtime_config": {
            "tensor_parallel_size": args.tensor_parallel_size,
            "data_parallel_size": args.data_parallel_size,
            "base_dist_port": args.base_dist_port,
            "max_model_len": args.max_model_len,
            "max_num_seqs": args.max_num_seqs,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "max_num_partial_prefills": args.max_num_partial_prefills,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "enforce_eager": args.enforce_eager,
            "quantization": args.quantization,
            "visible_gpu_ids": args.gpu_ids,
        },
        "workload_config": {
            "decode_seqs": args.decode_seqs,
            "decode_prompt_len": args.decode_prompt_len,
            "decode_output_len": args.decode_output_len,
            "long_prompt_len": args.long_prompt_len,
            "long_output_len": args.long_output_len,
            "prefix_len": args.prefix_len,
            "prefix_suffix_len": args.prefix_suffix_len,
            "prefix_background_decode_seqs": args.prefix_background_decode_seqs,
            "trace_steps": args.trace_steps,
        },
        "variants": {},
        "diffs": {},
    }

    variant_flags = [("baseline_prefill_first", False), ("unified_decode_first", True)]
    for index, (variant_label, enable_chunked_prefill) in enumerate(variant_flags):
        llm = None
        try:
            llm = LLM(
                model_path,
                **make_runtime_kwargs(args, enable_chunked_prefill=enable_chunked_prefill),
            )
            mixed = run_mixed_arrival(llm, tokenizer, args, variant_label)
            variant_report: dict[str, Any] = {"mixed_arrival": mixed}
            if not args.skip_prefix_probe:
                cold = run_prefix_probe(
                    llm,
                    tokenizer,
                    args,
                    variant_label,
                    warm_prefix=False,
                )
                warm = run_prefix_probe(
                    llm,
                    tokenizer,
                    args,
                    variant_label,
                    warm_prefix=True,
                )
                variant_report["prefix_probe"] = {
                    "cold": cold,
                    "warm": warm,
                    "diff": diff_prefix_results(cold, warm),
                }
            report["variants"][variant_label] = variant_report
        finally:
            if llm is not None:
                llm.exit()
        if index == 0 and args.data_parallel_size == 1:
            _sync_cuda()

    baseline = report["variants"]["baseline_prefill_first"]["mixed_arrival"]
    unified = report["variants"]["unified_decode_first"]["mixed_arrival"]
    report["diffs"]["mixed_arrival"] = diff_mixed_results(baseline, unified)
    if not args.skip_prefix_probe:
        report["diffs"]["prefix_probe"] = {
            "baseline_prefill_first": report["variants"]["baseline_prefill_first"]["prefix_probe"]["diff"],
            "unified_decode_first": report["variants"]["unified_decode_first"]["prefix_probe"]["diff"],
        }

    print(f"model_path={model_path}")
    print(f"model_runner_version={args.model_runner_version}")
    print(
        "runtime_config="
        f"tp={args.tensor_parallel_size}, "
        f"dp={args.data_parallel_size}, "
        f"max_model_len={args.max_model_len}, "
        f"max_num_batched_tokens={args.max_num_batched_tokens}, "
        f"max_num_partial_prefills={args.max_num_partial_prefills}, "
        f"gpu_memory_utilization={args.gpu_memory_utilization}"
    )
    print(
        "workload_config="
        f"decode_seqs={args.decode_seqs}, "
        f"decode_prompt_len={args.decode_prompt_len}, "
        f"long_prompt_len={args.long_prompt_len}, "
        f"prefix_len={args.prefix_len}, "
        f"prefix_suffix_len={args.prefix_suffix_len}"
    )

    print_mixed_summary(report["diffs"]["mixed_arrival"])
    if not args.skip_prefix_probe:
        print_prefix_summary(
            "baseline_prefill_first",
            report["diffs"]["prefix_probe"]["baseline_prefill_first"],
        )
        print_prefix_summary(
            "unified_decode_first",
            report["diffs"]["prefix_probe"]["unified_decode_first"],
        )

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
