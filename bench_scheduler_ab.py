#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import types
from dataclasses import asdict, dataclass
from statistics import mean
from typing import Any


if sys.version_info < (3, 10):
    raise SystemExit("bench_scheduler_ab.py requires Python >= 3.10")


if "xxhash" not in sys.modules:
    class _FakeXXH64:
        def __init__(self):
            self._buf = bytearray()

        def update(self, data):
            self._buf.extend(data)

        def intdigest(self):
            return hash(bytes(self._buf)) & ((1 << 64) - 1)

    xxhash_stub = types.SimpleNamespace(xxh64=lambda: _FakeXXH64())
    sys.modules["xxhash"] = xxhash_stub


if "numpy" not in sys.modules:
    class _FakeArray:
        def __init__(self, data):
            self._data = list(data)

        def tobytes(self):
            return repr(self._data).encode("utf-8")

    numpy_stub = types.SimpleNamespace(array=lambda data: _FakeArray(data))
    sys.modules["numpy"] = numpy_stub


from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.sampling_params import SamplingParams


@dataclass
class TraceSeq:
    seq_id: int
    status: str
    prompt_tokens: int
    processed_tokens: int
    cached_tokens: int
    completion_tokens: int
    tokens_to_process: int | None
    blocks: int


@dataclass
class TraceBatch:
    phase: str
    seqs: list[TraceSeq]


@dataclass
class TraceResult:
    label: str
    batches: list[TraceBatch]
    waiting_seq_ids: list[int]
    running_seq_ids: list[int]


@dataclass
class ChunkAllocEvidence:
    prompt_tokens: int
    block_size: int
    total_blocks: int
    legacy_required_blocks: int
    legacy_can_admit: bool
    current_admitted: bool
    current_tokens_to_process: int | None
    current_blocks_allocated: int
    current_cached_tokens: int


@dataclass
class PrefixSkipEvidence:
    label: str
    prompt_tokens: int
    cached_tokens: int
    processed_tokens: int
    tokens_to_process: int | None
    blocks_allocated: int


@dataclass
class LatencyProxyResult:
    label: str
    total_steps: int
    first_step_completion_tokens: int
    running_first_token_step_mean: float
    waiting_first_token_step_mean: float
    first_token_steps_by_seq_id: dict[int, int]


def make_config(**overrides: Any):
    config = {
        "max_num_seqs": 4,
        "max_num_batched_tokens": 64,
        "max_num_partial_prefills": 1,
        "eos": -1,
        "enable_chunked_prefill": True,
        "speculative_model": None,
        "num_speculative_tokens": 0,
        "num_kvcache_blocks": 64,
        "num_draft_kvcache_blocks": 0,
        "kvcache_block_size": 256,
    }
    config.update(overrides)
    return types.SimpleNamespace(**config)


def make_sequence(token_ids: list[int], *, max_tokens: int = 4) -> Sequence:
    return Sequence(list(token_ids), SamplingParams(max_tokens=max_tokens, ignore_eos=True))


def add_running_decode_seq(scheduler: Scheduler, token_count: int, token_id: int = 1, *, max_tokens: int = 4) -> Sequence:
    seq = make_sequence([token_id] * token_count, max_tokens=max_tokens)
    seq.num_processed_tokens = seq.num_prompt_tokens
    seq.status = SequenceStatus.RUNNING
    scheduler.block_manager.allocate(seq)
    scheduler.running.append(seq)
    return seq


def trace_seq(seq: Sequence) -> TraceSeq:
    return TraceSeq(
        seq_id=seq.seq_id,
        status=seq.status.name,
        prompt_tokens=seq.num_prompt_tokens,
        processed_tokens=seq.num_processed_tokens,
        cached_tokens=seq.num_cached_tokens,
        completion_tokens=seq.num_completion_tokens,
        tokens_to_process=seq.num_tokens_to_process,
        blocks=len(seq.block_table),
    )


def trace_batches(batches) -> list[TraceBatch]:
    out: list[TraceBatch] = []
    for batch in batches:
        out.append(
            TraceBatch(
                phase="prefill" if batch.is_prefill else "decode",
                seqs=[trace_seq(seq) for seq in batch.seqs],
            )
        )
    return out


def run_schedule_trace(label: str, *, enable_chunked_prefill: bool) -> TraceResult:
    scheduler = Scheduler(
        make_config(
            enable_chunked_prefill=enable_chunked_prefill,
            max_num_seqs=4,
            max_num_batched_tokens=8,
            num_kvcache_blocks=64,
        )
    )
    for _ in range(4):
        add_running_decode_seq(scheduler, token_count=2, max_tokens=1)

    waiting = make_sequence([7] * 6, max_tokens=1)
    scheduler.add(waiting)

    batches = scheduler.schedule_batches()
    return TraceResult(
        label=label,
        batches=trace_batches(batches),
        waiting_seq_ids=[seq.seq_id for seq in scheduler.waiting],
        running_seq_ids=[seq.seq_id for seq in scheduler.running],
    )


def run_chunk_allocation_evidence() -> ChunkAllocEvidence:
    config = make_config(
        enable_chunked_prefill=True,
        max_num_seqs=2,
        max_num_batched_tokens=64,
        num_kvcache_blocks=1,
    )
    scheduler = Scheduler(config)
    waiting = make_sequence([7] * 300, max_tokens=1)
    legacy_required_blocks = waiting.num_blocks
    legacy_can_admit = config.num_kvcache_blocks >= legacy_required_blocks

    current_admitted = False
    current_tokens_to_process = None
    current_blocks_allocated = 0
    current_cached_tokens = 0
    scheduler.add(waiting)
    batches = scheduler.schedule_batches()
    if batches:
        current_admitted = True
        current_tokens_to_process = waiting.num_tokens_to_process
        current_blocks_allocated = len(waiting.block_table)
        current_cached_tokens = waiting.num_cached_tokens

    return ChunkAllocEvidence(
        prompt_tokens=waiting.num_prompt_tokens,
        block_size=config.kvcache_block_size,
        total_blocks=config.num_kvcache_blocks,
        legacy_required_blocks=legacy_required_blocks,
        legacy_can_admit=legacy_can_admit,
        current_admitted=current_admitted,
        current_tokens_to_process=current_tokens_to_process,
        current_blocks_allocated=current_blocks_allocated,
        current_cached_tokens=current_cached_tokens,
    )


def run_prefix_skip(label: str, *, warm_prefix: bool) -> PrefixSkipEvidence:
    scheduler = Scheduler(
        make_config(
            enable_chunked_prefill=True,
            max_num_seqs=2,
            max_num_batched_tokens=512,
            num_kvcache_blocks=8,
        )
    )
    prefix = [1] * 256
    suffix = [2] * 44
    if warm_prefix:
        warmup = make_sequence(prefix, max_tokens=1)
        scheduler.block_manager.allocate(warmup)
        scheduler.block_manager.deallocate(warmup)

    waiting = make_sequence(prefix + suffix, max_tokens=1)
    scheduler.add(waiting)
    batches = scheduler.schedule_batches()
    assert batches

    return PrefixSkipEvidence(
        label=label,
        prompt_tokens=waiting.num_prompt_tokens,
        cached_tokens=waiting.num_cached_tokens,
        processed_tokens=waiting.num_processed_tokens,
        tokens_to_process=waiting.num_tokens_to_process,
        blocks_allocated=len(waiting.block_table),
    )


def advance_one_step(scheduler: Scheduler, token_base: int) -> tuple[list[Any], int]:
    batches = scheduler.schedule_batches()
    first_step_completion_tokens = 0
    touched: list[tuple[Sequence, int]] = []
    for batch in batches:
        for seq in batch.seqs:
            touched.append((seq, seq.num_completion_tokens))
        token_ids = [token_base + i for i in range(len(batch.seqs))]
        scheduler.postprocess(batch.seqs, token_ids)
    for seq, old_completion in touched:
        first_step_completion_tokens += max(0, seq.num_completion_tokens - old_completion)
    return batches, first_step_completion_tokens


def simulate_latency_proxy(label: str, *, enable_chunked_prefill: bool) -> LatencyProxyResult:
    scheduler = Scheduler(
        make_config(
            enable_chunked_prefill=enable_chunked_prefill,
            max_num_seqs=4,
            max_num_batched_tokens=64,
            num_kvcache_blocks=64,
        )
    )

    running_decode_ids: list[int] = []
    waiting_ids: list[int] = []
    for _ in range(2):
        seq = add_running_decode_seq(scheduler, token_count=8, max_tokens=1)
        running_decode_ids.append(seq.seq_id)
    for token_id in (7, 8):
        seq = make_sequence([token_id] * 32, max_tokens=1)
        waiting_ids.append(seq.seq_id)
        scheduler.add(seq)

    first_token_steps: dict[int, int] = {}
    total_steps = 0
    first_step_completion_tokens = 0
    token_base = 10_000

    while not scheduler.is_finished():
        total_steps += 1
        batches, new_completion_tokens = advance_one_step(scheduler, token_base)
        if total_steps == 1:
            first_step_completion_tokens = new_completion_tokens
        token_base += 100
        for batch in batches:
            for seq in batch.seqs:
                if seq.num_completion_tokens > 0 and seq.seq_id not in first_token_steps:
                    first_token_steps[seq.seq_id] = total_steps

    running_steps = [first_token_steps[seq_id] for seq_id in running_decode_ids]
    waiting_steps = [first_token_steps[seq_id] for seq_id in waiting_ids]
    return LatencyProxyResult(
        label=label,
        total_steps=total_steps,
        first_step_completion_tokens=first_step_completion_tokens,
        running_first_token_step_mean=mean(running_steps),
        waiting_first_token_step_mean=mean(waiting_steps),
        first_token_steps_by_seq_id=first_token_steps,
    )


def build_report() -> dict[str, Any]:
    trace_a = run_schedule_trace("A_prefill_first", enable_chunked_prefill=False)
    trace_b = run_schedule_trace("B_decode_first_unified", enable_chunked_prefill=True)

    chunk_evidence = run_chunk_allocation_evidence()

    prefix_cold = run_prefix_skip("cold_prefix", warm_prefix=False)
    prefix_warm = run_prefix_skip("warm_prefix", warm_prefix=True)

    latency_a = simulate_latency_proxy("A_prefill_first", enable_chunked_prefill=False)
    latency_b = simulate_latency_proxy("B_decode_first_unified", enable_chunked_prefill=True)

    summary = {
        "decode_first_changed_running_priority": (
            latency_b.running_first_token_step_mean < latency_a.running_first_token_step_mean
        ),
        "incremental_prefill_enabled_admission": (
            chunk_evidence.current_admitted and not chunk_evidence.legacy_can_admit
        ),
        "prefix_skip_reduced_prefill_work": (
            prefix_warm.tokens_to_process is not None
            and prefix_cold.tokens_to_process is not None
            and prefix_warm.tokens_to_process < prefix_cold.tokens_to_process
        ),
    }

    return {
        "schedule_trace_ab": {
            "A_prefill_first": asdict(trace_a),
            "B_decode_first_unified": asdict(trace_b),
        },
        "chunk_allocation_evidence": asdict(chunk_evidence),
        "prefix_skip_evidence": {
            "cold_prefix": asdict(prefix_cold),
            "warm_prefix": asdict(prefix_warm),
        },
        "latency_proxy_ab": {
            "A_prefill_first": asdict(latency_a),
            "B_decode_first_unified": asdict(latency_b),
        },
        "summary": summary,
    }


def print_human_report(report: dict[str, Any]) -> None:
    trace_a = report["schedule_trace_ab"]["A_prefill_first"]
    trace_b = report["schedule_trace_ab"]["B_decode_first_unified"]
    chunk = report["chunk_allocation_evidence"]
    cold = report["prefix_skip_evidence"]["cold_prefix"]
    warm = report["prefix_skip_evidence"]["warm_prefix"]
    latency_a = report["latency_proxy_ab"]["A_prefill_first"]
    latency_b = report["latency_proxy_ab"]["B_decode_first_unified"]
    summary = report["summary"]

    print("== Scheduler A/B ==")
    print()
    print("[1] 调度轨迹证据")
    print(f"A batches: {[batch['phase'] for batch in trace_a['batches']]}")
    print(f"B batches: {[batch['phase'] for batch in trace_b['batches']]}")
    print(f"A waiting after step1: {trace_a['waiting_seq_ids']}")
    print(f"B waiting after step1: {trace_b['waiting_seq_ids']}")
    print()
    print("[2] chunk 分配证据")
    print(
        "legacy_required_blocks="
        f"{chunk['legacy_required_blocks']} legacy_can_admit={chunk['legacy_can_admit']} "
        f"current_admitted={chunk['current_admitted']} "
        f"current_tokens_to_process={chunk['current_tokens_to_process']} "
        f"current_blocks_allocated={chunk['current_blocks_allocated']}"
    )
    print()
    print("[3] prefix 跳算证据")
    print(
        f"cold: cached={cold['cached_tokens']} processed={cold['processed_tokens']} "
        f"to_process={cold['tokens_to_process']} blocks={cold['blocks_allocated']}"
    )
    print(
        f"warm: cached={warm['cached_tokens']} processed={warm['processed_tokens']} "
        f"to_process={warm['tokens_to_process']} blocks={warm['blocks_allocated']}"
    )
    print()
    print("[4] scheduler-step 延迟代理")
    print(
        f"A running_first_token_step_mean={latency_a['running_first_token_step_mean']:.2f} "
        f"waiting_first_token_step_mean={latency_a['waiting_first_token_step_mean']:.2f} "
        f"step1_completion_tokens={latency_a['first_step_completion_tokens']}"
    )
    print(
        f"B running_first_token_step_mean={latency_b['running_first_token_step_mean']:.2f} "
        f"waiting_first_token_step_mean={latency_b['waiting_first_token_step_mean']:.2f} "
        f"step1_completion_tokens={latency_b['first_step_completion_tokens']}"
    )
    print()
    print("[Summary]")
    for key, value in summary.items():
        print(f"{key}={value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Produce one-shot scheduler A/B evidence without loading a model."
    )
    parser.add_argument(
        "--output-json",
        default="",
        help="Optional path to save the full report as JSON.",
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Print only JSON to stdout.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report()
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    if args.json_only:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_human_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
