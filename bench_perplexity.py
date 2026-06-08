#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Teacher-forcing perplexity benchmark using nano-vllm-plus runtime."
    )
    parser.add_argument("--model", "--model-path", dest="model_path", required=True)
    parser.add_argument("--dataset", required=True, help="Local JSONL dataset path.")
    parser.add_argument("--label", default="")
    parser.add_argument("--gpu-ids", default="")
    parser.add_argument("--model-runner-version", default="v1", choices=["v1", "v2"])
    parser.add_argument("--quantization", default=None)
    parser.add_argument("--text-field", default="auto")
    parser.add_argument("--turn-index", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    if args.max_samples < 1 or args.max_length < 2:
        parser.error("--max-samples must be >= 1 and --max-length must be >= 2")
    return args


def _extract_text_auto(item: dict[str, Any], turn_index: int) -> str:
    candidate_fields = ("text", "content", "prompt", "question", "input")
    for field in candidate_fields:
        value = item.get(field)
        if isinstance(value, str) and value.strip():
            return value
    turns = item.get("turns")
    if isinstance(turns, list) and turns:
        idx = max(0, min(turn_index, len(turns) - 1))
        value = turns[idx]
        if isinstance(value, str):
            return value
    if isinstance(item.get("messages"), list):
        text_parts = []
        for message in item["messages"]:
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    text_parts.append(content)
        if text_parts:
            return "\n".join(text_parts)
    raise ValueError(f"Unable to infer text field from keys: {sorted(item.keys())}")


def extract_text(item: dict[str, Any], text_field: str, turn_index: int) -> str:
    if text_field == "auto":
        return _extract_text_auto(item, turn_index)
    value = item.get(text_field)
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        idx = max(0, min(turn_index, len(value) - 1))
        selected = value[idx]
        if isinstance(selected, str):
            return selected
    raise ValueError(f"Field {text_field!r} is missing or not text-like.")


def clear_prefix_cache(block_manager: Any) -> None:
    block_manager.hash_to_block_id.clear()
    if getattr(block_manager, "hash_to_draft_block_id", None) is not None:
        block_manager.hash_to_draft_block_id.clear()


def release_sequence_state_slot(runner: Any, seq_id: int) -> None:
    if not getattr(runner, "supports_linear_attention", False):
        return
    slot = runner.sequence_state_slots.pop(seq_id, None)
    if slot is None:
        return
    runner.reset_sequence_state_slot(slot)
    runner.free_sequence_state_slots.append(slot)


def compute_sample_nll(llm, token_ids: list[int]) -> tuple[float, int]:
    import torch
    import torch.nn.functional as F

    from nanovllm.engine.sequence import Sequence
    from nanovllm.sampling_params import SamplingParams
    from nanovllm.utils.context import reset_context

    if llm.data_parallel_size != 1 or llm.config.tensor_parallel_size != 1:
        raise RuntimeError("Perplexity benchmark only supports tensor_parallel_size=1 and data_parallel_size=1.")

    seq = Sequence(
        token_ids,
        SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True),
        block_size=llm.config.kvcache_block_size,
    )
    seq.num_tokens_to_process = len(token_ids) - 1

    block_manager = llm.scheduler.block_manager
    clear_prefix_cache(block_manager)
    if not block_manager.can_allocate(seq):
        raise RuntimeError(
            "BlockManager cannot allocate the evaluation sequence. "
            "Try reducing --max-length or increasing --max-model-len."
        )
    block_manager.allocate(seq)

    runner = llm.model_runner
    try:
        with torch.inference_mode():
            input_ids, positions = runner.prepare_prefill([seq])
            logits = runner.run_model(input_ids, positions, is_prefill=True)
            targets = torch.tensor(token_ids[1:], dtype=torch.long, device=logits.device)
            loss = F.cross_entropy(logits.float(), targets, reduction="sum")
            nll = float(loss.item())
            num_tokens = int(targets.numel())
            del logits, targets, input_ids, positions, loss
    finally:
        reset_context()
        block_manager.deallocate(seq)
        release_sequence_state_slot(runner, seq.seq_id)

    return nll, num_tokens


def main() -> int:
    args = parse_args()

    if args.gpu_ids:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_ids

    from nanovllm import LLM

    model_path = os.path.expanduser(args.model_path)
    dataset_path = os.path.expanduser(args.dataset)
    label = args.label or Path(model_path).name

    llm = None
    total_nll = 0.0
    total_eval_tokens = 0
    used_samples = 0
    skipped_samples = 0
    sample_lengths: list[int] = []

    try:
        llm = LLM(
            model_path,
            model_runner_version=args.model_runner_version,
            tensor_parallel_size=1,
            data_parallel_size=1,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_model_len,
            max_num_seqs=1,
            quantization=args.quantization,
            enforce_eager=args.enforce_eager,
            gpu_memory_utilization=0.9,
        )

        with open(dataset_path, encoding="utf-8") as f:
            for line in f:
                if used_samples >= args.max_samples:
                    break
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                text = extract_text(item, args.text_field, args.turn_index).strip()
                if not text:
                    skipped_samples += 1
                    continue
                token_ids = llm.tokenizer.encode(text, add_special_tokens=False)
                if len(token_ids) < 2:
                    skipped_samples += 1
                    continue
                token_ids = token_ids[: args.max_length]
                if len(token_ids) < 2:
                    skipped_samples += 1
                    continue
                nll, eval_tokens = compute_sample_nll(llm, token_ids)
                total_nll += nll
                total_eval_tokens += eval_tokens
                used_samples += 1
                sample_lengths.append(len(token_ids))
    finally:
        if llm is not None:
            llm.exit()

    if total_eval_tokens <= 0:
        raise SystemExit("No valid samples were evaluated.")

    mean_nll = total_nll / total_eval_tokens
    perplexity = math.exp(mean_nll)
    report = {
        "label": label,
        "model_path": model_path,
        "dataset": dataset_path,
        "text_field": args.text_field,
        "turn_index": args.turn_index,
        "model_runner_version": args.model_runner_version,
        "quantization": args.quantization,
        "used_samples": used_samples,
        "skipped_samples": skipped_samples,
        "total_eval_tokens": total_eval_tokens,
        "avg_tokens_per_sample": round(sum(sample_lengths) / max(len(sample_lengths), 1), 4),
        "mean_nll": round(mean_nll, 8),
        "perplexity": round(perplexity, 8),
    }

    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"saved_json={output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
