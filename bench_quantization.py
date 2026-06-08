#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import random
import statistics
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nanovllm import LLM


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark quantized checkpoints in nano-vLLM.")
    p.add_argument("--model", "--model-path", dest="model", type=str, default=None,
                   help="Single model path to benchmark. Useful for quant-only runs.")
    p.add_argument("--fp-model", "--fp-model-path", dest="fp_model", type=str, default=None,
                   help="Optional FP/BF16 baseline model path.")
    p.add_argument("--quant-model", "--quant-model-path", dest="quant_model", type=str, default=None,
                   help="Optional quantized model path (e.g. llmcompressor exported compressed-tensors model).")
    p.add_argument("--quantization", type=str, default=None,
                   help="Force quantization backend name, e.g. compressed-tensors.")
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--max-num-batched-tokens", type=int, default=4096)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--num-prompts", "--num-seqs", dest="num_prompts", type=int, default=32)
    p.add_argument("--input-len", type=int, default=256)
    p.add_argument("--max-tokens", "--output-len", dest="max_tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--ignore-eos", dest="ignore_eos", action="store_true")
    p.add_argument("--respect-eos", dest="ignore_eos", action="store_false")
    p.set_defaults(ignore_eos=False)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup", type=int, default=1,
                   help="Number of warmup runs before timing.")
    p.add_argument("--runs", type=int, default=3,
                   help="Number of timed runs.")
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--cuda-device", type=int, default=0,
                   help="Device index used for memory stats. Best-effort for single-GPU TP=1.")
    p.add_argument("--output-json", type=str, default=None)
    return p.parse_args()


def make_prompts(model_path: str, num_prompts: int, input_len: int, seed: int):
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_path)
    vocab_size = int(getattr(cfg, "vocab_size", 32000))
    rng = random.Random(seed)
    # Avoid very small ids and common special-token region where possible.
    low = min(100, max(1, vocab_size // 1000))
    high = max(low + 1, vocab_size - 1)
    prompts = []
    for _ in range(num_prompts):
        prompts.append([rng.randint(low, high) for _ in range(input_len)])
    return prompts


def bytes_to_mib(x: int | float) -> float:
    return float(x) / (1024 ** 2)


def summarize_runtime_backends(llm: "LLM"):
    from nanovllm.quantization.awq import AwqLinearMethod
    from nanovllm.quantization.fp8 import Fp8LinearMethod

    summary = {
        "linear_layers": 0,
        "awq_linear_layers": 0,
        "fp8_linear_layers": 0,
        "dense_linear_layers": 0,
        "weight_dtypes": [],
        "uses_scaled_mm_backend": False,
        "fp8_schemes": [],
        "fp8_fallback_count": 0,
        "fp8_fallback_reasons": {},
    }
    weight_dtypes = set()
    fp8_schemes = set()
    model_runner = getattr(llm, "model_runner", None)
    model = getattr(model_runner, "model", None)
    if model is None:
        return summary
    for module in model.modules():
        if not hasattr(module, "quant_method"):
            continue
        summary["linear_layers"] += 1
        if isinstance(module.quant_method, AwqLinearMethod):
            summary["awq_linear_layers"] += 1
        elif isinstance(module.quant_method, Fp8LinearMethod):
            summary["fp8_linear_layers"] += 1
            fp8_schemes.add(module.quant_method.fp8_scheme)
            if module.quant_method.fp8_scheme == "w8a8_static":
                summary["uses_scaled_mm_backend"] = True
            fallback_stats = getattr(module, "_nanovllm_fp8_fallback_stats", {}).get(module.quant_method.fp8_scheme, {})
            summary["fp8_fallback_count"] += int(fallback_stats.get("count", 0))
            for reason, count in (fallback_stats.get("reasons", {}) or {}).items():
                summary["fp8_fallback_reasons"][reason] = summary["fp8_fallback_reasons"].get(reason, 0) + int(count)
        else:
            summary["dense_linear_layers"] += 1
        weight = getattr(module, "qweight", None)
        if weight is None:
            weight = getattr(module, "weight", None)
        if weight is not None and hasattr(weight, "dtype"):
            weight_dtypes.add(str(weight.dtype))
    summary["weight_dtypes"] = sorted(weight_dtypes)
    summary["fp8_schemes"] = sorted(fp8_schemes)
    return summary


def reset_runtime_debug_counters(llm: "LLM"):
    model_runner = getattr(llm, "model_runner", None)
    model = getattr(model_runner, "model", None)
    if model is None:
        return
    for module in model.modules():
        if hasattr(module, "_nanovllm_fp8_fallback_stats"):
            module._nanovllm_fp8_fallback_stats = {}


def benchmark_once(model_path: str, prompts, args, label: str):
    import torch

    from nanovllm import LLM, SamplingParams

    if torch.cuda.is_available():
        torch.cuda.set_device(args.cuda_device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(args.cuda_device)
        torch.cuda.synchronize(args.cuda_device)

    load_t0 = time.perf_counter()
    llm = LLM(
        model_path,
        enforce_eager=args.enforce_eager,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        quantization=args.quantization,
    )
    load_time_s = time.perf_counter() - load_t0

    sampling_params = [
        SamplingParams(
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            ignore_eos=args.ignore_eos,
        )
        for _ in prompts
    ]

    for _ in range(max(args.warmup, 0)):
        _ = llm.generate(prompts, sampling_params, use_tqdm=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize(args.cuda_device)
    reset_runtime_debug_counters(llm)

    run_times = []
    run_output_tokens = []
    last_outputs = None
    for _ in range(max(args.runs, 1)):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(args.cuda_device)
            torch.cuda.synchronize(args.cuda_device)
        t0 = time.perf_counter()
        outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize(args.cuda_device)
        dt = time.perf_counter() - t0
        total_output_tokens = sum(len(o["token_ids"]) for o in outputs)
        run_times.append(dt)
        run_output_tokens.append(total_output_tokens)
        last_outputs = outputs

    peak_mem_mib = None
    if torch.cuda.is_available():
        peak_mem_mib = bytes_to_mib(torch.cuda.max_memory_allocated(args.cuda_device))

    accepted = sum(o.get("accepted", 0) for o in (last_outputs or []))
    proposed = sum(o.get("proposed", 0) for o in (last_outputs or []))
    accept_rate = (accepted / proposed) if proposed > 0 else None
    backend_summary = summarize_runtime_backends(llm)

    mean_time_s = statistics.mean(run_times)
    mean_output_tokens = statistics.mean(run_output_tokens)
    result = {
        "label": label,
        "model": model_path,
        "load_time_s": round(load_time_s, 4),
        "num_prompts": len(prompts),
        "input_len": args.input_len,
        "max_tokens": args.max_tokens,
        "warmup": args.warmup,
        "runs": args.runs,
        "run_times_s": [round(x, 4) for x in run_times],
        "mean_time_s": round(mean_time_s, 4),
        "p50_time_s": round(statistics.median(run_times), 4),
        "mean_output_tokens": int(mean_output_tokens),
        "throughput_tok_s": round(mean_output_tokens / max(mean_time_s, 1e-9), 2),
        "peak_memory_mib": round(peak_mem_mib, 2) if peak_mem_mib is not None else None,
        "spec_proposed": proposed,
        "spec_accepted": accepted,
        "accept_rate": round(accept_rate, 4) if accept_rate is not None else None,
        "backend_summary": backend_summary,
    }

    try:
        llm.exit()
    except Exception:
        pass
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def print_result(res):
    print(f"\n=== {res['label']} ===")
    print(f"model              : {res['model']}")
    print(f"load_time_s        : {res['load_time_s']}")
    print(f"num_prompts        : {res['num_prompts']}")
    print(f"input_len          : {res['input_len']}")
    print(f"max_tokens         : {res['max_tokens']}")
    print(f"mean_time_s        : {res['mean_time_s']}")
    print(f"p50_time_s         : {res['p50_time_s']}")
    print(f"mean_output_tokens : {res['mean_output_tokens']}")
    print(f"throughput_tok_s   : {res['throughput_tok_s']}")
    print(f"peak_memory_mib    : {res['peak_memory_mib']}")
    if res["accept_rate"] is not None:
        print(f"accept_rate        : {res['accept_rate']}")
    backend = res.get("backend_summary", {})
    if backend:
        print(f"linear_layers      : {backend.get('linear_layers')}")
        print(f"awq_linear_layers  : {backend.get('awq_linear_layers')}")
        print(f"fp8_linear_layers  : {backend.get('fp8_linear_layers')}")
        print(f"dense_linear_layers: {backend.get('dense_linear_layers')}")
        print(f"weight_dtypes      : {backend.get('weight_dtypes')}")
        print(f"fp8_schemes        : {backend.get('fp8_schemes')}")
        print(f"scaled_mm_backend  : {backend.get('uses_scaled_mm_backend')}")
        print(f"fp8_fallback_count : {backend.get('fp8_fallback_count')}")
        print(f"fp8_fallback_reasons: {backend.get('fp8_fallback_reasons')}")


def main():
    args = parse_args()
    if not args.model and not (args.fp_model or args.quant_model):
        raise SystemExit("Please provide --model or at least one of --fp-model / --quant-model")

    seed_model = args.model or args.fp_model or args.quant_model
    prompts = make_prompts(seed_model, args.num_prompts, args.input_len, args.seed)

    results = []
    if args.model:
        label = "quant" if args.quantization else "model"
        results.append(benchmark_once(args.model, prompts, args, label=label))
    else:
        if args.fp_model:
            fp_args = argparse.Namespace(**vars(args))
            fp_args.quantization = None
            results.append(benchmark_once(args.fp_model, prompts, fp_args, label="fp"))
        if args.quant_model:
            q_args = argparse.Namespace(**vars(args))
            results.append(benchmark_once(args.quant_model, prompts, q_args, label="quant"))

    for res in results:
        print_result(res)

    summary = {"results": results}
    if len(results) == 2 and {r["label"] for r in results} == {"fp", "quant"}:
        fp = next(r for r in results if r["label"] == "fp")
        q = next(r for r in results if r["label"] == "quant")
        speedup = q["throughput_tok_s"] / fp["throughput_tok_s"] if fp["throughput_tok_s"] else None
        mem_ratio = None
        if fp["peak_memory_mib"] and q["peak_memory_mib"]:
            mem_ratio = q["peak_memory_mib"] / fp["peak_memory_mib"]
        summary["comparison"] = {
            "quant_vs_fp_throughput_speedup": round(speedup, 4) if speedup is not None else None,
            "quant_vs_fp_peak_memory_ratio": round(mem_ratio, 4) if mem_ratio is not None else None,
            "quant_vs_fp_peak_memory_delta_mib": (
                round(q["peak_memory_mib"] - fp["peak_memory_mib"], 2)
                if fp["peak_memory_mib"] is not None and q["peak_memory_mib"] is not None
                else None
            ),
        }
        print("\n=== comparison ===")
        print(json.dumps(summary["comparison"], indent=2, ensure_ascii=False))

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved JSON summary to: {output_path}")


if __name__ == "__main__":
    main()
