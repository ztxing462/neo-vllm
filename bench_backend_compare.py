#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import random
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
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


def bytes_to_mib(x: int | float | None) -> float | None:
    if x is None:
        return None
    return float(x) / (1024 ** 2)


def filter_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in signature.parameters}


def signature_parameters(fn: Any) -> set[str]:
    try:
        return set(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return set()


def maybe_cuda_reset_peak_memory() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def maybe_cuda_sync() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def maybe_cuda_peak_memory_mib() -> float | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return round(bytes_to_mib(torch.cuda.max_memory_allocated()) or 0.0, 4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare nano-vllm-plus against Transformers and vLLM on common offline benchmarks."
    )
    parser.add_argument("--model", "--model-path", dest="model_path", required=True)
    parser.add_argument(
        "--backends",
        default="nano,transformers,vllm",
        help="Comma-separated backends from {nano,transformers,vllm}.",
    )
    parser.add_argument("--label", default="")
    parser.add_argument("--gpu-ids", default="")
    parser.add_argument("--nano-model-runner-version", default="v1", choices=["v1", "v2"])
    parser.add_argument("--vllm-tensor-parallel-size", type=int, default=1)
    parser.add_argument("--num-prompts", type=int, default=64)
    parser.add_argument("--micro-prompts", type=int, default=16)
    parser.add_argument("--input-len", type=int, default=512)
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument("--random-lens", action="store_true")
    parser.add_argument("--min-len", type=int, default=128)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--text-field", default="auto")
    parser.add_argument("--turn-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--ignore-eos",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--warmup-iters", type=int, default=1)
    parser.add_argument("--batch-runs", type=int, default=3)
    parser.add_argument("--micro-repeats", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(
        "--enable-chunked-prefill",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--print-samples", type=int, default=2)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    args.backends = [part.strip().lower() for part in args.backends.split(",") if part.strip()]
    valid = {"nano", "transformers", "vllm"}
    unknown = [name for name in args.backends if name not in valid]
    if unknown:
        parser.error(f"Unsupported backends: {unknown}. Expected subset of {sorted(valid)}")
    if args.num_prompts < 1 or args.micro_prompts < 1:
        parser.error("--num-prompts and --micro-prompts must be >= 1")
    if args.batch_runs < 1 or args.micro_repeats < 1:
        parser.error("--batch-runs and --micro-repeats must be >= 1")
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


@dataclass
class PromptSample:
    prompt: str
    prompt_token_ids: list[int]


@dataclass
class GeneratedSample:
    text: str
    token_ids: list[int]


@dataclass
class BatchRunMetrics:
    wall_time_s: float
    completion_tokens: int
    prompt_tokens: int
    req_per_s: float
    completion_tok_s: float
    total_tok_s: float
    peak_memory_mib: float | None


@dataclass
class MicroRunMetrics:
    latency_ms: float
    ttft_ms: float | None
    tpot_ms: float | None
    completion_tokens: int


def summarize_batch_runs(runs: list[BatchRunMetrics]) -> dict[str, Any]:
    peak_values = [run.peak_memory_mib for run in runs if run.peak_memory_mib is not None]
    return {
        "runs": len(runs),
        "wall_time_s_mean": round(statistics.mean(run.wall_time_s for run in runs), 6),
        "completion_tokens_mean": round(statistics.mean(run.completion_tokens for run in runs), 4),
        "prompt_tokens_mean": round(statistics.mean(run.prompt_tokens for run in runs), 4),
        "req_per_s_mean": round(statistics.mean(run.req_per_s for run in runs), 4),
        "completion_tok_s_mean": round(statistics.mean(run.completion_tok_s for run in runs), 4),
        "total_tok_s_mean": round(statistics.mean(run.total_tok_s for run in runs), 4),
        "peak_memory_mib_max": round(max(peak_values), 4) if peak_values else None,
    }


def summarize_micro_runs(runs: list[MicroRunMetrics]) -> dict[str, Any]:
    latencies = [run.latency_ms for run in runs]
    ttfts = [run.ttft_ms for run in runs if run.ttft_ms is not None]
    tpots = [run.tpot_ms for run in runs if run.tpot_ms is not None]
    completion_tokens = [run.completion_tokens for run in runs]
    return {
        "count": len(runs),
        "latency_ms_mean": round(statistics.mean(latencies), 4),
        "latency_ms_p50": round(percentile(latencies, 0.50) or 0.0, 4),
        "latency_ms_p95": round(percentile(latencies, 0.95) or 0.0, 4),
        "latency_ms_p99": round(percentile(latencies, 0.99) or 0.0, 4),
        "ttft_ms_mean": round(statistics.mean(ttfts), 4) if ttfts else None,
        "ttft_ms_p50": round(percentile(ttfts, 0.50) or 0.0, 4) if ttfts else None,
        "ttft_ms_p95": round(percentile(ttfts, 0.95) or 0.0, 4) if ttfts else None,
        "ttft_ms_p99": round(percentile(ttfts, 0.99) or 0.0, 4) if ttfts else None,
        "tpot_ms_mean": round(statistics.mean(tpots), 4) if tpots else None,
        "tpot_ms_p50": round(percentile(tpots, 0.50) or 0.0, 4) if tpots else None,
        "tpot_ms_p95": round(percentile(tpots, 0.95) or 0.0, 4) if tpots else None,
        "tpot_ms_p99": round(percentile(tpots, 0.99) or 0.0, 4) if tpots else None,
        "completion_tokens_mean": round(statistics.mean(completion_tokens), 4),
    }


def build_prompt_samples(args: argparse.Namespace) -> list[PromptSample]:
    from transformers import AutoConfig, AutoTokenizer

    model_path = os.path.expanduser(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    samples: list[PromptSample] = []
    if args.dataset:
        dataset_path = os.path.expanduser(args.dataset)
        with open(dataset_path, encoding="utf-8") as f:
            for line in f:
                if len(samples) >= args.max_samples:
                    break
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                text = extract_text(item, args.text_field, args.turn_index).strip()
                if not text:
                    continue
                token_ids = tokenizer.encode(text, add_special_tokens=False)
                token_ids = token_ids[: args.input_len]
                if not token_ids:
                    continue
                prompt = tokenizer.decode(token_ids, skip_special_tokens=True)
                samples.append(PromptSample(prompt=prompt, prompt_token_ids=token_ids))
    else:
        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        vocab_size = int(getattr(cfg, "vocab_size", 32000))
        low = min(100, max(1, vocab_size // 1000))
        high = max(low + 1, vocab_size - 1)
        rng = random.Random(args.seed)
        for _ in range(args.num_prompts):
            if args.random_lens:
                prompt_len = rng.randint(min(args.min_len, args.input_len), args.input_len)
            else:
                prompt_len = args.input_len
            token_ids = [rng.randint(low, high) for _ in range(prompt_len)]
            prompt = tokenizer.decode(token_ids, skip_special_tokens=True)
            roundtrip_ids = tokenizer.encode(prompt, add_special_tokens=False)
            if not roundtrip_ids:
                roundtrip_ids = token_ids
            samples.append(PromptSample(prompt=prompt, prompt_token_ids=roundtrip_ids))

    if not samples:
        raise SystemExit("No valid prompts were built for the benchmark.")
    return samples[: args.num_prompts]


class NanoBackend:
    name = "nano"

    def __init__(self, args: argparse.Namespace):
        from nanovllm import LLM

        from bench_step_metrics import clear_prefix_cache

        self.clear_prefix_cache = clear_prefix_cache
        model_path = os.path.expanduser(args.model_path)
        kwargs = {
            "model_runner_version": args.nano_model_runner_version,
            "enforce_eager": args.enforce_eager,
            "tensor_parallel_size": 1,
            "data_parallel_size": 1,
            "max_model_len": args.max_model_len,
            "max_num_seqs": args.max_num_seqs,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "enable_chunked_prefill": args.enable_chunked_prefill,
        }
        t0 = perf_counter()
        self.llm = LLM(model_path, **kwargs)
        maybe_cuda_sync()
        self.load_time_s = perf_counter() - t0

    def batch_generate(
        self,
        prompts: list[PromptSample],
        output_len: int,
        temperature: float,
        ignore_eos: bool,
    ) -> tuple[list[GeneratedSample], BatchRunMetrics]:
        from nanovllm import SamplingParams

        self.clear_prefix_cache(self.llm.scheduler.block_manager)
        maybe_cuda_reset_peak_memory()
        sampling_params = [
            SamplingParams(
                temperature=temperature,
                max_tokens=output_len,
                ignore_eos=ignore_eos,
            )
            for _ in prompts
        ]
        t0 = perf_counter()
        outputs = self.llm.generate([sample.prompt for sample in prompts], sampling_params, use_tqdm=False)
        maybe_cuda_sync()
        wall = perf_counter() - t0
        generated = [
            GeneratedSample(text=output["text"], token_ids=list(output["token_ids"]))
            for output in outputs
        ]
        completion_tokens = sum(len(item.token_ids) for item in generated)
        prompt_tokens = sum(len(sample.prompt_token_ids) for sample in prompts)
        metrics = BatchRunMetrics(
            wall_time_s=round(wall, 6),
            completion_tokens=completion_tokens,
            prompt_tokens=prompt_tokens,
            req_per_s=len(prompts) / max(wall, 1e-9),
            completion_tok_s=completion_tokens / max(wall, 1e-9),
            total_tok_s=(prompt_tokens + completion_tokens) / max(wall, 1e-9),
            peak_memory_mib=maybe_cuda_peak_memory_mib(),
        )
        return generated, metrics

    def micro_generate(
        self,
        prompt: PromptSample,
        output_len: int,
        temperature: float,
        ignore_eos: bool,
    ) -> MicroRunMetrics:
        from nanovllm import SamplingParams

        from bench_step_metrics import run_iteration

        self.clear_prefix_cache(self.llm.scheduler.block_manager)
        result = run_iteration(
            self.llm,
            [prompt.prompt],
            [SamplingParams(temperature=temperature, max_tokens=output_len, ignore_eos=ignore_eos)],
            print_samples=0,
        )
        return MicroRunMetrics(
            latency_ms=float(result["latency_ms_mean"] or 0.0),
            ttft_ms=float(result["ttft_ms_mean"]) if result["ttft_ms_mean"] is not None else None,
            tpot_ms=float(result["tpot_ms_mean"]) if result["tpot_ms_mean"] is not None else None,
            completion_tokens=int(result["total_completion_tokens"]),
        )

    def close(self) -> None:
        self.llm.exit()


class TransformersBackend:
    name = "transformers"

    def __init__(self, args: argparse.Namespace):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_path = os.path.expanduser(args.model_path)
        t0 = perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype="auto",
            trust_remote_code=True,
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        maybe_cuda_sync()
        self.load_time_s = perf_counter() - t0

    def _generate_kwargs(self, output_len: int, temperature: float) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "max_new_tokens": output_len,
            "use_cache": True,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if temperature > 0:
            kwargs["do_sample"] = True
            kwargs["temperature"] = temperature
        else:
            kwargs["do_sample"] = False
        return kwargs

    def batch_generate(
        self,
        prompts: list[PromptSample],
        output_len: int,
        temperature: float,
        ignore_eos: bool,
    ) -> tuple[list[GeneratedSample], BatchRunMetrics]:
        del ignore_eos
        import torch

        maybe_cuda_reset_peak_memory()
        encoded = self.tokenizer(
            [sample.prompt for sample in prompts],
            return_tensors="pt",
            padding=True,
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        input_lens = encoded["attention_mask"].sum(dim=1).tolist()

        t0 = perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(**encoded, **self._generate_kwargs(output_len, temperature))
        maybe_cuda_sync()
        wall = perf_counter() - t0

        generated: list[GeneratedSample] = []
        for row, input_len in enumerate(input_lens):
            completion_ids = outputs[row, int(input_len):].tolist()
            text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
            generated.append(GeneratedSample(text=text, token_ids=completion_ids))
        completion_tokens = sum(len(item.token_ids) for item in generated)
        prompt_tokens = sum(len(sample.prompt_token_ids) for sample in prompts)
        metrics = BatchRunMetrics(
            wall_time_s=round(wall, 6),
            completion_tokens=completion_tokens,
            prompt_tokens=prompt_tokens,
            req_per_s=len(prompts) / max(wall, 1e-9),
            completion_tok_s=completion_tokens / max(wall, 1e-9),
            total_tok_s=(prompt_tokens + completion_tokens) / max(wall, 1e-9),
            peak_memory_mib=maybe_cuda_peak_memory_mib(),
        )
        return generated, metrics

    def micro_generate(
        self,
        prompt: PromptSample,
        output_len: int,
        temperature: float,
        ignore_eos: bool,
    ) -> MicroRunMetrics:
        del ignore_eos
        import torch

        class TimingStreamer:
            def __init__(self, prompt_length: int):
                self.prompt_length = prompt_length
                self._saw_prompt = False
                self.first_token_at: float | None = None
                self.generated_token_ids: list[int] = []

            def put(self, value: Any) -> None:
                if hasattr(value, "tolist"):
                    token_ids = value.tolist()
                else:
                    token_ids = list(value)
                while token_ids and isinstance(token_ids[0], list):
                    token_ids = token_ids[0]
                if not token_ids:
                    return
                if not self._saw_prompt:
                    self._saw_prompt = True
                    if len(token_ids) >= self.prompt_length:
                        token_ids = token_ids[self.prompt_length:]
                    else:
                        return
                if not token_ids:
                    return
                now = perf_counter()
                if self.first_token_at is None:
                    self.first_token_at = now
                self.generated_token_ids.extend(int(token_id) for token_id in token_ids)

            def end(self) -> None:
                return None

        maybe_cuda_reset_peak_memory()
        encoded = self.tokenizer(prompt.prompt, return_tensors="pt")
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        prompt_length = int(encoded["input_ids"].size(1))
        streamer = TimingStreamer(prompt_length)

        t0 = perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(
                **encoded,
                streamer=streamer,
                **self._generate_kwargs(output_len, temperature),
            )
        maybe_cuda_sync()
        end = perf_counter()
        completion_ids = outputs[0, prompt_length:].tolist()
        first_token_at = streamer.first_token_at or end
        tpot_ms = None
        if len(completion_ids) > 1:
            tpot_ms = (end - first_token_at) * 1000.0 / max(len(completion_ids) - 1, 1)
        return MicroRunMetrics(
            latency_ms=(end - t0) * 1000.0,
            ttft_ms=(first_token_at - t0) * 1000.0,
            tpot_ms=tpot_ms,
            completion_tokens=len(completion_ids),
        )

    def close(self) -> None:
        del self.model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


class VLLMBackend:
    name = "vllm"

    def __init__(self, args: argparse.Namespace):
        from transformers import AutoTokenizer
        from vllm import LLM

        model_path = os.path.expanduser(args.model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
        llm_kwargs = {
            "model": model_path,
            "tokenizer": model_path,
            "tensor_parallel_size": args.vllm_tensor_parallel_size,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_model_len": args.max_model_len,
            "trust_remote_code": True,
            "enforce_eager": args.enforce_eager,
        }
        t0 = perf_counter()
        self.llm = LLM(**filter_kwargs(LLM, llm_kwargs))
        maybe_cuda_sync()
        self.load_time_s = perf_counter() - t0

    def _sampling_params(self, output_len: int, temperature: float, ignore_eos: bool):
        from vllm import SamplingParams

        return SamplingParams(
            temperature=temperature,
            max_tokens=output_len,
            ignore_eos=ignore_eos,
        )

    def batch_generate(
        self,
        prompts: list[PromptSample],
        output_len: int,
        temperature: float,
        ignore_eos: bool,
    ) -> tuple[list[GeneratedSample], BatchRunMetrics]:
        maybe_cuda_reset_peak_memory()
        sampling_params = self._sampling_params(output_len, temperature, ignore_eos)
        generate_kwargs = {"prompts": [sample.prompt for sample in prompts], "sampling_params": sampling_params}
        generate_fn = self.llm.generate
        generate_params = signature_parameters(generate_fn)
        filtered = filter_kwargs(generate_fn, generate_kwargs)
        if "prompts" not in filtered and "inputs" in generate_params:
            filtered = {"inputs": [sample.prompt for sample in prompts], "sampling_params": sampling_params}
        if "use_tqdm" in generate_params:
            filtered["use_tqdm"] = False

        t0 = perf_counter()
        outputs = generate_fn(**filtered)
        maybe_cuda_sync()
        wall = perf_counter() - t0

        generated: list[GeneratedSample] = []
        for output in outputs:
            candidate = output.outputs[0]
            generated.append(
                GeneratedSample(
                    text=getattr(candidate, "text", ""),
                    token_ids=list(getattr(candidate, "token_ids", [])),
                )
            )
        completion_tokens = sum(len(item.token_ids) for item in generated)
        prompt_tokens = sum(len(sample.prompt_token_ids) for sample in prompts)
        metrics = BatchRunMetrics(
            wall_time_s=round(wall, 6),
            completion_tokens=completion_tokens,
            prompt_tokens=prompt_tokens,
            req_per_s=len(prompts) / max(wall, 1e-9),
            completion_tok_s=completion_tokens / max(wall, 1e-9),
            total_tok_s=(prompt_tokens + completion_tokens) / max(wall, 1e-9),
            peak_memory_mib=maybe_cuda_peak_memory_mib(),
        )
        return generated, metrics

    def micro_generate(
        self,
        prompt: PromptSample,
        output_len: int,
        temperature: float,
        ignore_eos: bool,
    ) -> MicroRunMetrics:
        sampling_params = self._sampling_params(output_len, temperature, ignore_eos)
        generate_kwargs = {"prompts": [prompt.prompt], "sampling_params": sampling_params}
        generate_fn = self.llm.generate
        generate_params = signature_parameters(generate_fn)
        filtered = filter_kwargs(generate_fn, generate_kwargs)
        if "prompts" not in filtered and "inputs" in generate_params:
            filtered = {"inputs": [prompt.prompt], "sampling_params": sampling_params}
        if "use_tqdm" in generate_params:
            filtered["use_tqdm"] = False
        t0 = perf_counter()
        outputs = generate_fn(**filtered)
        maybe_cuda_sync()
        end = perf_counter()
        completion_tokens = len(getattr(outputs[0].outputs[0], "token_ids", []))
        return MicroRunMetrics(
            latency_ms=(end - t0) * 1000.0,
            ttft_ms=None,
            tpot_ms=None,
            completion_tokens=completion_tokens,
        )

    def close(self) -> None:
        del self.llm
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def create_backend(name: str, args: argparse.Namespace):
    if name == "nano":
        return NanoBackend(args)
    if name == "transformers":
        return TransformersBackend(args)
    if name == "vllm":
        return VLLMBackend(args)
    raise ValueError(f"Unsupported backend: {name}")


def compute_match_stats(reference: list[GeneratedSample], candidate: list[GeneratedSample]) -> dict[str, Any]:
    if len(reference) != len(candidate):
        raise ValueError("Reference and candidate outputs must have the same length.")

    exact = 0
    prefix_ratios: list[float] = []
    for ref, cand in zip(reference, candidate):
        if ref.token_ids == cand.token_ids:
            exact += 1
        lcp = 0
        for ref_token, cand_token in zip(ref.token_ids, cand.token_ids):
            if ref_token != cand_token:
                break
            lcp += 1
        denom = max(len(ref.token_ids), len(cand.token_ids), 1)
        prefix_ratios.append(lcp / denom)
    return {
        "exact_match_rate": round(exact / max(len(reference), 1), 6),
        "mean_prefix_match_rate": round(statistics.mean(prefix_ratios), 6) if prefix_ratios else None,
    }


def main() -> int:
    args = parse_args()
    if args.gpu_ids:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_ids

    model_path = os.path.expanduser(args.model_path)
    label = args.label or Path(model_path).name
    prompt_samples = build_prompt_samples(args)
    batch_prompts = prompt_samples[: args.num_prompts]
    micro_prompts = prompt_samples[: min(args.micro_prompts, len(prompt_samples))]

    report: dict[str, Any] = {
        "label": label,
        "model_path": model_path,
        "backends": {},
        "config": {
            "backends": args.backends,
            "num_prompts": len(batch_prompts),
            "micro_prompts": len(micro_prompts),
            "input_len": args.input_len,
            "output_len": args.output_len,
            "random_lens": args.random_lens,
            "dataset": os.path.expanduser(args.dataset) if args.dataset else None,
            "seed": args.seed,
            "temperature": args.temperature,
            "ignore_eos": args.ignore_eos,
            "warmup_iters": args.warmup_iters,
            "batch_runs": args.batch_runs,
            "micro_repeats": args.micro_repeats,
            "nano_model_runner_version": args.nano_model_runner_version,
            "vllm_tensor_parallel_size": args.vllm_tensor_parallel_size,
        },
        "comparisons": {},
    }

    batch_reference_outputs: dict[str, list[GeneratedSample]] = {}

    for backend_name in args.backends:
        backend_report: dict[str, Any] = {
            "available": False,
            "error": None,
            "load_time_s": None,
            "batch_runs": [],
            "batch_summary": None,
            "micro_runs": [],
            "micro_summary": None,
            "samples": [],
        }
        backend = None
        try:
            backend = create_backend(backend_name, args)
            backend_report["available"] = True
            backend_report["load_time_s"] = round(backend.load_time_s, 6)

            first_batch_outputs: list[GeneratedSample] | None = None
            for warmup_index in range(args.warmup_iters):
                del warmup_index
                backend.batch_generate(batch_prompts, args.output_len, args.temperature, args.ignore_eos)

            for run_index in range(args.batch_runs):
                generated, metrics = backend.batch_generate(
                    batch_prompts,
                    args.output_len,
                    args.temperature,
                    args.ignore_eos,
                )
                if first_batch_outputs is None:
                    first_batch_outputs = generated
                    backend_report["samples"] = [item.text[:200] for item in generated[: max(args.print_samples, 0)]]
                payload = asdict(metrics)
                payload["iteration"] = run_index + 1
                backend_report["batch_runs"].append(payload)

            micro_runs: list[MicroRunMetrics] = []
            for _ in range(args.micro_repeats):
                for prompt in micro_prompts:
                    micro_runs.append(
                        backend.micro_generate(prompt, args.output_len, args.temperature, args.ignore_eos)
                    )

            backend_report["micro_runs"] = [asdict(item) for item in micro_runs]
            backend_report["batch_summary"] = summarize_batch_runs(
                [BatchRunMetrics(**item) for item in backend_report["batch_runs"]]
            )
            backend_report["micro_summary"] = summarize_micro_runs(micro_runs)
            if first_batch_outputs is not None:
                batch_reference_outputs[backend_name] = first_batch_outputs
        except Exception as exc:
            backend_report["error"] = repr(exc)
        finally:
            if backend is not None:
                try:
                    backend.close()
                except Exception:
                    pass
        report["backends"][backend_name] = backend_report

    if "transformers" in batch_reference_outputs:
        reference = batch_reference_outputs["transformers"]
        for backend_name, outputs in batch_reference_outputs.items():
            report["comparisons"][f"{backend_name}_vs_transformers"] = compute_match_stats(reference, outputs)

    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"saved_json={output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
