#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_CONFIGS = [
    (1, 1),
    (1, 2),
    (1, 4),
    (2, 1),
    (2, 2),
    (4, 1),
]


@dataclass(frozen=True)
class ParallelConfig:
    dp: int
    tp: int

    @property
    def key(self) -> str:
        return f"dp{self.dp}_tp{self.tp}"

    @property
    def world_size(self) -> int:
        return self.dp * self.tp


def parse_gpu_ids(raw: str) -> list[int]:
    raw = raw.strip()
    if not raw:
        return []
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def parse_configs(raw: str) -> list[ParallelConfig]:
    configs: list[ParallelConfig] = []
    for item in raw.split(","):
        item = item.strip().lower()
        if not item:
            continue
        try:
            dp_part, tp_part = item.split("x", 1)
            dp = int(dp_part)
            tp = int(tp_part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"Invalid config item {item!r}; expected format like 2x2"
            ) from exc
        if dp < 1 or tp < 1:
            raise argparse.ArgumentTypeError("dp/tp must be >= 1")
        configs.append(ParallelConfig(dp=dp, tp=tp))
    if not configs:
        raise argparse.ArgumentTypeError("No valid configs parsed from --configs")
    return configs


def parse_gpu_overrides(raw: str) -> dict[str, list[int]]:
    if not raw.strip():
        return {}
    overrides: dict[str, list[int]] = {}
    for item in raw.split(";"):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise argparse.ArgumentTypeError(
                f"Invalid gpu override {item!r}; expected dp1_tp2=1,2"
            )
        key, value = item.split("=", 1)
        key = key.strip().lower()
        overrides[key] = parse_gpu_ids(value)
    return overrides


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a DP/TP sweep, save one JSON per config, and attach GPU memory/"
            "utilization samples collected via nvidia-smi."
        )
    )
    parser.add_argument("--model", "--model-path", dest="model_path", required=True)
    parser.add_argument(
        "--output-dir",
        default="reports/parallel_sweep",
        help="Directory that will receive one JSON per DP/TP config and a manifest.",
    )
    parser.add_argument(
        "--gpu-ids",
        default="0,1,2,3",
        help=(
            "GPU pool visible to the sweep script. By default each config takes the "
            "first dp*tp GPUs from this list unless overridden."
        ),
    )
    parser.add_argument(
        "--configs",
        type=parse_configs,
        default=[ParallelConfig(dp=dp, tp=tp) for dp, tp in DEFAULT_CONFIGS],
        help="Comma-separated config list like 1x1,1x2,1x4,2x1,2x2,4x1.",
    )
    parser.add_argument(
        "--config-gpu-overrides",
        type=parse_gpu_overrides,
        default={},
        help=(
            "Optional per-config GPU overrides, e.g. "
            "'dp1_tp2=1,2;dp2_tp2=1,2,0,3'."
        ),
    )
    parser.add_argument("--label-prefix", default="")
    parser.add_argument("--model-runner-version", default="v1", choices=["v1", "v2"])
    parser.add_argument("--quantization", default=None)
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
    parser.add_argument(
        "--gpu-monitor-interval",
        type=float,
        default=0.5,
        help="Sampling period in seconds for nvidia-smi monitoring.",
    )
    parser.add_argument(
        "--nvidia-smi-bin",
        default="nvidia-smi",
        help="Path to nvidia-smi used for GPU monitoring.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue running remaining configs even if one benchmark fails.",
    )
    parser.add_argument(
        "--profile-tool",
        choices=("none", "nsys"),
        default="none",
        help="Optional external profiler wrapper for each config run.",
    )
    parser.add_argument(
        "--profile-configs",
        type=parse_configs,
        default=None,
        help="Optional subset of configs to profile, e.g. 1x2,2x2. Defaults to all configs when profiling is enabled.",
    )
    parser.add_argument(
        "--profile-output-dir",
        default=None,
        help="Directory for profiler outputs. Defaults to <output-dir>/profiles.",
    )
    parser.add_argument(
        "--nsys-bin",
        default="nsys",
        help="Path to nsys executable when --profile-tool=nsys.",
    )
    return parser.parse_args()


def resolve_config_gpu_ids(
    config: ParallelConfig,
    gpu_pool: list[int],
    overrides: dict[str, list[int]],
) -> list[int]:
    override = overrides.get(config.key)
    if override is not None:
        if len(override) != config.world_size:
            raise ValueError(
                f"Override for {config.key} must contain exactly {config.world_size} GPU ids, "
                f"got {override}"
            )
        return override
    if len(gpu_pool) < config.world_size:
        raise ValueError(
            f"Config {config.key} needs {config.world_size} GPUs, but gpu pool only has {gpu_pool}"
        )
    return gpu_pool[: config.world_size]


def build_bench_command(
    args: argparse.Namespace,
    config: ParallelConfig,
    visible_gpu_ids: list[int],
    output_json: Path,
) -> list[str]:
    label = f"{args.label_prefix}{config.key}" if args.label_prefix else config.key
    command = [
        "python3",
        str(Path(__file__).with_name("bench_step_metrics.py")),
        "--model-path",
        os.path.expanduser(args.model_path),
        "--label",
        label,
        "--gpu-ids",
        ",".join(str(gpu_id) for gpu_id in visible_gpu_ids),
        "--model-runner-version",
        args.model_runner_version,
        "--tensor-parallel-size",
        str(config.tp),
        "--data-parallel-size",
        str(config.dp),
        "--base-dist-port",
        str(args.base_dist_port),
        "--num-seqs",
        str(args.num_seqs),
        "--input-len",
        str(args.input_len),
        "--output-len",
        str(args.output_len),
        "--min-len",
        str(args.min_len),
        "--temperature",
        str(args.temperature),
        "--seed",
        str(args.seed),
        "--runs",
        str(args.runs),
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
        "--max-num-partial-prefills",
        str(args.max_num_partial_prefills),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--print-samples",
        str(args.print_samples),
        "--output-json",
        str(output_json),
    ]
    if args.quantization:
        command.extend(["--quantization", args.quantization])
    if args.random_lens:
        command.append("--random-lens")
    if args.ignore_eos:
        command.append("--ignore-eos")
    else:
        command.append("--no-ignore-eos")
    if args.warmup:
        command.append("--warmup")
    if args.enable_chunked_prefill:
        command.append("--enable-chunked-prefill")
    else:
        command.append("--no-enable-chunked-prefill")
    if args.enforce_eager:
        command.append("--enforce-eager")
    if args.speculative_model:
        command.extend(
            [
                "--speculative-model",
                os.path.expanduser(args.speculative_model),
                "--num-speculative-tokens",
                str(args.num_speculative_tokens),
            ]
        )
    return command


def should_profile_config(args: argparse.Namespace, config: ParallelConfig) -> bool:
    if args.profile_tool == "none":
        return False
    if args.profile_configs is None:
        return True
    return any(item.dp == config.dp and item.tp == config.tp for item in args.profile_configs)


def wrap_with_profiler(
    args: argparse.Namespace,
    config: ParallelConfig,
    command: list[str],
    output_dir: Path,
) -> tuple[list[str], dict[str, Any] | None]:
    if not should_profile_config(args, config):
        return command, None

    profile_output_dir = (
        Path(args.profile_output_dir)
        if args.profile_output_dir
        else output_dir / "profiles"
    )
    profile_output_dir.mkdir(parents=True, exist_ok=True)

    if args.profile_tool == "nsys":
        if shutil.which(args.nsys_bin) is None:
            raise RuntimeError(
                f"nsys binary {args.nsys_bin!r} not found; either install Nsight Systems "
                "or pass --profile-tool none."
            )
        output_prefix = profile_output_dir / config.key
        wrapped = [
            args.nsys_bin,
            "profile",
            "--force-overwrite=true",
            "--trace=cuda,nvtx,osrt",
            "--sample=none",
            "--cuda-memory-usage=true",
            "--output",
            str(output_prefix),
            *command,
        ]
        return wrapped, {
            "tool": "nsys",
            "output_prefix": str(output_prefix),
            "expected_reports": [
                f"{output_prefix}.nsys-rep",
                f"{output_prefix}.qdrep",
            ],
        }

    return command, None


def query_gpu_stats(nvidia_smi_bin: str, gpu_ids: list[int]) -> list[dict[str, Any]]:
    ids_arg = ",".join(str(gpu_id) for gpu_id in gpu_ids)
    command = [
        nvidia_smi_bin,
        "--query-gpu=index,utilization.gpu,utilization.memory,memory.used,memory.total",
        "--format=csv,noheader,nounits",
        "-i",
        ids_arg,
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
    )
    rows: list[dict[str, Any]] = []
    for raw_line in result.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        gpu_index, util_gpu, util_mem, mem_used, mem_total = [
            part.strip() for part in line.split(",")
        ]
        rows.append(
            {
                "gpu_index": int(gpu_index),
                "utilization_gpu_pct": float(util_gpu),
                "utilization_memory_pct": float(util_mem),
                "memory_used_mb": float(mem_used),
                "memory_total_mb": float(mem_total),
            }
        )
    return rows


def summarize_gpu_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    per_gpu: dict[int, dict[str, list[float]]] = {}
    for sample in samples:
        for gpu in sample.get("gpus", []):
            bucket = per_gpu.setdefault(
                int(gpu["gpu_index"]),
                {
                    "utilization_gpu_pct": [],
                    "utilization_memory_pct": [],
                    "memory_used_mb": [],
                },
            )
            bucket["utilization_gpu_pct"].append(float(gpu["utilization_gpu_pct"]))
            bucket["utilization_memory_pct"].append(float(gpu["utilization_memory_pct"]))
            bucket["memory_used_mb"].append(float(gpu["memory_used_mb"]))

    summary_per_gpu: dict[str, Any] = {}
    peak_memory_mb = 0.0
    peak_util_gpu_pct = 0.0
    for gpu_index, metrics in sorted(per_gpu.items()):
        peak_memory_mb = max(peak_memory_mb, max(metrics["memory_used_mb"], default=0.0))
        peak_util_gpu_pct = max(
            peak_util_gpu_pct,
            max(metrics["utilization_gpu_pct"], default=0.0),
        )
        summary_per_gpu[str(gpu_index)] = {
            "samples": len(metrics["memory_used_mb"]),
            "memory_used_mb_max": round(max(metrics["memory_used_mb"], default=0.0), 4),
            "memory_used_mb_mean": round(
                sum(metrics["memory_used_mb"]) / max(len(metrics["memory_used_mb"]), 1),
                4,
            ),
            "utilization_gpu_pct_max": round(
                max(metrics["utilization_gpu_pct"], default=0.0), 4
            ),
            "utilization_gpu_pct_mean": round(
                sum(metrics["utilization_gpu_pct"]) / max(len(metrics["utilization_gpu_pct"]), 1),
                4,
            ),
            "utilization_memory_pct_max": round(
                max(metrics["utilization_memory_pct"], default=0.0), 4
            ),
            "utilization_memory_pct_mean": round(
                sum(metrics["utilization_memory_pct"])
                / max(len(metrics["utilization_memory_pct"]), 1),
                4,
            ),
        }

    return {
        "num_samples": len(samples),
        "peak_memory_used_mb_any_gpu": round(peak_memory_mb, 4),
        "peak_utilization_gpu_pct_any_gpu": round(peak_util_gpu_pct, 4),
        "per_gpu": summary_per_gpu,
    }


def monitor_process_gpus(
    proc: subprocess.Popen[Any],
    nvidia_smi_bin: str,
    gpu_ids: list[int],
    interval_s: float,
) -> tuple[list[dict[str, Any]], list[str]]:
    samples: list[dict[str, Any]] = []
    errors: list[str] = []
    if shutil.which(nvidia_smi_bin) is None:
        errors.append(f"{nvidia_smi_bin!r} not found in PATH")
        return samples, errors

    stop_event = threading.Event()

    def worker() -> None:
        start_t = time.perf_counter()
        while not stop_event.is_set():
            try:
                rows = query_gpu_stats(nvidia_smi_bin, gpu_ids)
                samples.append(
                    {
                        "t_rel_s": round(time.perf_counter() - start_t, 6),
                        "gpus": rows,
                    }
                )
            except Exception as exc:  # pragma: no cover - environment dependent
                errors.append(str(exc))
                break
            if proc.poll() is not None:
                break
            stop_event.wait(interval_s)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    proc.wait()
    stop_event.set()
    thread.join(timeout=max(interval_s * 2, 1.0))
    return samples, errors


def load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_manifest_row(
    config: ParallelConfig,
    gpu_ids: list[int],
    output_json: Path,
    payload: dict[str, Any],
    returncode: int,
) -> dict[str, Any]:
    summary = payload.get("summary", {})
    gpu_monitor = payload.get("gpu_monitor", {})
    return {
        "config": config.key,
        "dp": config.dp,
        "tp": config.tp,
        "gpu_ids": gpu_ids,
        "json_path": str(output_json),
        "returncode": returncode,
        "prefill_tok_s_mean": summary.get("prefill_tok_s_mean"),
        "decode_tok_s_mean": summary.get("decode_tok_s_mean"),
        "end_to_end_tok_s_mean": summary.get("end_to_end_tok_s_mean"),
        "ttft_ms_mean": summary.get("ttft_ms_mean"),
        "tpot_ms_mean": summary.get("tpot_ms_mean"),
        "gpu_peak_memory_mb": gpu_monitor.get("summary", {}).get("peak_memory_used_mb_any_gpu"),
        "gpu_peak_util_pct": gpu_monitor.get("summary", {}).get("peak_utilization_gpu_pct_any_gpu"),
        "profiler": payload.get("profiler"),
    }


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gpu_pool = parse_gpu_ids(args.gpu_ids)

    manifest: dict[str, Any] = {
        "model_path": os.path.expanduser(args.model_path),
        "output_dir": str(output_dir),
        "configs": [],
    }

    for idx, config in enumerate(args.configs):
        visible_gpu_ids = resolve_config_gpu_ids(config, gpu_pool, args.config_gpu_overrides)
        output_json = output_dir / f"{config.key}.json"
        bench_command = build_bench_command(args, config, visible_gpu_ids, output_json)
        command, profiler_meta = wrap_with_profiler(args, config, bench_command, output_dir)

        print(
            f"\n=== running {config.key} "
            f"| gpus={visible_gpu_ids} "
            f"| output={output_json} ===",
            flush=True,
        )
        proc = subprocess.Popen(command, cwd=str(Path(__file__).parent))
        gpu_samples, gpu_errors = monitor_process_gpus(
            proc=proc,
            nvidia_smi_bin=args.nvidia_smi_bin,
            gpu_ids=visible_gpu_ids,
            interval_s=args.gpu_monitor_interval,
        )
        returncode = proc.returncode if proc.returncode is not None else 1

        if output_json.exists():
            payload = load_json(output_json)
        else:
            payload = {
                "label": config.key,
                "runtime_config": {
                    "data_parallel_size": config.dp,
                    "tensor_parallel_size": config.tp,
                    "visible_gpu_ids": ",".join(str(x) for x in visible_gpu_ids),
                },
                "runs": [],
                "summary": {},
            }

        payload["gpu_monitor"] = {
            "available": shutil.which(args.nvidia_smi_bin) is not None,
            "nvidia_smi_bin": args.nvidia_smi_bin,
            "sample_interval_s": args.gpu_monitor_interval,
            "gpu_ids": visible_gpu_ids,
            "summary": summarize_gpu_samples(gpu_samples),
            "samples": gpu_samples,
            "errors": gpu_errors,
        }
        payload["sweep_meta"] = {
            "config_key": config.key,
            "command": command,
            "bench_command": bench_command,
            "returncode": returncode,
            "timestamp_unix_s": time.time(),
            "sequence_index": idx + 1,
        }
        payload["profiler"] = profiler_meta
        save_json(output_json, payload)

        manifest["configs"].append(
            build_manifest_row(config, visible_gpu_ids, output_json, payload, returncode)
        )

        if returncode != 0:
            print(f"{config.key} failed with returncode={returncode}", flush=True)
            if not args.continue_on_error:
                break

    manifest_path = output_dir / "manifest.json"
    save_json(manifest_path, manifest)
    print(f"\nsaved_manifest={manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
