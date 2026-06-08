from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Iterable

import torch
import tqdm


FP8_MAX = 448.0
_DEFAULT_WIKITEXT_MIN_CHARS = 50
_COMMON_TEXT_FIELDS = (
    "text",
    "turns",
    "messages",
    "prompt",
    "content",
    "input",
    "question",
    "completion",
    "response",
)


def _is_quantized_linear(module: torch.nn.Module) -> bool:
    return hasattr(module, "weight_quantizer") and hasattr(module, "input_quantizer") and hasattr(module, "weight")


def _export_fp8_for_nano_module(name: str) -> bool:
    return "lm_head" not in name and "embed_tokens" not in name


def _quantizer_amax_tensor(quantizer) -> torch.Tensor | None:
    if hasattr(quantizer, "_amax") and getattr(quantizer, "_amax", None) is not None:
        return quantizer._amax.float()
    amax = getattr(quantizer, "amax", None)
    if amax is not None:
        return amax.float()
    return None


def _export_quantized_linear_tensors(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    weight = module.weight.data.float()
    weight_quantizer = module.weight_quantizer
    input_quantizer = module.input_quantizer

    weight_amax = _quantizer_amax_tensor(weight_quantizer)
    if weight_amax is None:
        weight_amax = weight.abs().max().detach().float().clamp(min=1e-12)
    else:
        weight_amax = weight_amax.clamp(min=1e-12)

    input_amax = _quantizer_amax_tensor(input_quantizer)
    if input_amax is None:
        input_amax = torch.tensor(1.0, dtype=torch.float32)
    else:
        input_amax = input_amax.clamp(min=1e-12)

    if weight_amax.numel() == 1:
        weight_scale = (weight_amax / FP8_MAX).reshape(1)
        qweight = (weight / weight_scale.item()).to(torch.float8_e4m3fn)
        per_channel_scale = weight_scale.expand(weight.shape[0]).to(torch.float32)
    else:
        per_channel_scale = (weight_amax.reshape(-1) / FP8_MAX).clamp(min=1e-12)
        if per_channel_scale.numel() == 1:
            per_channel_scale = per_channel_scale.expand(weight.shape[0])
        else:
            per_channel_scale = per_channel_scale[: weight.shape[0]]
        qweight = (weight / per_channel_scale.unsqueeze(1)).to(torch.float8_e4m3fn)

    input_scale = (input_amax / FP8_MAX).reshape(-1)[:1].to(torch.float32)
    return {
        "qweight": qweight.contiguous().view(torch.uint8),
        "weight_scale": per_channel_scale.to(torch.float32),
        "input_scale": input_scale,
    }


def _fuse_packed_input_scales(exported: dict[str, torch.Tensor], num_hidden_layers: int) -> None:
    for layer_idx in range(num_hidden_layers):
        q_key = f"model.layers.{layer_idx}.self_attn.q_proj.input_scale"
        k_key = f"model.layers.{layer_idx}.self_attn.k_proj.input_scale"
        v_key = f"model.layers.{layer_idx}.self_attn.v_proj.input_scale"
        if q_key in exported and k_key in exported and v_key in exported:
            merged = torch.max(torch.stack([exported[q_key].reshape(-1), exported[k_key].reshape(-1), exported[v_key].reshape(-1)]))
            fused = merged.view(1).cpu()
            exported[q_key] = fused.clone()
            exported[k_key] = fused.clone()
            exported[v_key] = fused.clone()

        gate_key = f"model.layers.{layer_idx}.mlp.gate_proj.input_scale"
        up_key = f"model.layers.{layer_idx}.mlp.up_proj.input_scale"
        if gate_key in exported and up_key in exported:
            fused = torch.max(exported[gate_key].reshape(-1), exported[up_key].reshape(-1)).view(1).cpu()
            exported[gate_key] = fused.clone()
            exported[up_key] = fused.clone()


def build_nano_fp8_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    exported: dict[str, torch.Tensor] = {}
    quantized_prefixes: set[str] = set()

    for name, module in model.named_modules():
        if not _is_quantized_linear(module):
            continue
        if not _export_fp8_for_nano_module(name):
            continue
        tensors = _export_quantized_linear_tensors(module)
        quantized_prefixes.add(name)
        exported[f"{name}.qweight"] = tensors["qweight"].cpu()
        exported[f"{name}.weight_scale"] = tensors["weight_scale"].cpu()
        exported[f"{name}.input_scale"] = tensors["input_scale"].cpu()

    for key, tensor in model.state_dict().items():
        if not isinstance(tensor, torch.Tensor):
            continue
        if key in exported:
            continue
        parts = key.rsplit(".", 1)
        if len(parts) == 2:
            base, leaf = parts
            if leaf == "weight" and base in quantized_prefixes:
                continue
        out = tensor.detach().cpu()
        if ("embed_tokens" in key or "lm_head" in key) and key.endswith(".weight"):
            out = out.to(torch.bfloat16)
        exported[key] = out

    num_hidden_layers = getattr(model.config, "num_hidden_layers", None)
    if isinstance(num_hidden_layers, int) and num_hidden_layers > 0:
        _fuse_packed_input_scales(exported, num_hidden_layers)
    return exported


def _normalize_calibration_text(value: Any) -> str | None:
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                stripped = item.strip()
                if stripped:
                    parts.append(stripped)
            elif isinstance(item, dict):
                content = item.get("content")
                if isinstance(content, str):
                    stripped = content.strip()
                    if stripped:
                        parts.append(stripped)
        if parts:
            return "\n".join(parts)
    return None


def _extract_text_from_record(record: Any, calib_field: str | None) -> str | None:
    text = _normalize_calibration_text(record)
    if text is not None:
        return text
    if not isinstance(record, dict):
        return None

    candidate_fields: list[str] = []
    if calib_field:
        candidate_fields.append(calib_field)
    for field in _COMMON_TEXT_FIELDS:
        if field not in candidate_fields:
            candidate_fields.append(field)

    for field in candidate_fields:
        if field in record:
            text = _normalize_calibration_text(record[field])
            if text is not None:
                return text
    return None


def _collect_calibration_texts(
    records: Iterable[Any],
    *,
    limit: int,
    calib_field: str | None,
    min_chars: int,
) -> list[str]:
    texts: list[str] = []
    for record in records:
        text = _extract_text_from_record(record, calib_field)
        if text is None or len(text) < min_chars:
            continue
        texts.append(text)
        if len(texts) >= limit:
            break
    return texts


def _load_local_calibration_texts(
    calib_file: str,
    *,
    limit: int,
    calib_field: str | None,
    min_chars: int = 1,
) -> list[str]:
    path = Path(calib_file).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Calibration corpus file does not exist: {path}")

    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
    elif suffix == ".json":
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            records = payload
        elif isinstance(payload, dict):
            nested = payload.get("data") or payload.get("samples") or payload.get("texts")
            records = nested if isinstance(nested, list) else [payload]
        else:
            raise ValueError(f"Unsupported JSON calibration payload type: {type(payload).__name__}")
    else:
        with path.open(encoding="utf-8") as handle:
            records = [line.rstrip("\n") for line in handle]

    texts = _collect_calibration_texts(
        records,
        limit=limit,
        calib_field=calib_field,
        min_chars=min_chars,
    )
    if not texts:
        raise RuntimeError(
            f"No usable calibration samples were found in {path}. "
            "For JSON/JSONL inputs, pass --calib-field if your text is stored under a custom key."
        )
    return texts


def _load_default_calibration_texts(limit: int) -> list[str]:
    from datasets import load_dataset

    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    return _collect_calibration_texts(
        dataset["text"],
        limit=limit,
        calib_field=None,
        min_chars=_DEFAULT_WIKITEXT_MIN_CHARS,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a model to nano-vllm FP8 W8A8 static format.")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--output-path", type=str, required=True)
    parser.add_argument("--calib-samples", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument(
        "--calib-file",
        type=str,
        default=None,
        help="Optional local calibration corpus (.txt, .jsonl, or .json). If omitted, wikitext-2 is used.",
    )
    parser.add_argument(
        "--calib-field",
        type=str,
        default=None,
        help="Text field to read from JSON/JSONL calibration records. Defaults to auto-detection.",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_path, exist_ok=True)

    if args.calib_file:
        samples = _load_local_calibration_texts(
            args.calib_file,
            limit=args.calib_samples,
            calib_field=args.calib_field,
        )
        print(f"Loaded {len(samples)} calibration samples from local file: {Path(args.calib_file).expanduser()}")
    else:
        samples = _load_default_calibration_texts(args.calib_samples)
        print(f"Loaded {len(samples)} calibration samples from wikitext-2-raw-v1")

    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import modelopt.torch.quantization as mtq

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=args.trust_remote_code,
    )

    def calibration_loop(calib_model: torch.nn.Module) -> None:
        calib_model.eval()
        device = next(calib_model.parameters()).device
        with torch.no_grad():
            for text in tqdm.tqdm(samples, desc="Calibrating"):
                batch = tokenizer(text, return_tensors="pt", max_length=args.max_length, truncation=True)
                inputs = {key: value.to(device) for key, value in batch.items()}
                calib_model(**inputs)

    model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, calibration_loop)
    fp8_state = build_nano_fp8_state_dict(model)

    save_file(fp8_state, os.path.join(args.output_path, "model.safetensors"))
    tokenizer.save_pretrained(args.output_path)

    quant_config = {
        "quant_method": "fp8",
        "fp8_scheme": "w8a8_static",
        "activation_scheme": "static",
        "producer": "nvidia-modelopt",
    }
    model.config.quantization_config = quant_config
    model.config.save_pretrained(args.output_path)

    config_path = os.path.join(args.output_path, "config.json")
    if os.path.isfile(config_path):
        with open(config_path, encoding="utf-8") as handle:
            cfg = json.load(handle)
        cfg["quantization_config"] = quant_config
        with open(config_path, "w", encoding="utf-8") as handle:
            json.dump(cfg, handle, indent=2)

    print(f"Wrote W8A8 static checkpoint to {args.output_path}")


if __name__ == "__main__":
    main()
