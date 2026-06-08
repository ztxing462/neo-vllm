from __future__ import annotations

import argparse
import os

import torch
import tqdm
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer


FP8_MAX = 448.0
_KEYWORDS = ("proj", "fc", "gate_up")


def _should_quantize_weight(name: str) -> bool:
    return name.endswith(".weight") and any(keyword in name for keyword in _KEYWORDS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a model to nano-vllm FP8 W8A16 format.")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--output-path", type=str, required=True)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_path, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=args.trust_remote_code,
    )

    fp8_state_dict: dict[str, torch.Tensor] = {}
    for name, param in tqdm.tqdm(model.state_dict().items(), desc="Exporting W8A16"):
        if _should_quantize_weight(name):
            weight_max = param.detach().abs().max().to(torch.float32)
            scale = (weight_max / FP8_MAX).clamp(min=1e-12)
            qweight = (param.detach().to(torch.float32) / scale).to(torch.float8_e4m3fn)
            base_name = name[: -len(".weight")]
            fp8_state_dict[f"{base_name}.qweight"] = qweight.contiguous().view(torch.uint8).cpu()
            fp8_state_dict[f"{base_name}.weight_scale"] = scale.reshape(1).to(torch.float32).cpu()
        else:
            fp8_state_dict[name] = param.detach().cpu()

    save_file(fp8_state_dict, os.path.join(args.output_path, "model.safetensors"))
    tokenizer.save_pretrained(args.output_path)

    quant_config = {"quant_method": "fp8", "fp8_scheme": "w8a16"}
    model.config.quantization_config = quant_config
    model.config.save_pretrained(args.output_path)

    print(f"Wrote W8A16 checkpoint to {args.output_path}")


if __name__ == "__main__":
    main()
