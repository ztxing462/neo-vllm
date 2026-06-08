from __future__ import annotations

from typing import Any

from nanovllm.quantization.awq import AwqConfig, AwqLinearMethod, is_awq_config
from nanovllm.quantization.base import LinearMethodBase, QuantizationConfig, UnquantizedLinearMethod
from nanovllm.quantization.compressed_tensors import (
    CompressedTensorsConfig,
    is_compressed_tensors_config,
)
from nanovllm.quantization.fp8 import Fp8Config, Fp8LinearMethod, is_fp8_config


def get_quantization_config(
    hf_quant_config: dict[str, Any] | None,
    user_quantization: str | None = None,
) -> QuantizationConfig | None:
    method = user_quantization
    if method is None and isinstance(hf_quant_config, dict):
        if is_awq_config(hf_quant_config):
            method = "awq"
        elif is_fp8_config(hf_quant_config):
            method = "fp8"
        elif is_compressed_tensors_config(hf_quant_config):
            method = "compressed-tensors"

    if method is None:
        return None

    if method == "awq":
        if not isinstance(hf_quant_config, dict):
            raise ValueError(
                "quantization='awq' was requested, but the Hugging Face config "
                "does not contain a valid quantization_config dict."
            )
        return AwqConfig.from_config(hf_quant_config)

    if method == "fp8":
        if not isinstance(hf_quant_config, dict):
            raise ValueError(
                "quantization='fp8' was requested, but the Hugging Face config "
                "does not contain a valid quantization_config dict."
            )
        return Fp8Config.from_config(hf_quant_config)

    if method == "compressed-tensors":
        if not isinstance(hf_quant_config, dict):
            raise ValueError(
                "quantization='compressed-tensors' was requested, but the Hugging Face config "
                "does not contain a valid quantization_config/compression_config dict."
            )
        return CompressedTensorsConfig.from_config(hf_quant_config)

    raise ValueError(
        f"Unsupported quantization method: {method!r}. "
        "Currently nano-vllm supports awq, fp8, and llmcompressor/compressed-tensors checkpoints."
    )


__all__ = [
    "LinearMethodBase",
    "QuantizationConfig",
    "UnquantizedLinearMethod",
    "AwqConfig",
    "AwqLinearMethod",
    "CompressedTensorsConfig",
    "Fp8Config",
    "Fp8LinearMethod",
    "get_quantization_config",
]
