from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from torch import nn

from nanovllm.quantization.base import (
    LinearMethodBase,
    QuantizationConfig,
    UnquantizedLinearMethod,
)
from nanovllm.quantization.fp8 import Fp8LinearMethod


@dataclass
class _TargetRule:
    targets: list[str]
    group_name: str | None = None
    raw_group: dict[str, Any] | None = None


class CompressedTensorsLinearMethod(UnquantizedLinearMethod):
    pass


class CompressedTensorsConfig(QuantizationConfig):
    def __init__(self, raw_config: dict[str, Any]):
        super().__init__(raw_config)
        cfg_groups = raw_config.get("config_groups", {}) or {}
        self.config_groups = [
            _TargetRule(
                targets=list(group.get("targets", []) or []),
                group_name=name,
                raw_group=dict(group),
            )
            for name, group in cfg_groups.items()
        ]
        self.ignore = list(raw_config.get("ignore", []) or [])
        self.global_format = raw_config.get("format")

    @classmethod
    def get_name(cls) -> str:
        return "compressed-tensors"

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "CompressedTensorsConfig":
        return cls(config)

    def _is_ignored(self, prefix: str) -> bool:
        for item in self.ignore:
            if prefix == item or prefix.endswith(item) or item in prefix:
                return True
        return False

    def _matches_linear_target(self) -> bool:
        if not self.config_groups:
            return True
        for rule in self.config_groups:
            for target in rule.targets:
                if target in {"Linear", "torch.nn.Linear"}:
                    return True
        return False

    def _looks_like_fp8_group(self, group: dict[str, Any] | None) -> bool:
        group = group or {}
        fmt = str(group.get("format", self.global_format) or "").lower()
        if "float" in fmt or "fp8" in fmt:
            return True
        weights = group.get("weights", {}) or {}
        activations = group.get("input_activations", {}) or {}
        for item in (weights, activations):
            kind = str(item.get("type", "")).lower()
            num_bits = item.get("num_bits")
            if kind == "float" and int(num_bits or 0) == 8:
                return True
        text = str(group).lower()
        return "fp8" in text or "float8" in text

    def uses_fp8(self) -> bool:
        if not self.config_groups:
            return self._looks_like_fp8_group(self.raw_config)
        return any(self._looks_like_fp8_group(rule.raw_group) for rule in self.config_groups)

    def infer_fp8_scheme(self) -> str:
        explicit = str(self.raw_config.get("fp8_scheme") or "").lower()
        if explicit in {"w8a16", "w8a8", "w8a8_static"}:
            return "w8a8_static" if explicit == "w8a8" else explicit
        if str(self.raw_config.get("activation_scheme") or "").lower() == "static":
            return "w8a8_static"
        for rule in self.config_groups:
            group = rule.raw_group or {}
            explicit = str(group.get("fp8_scheme") or "").lower()
            if explicit in {"w8a16", "w8a8", "w8a8_static"}:
                return "w8a8_static" if explicit == "w8a8" else explicit
            if str(group.get("activation_scheme") or "").lower() == "static":
                return "w8a8_static"
        return "w8a16"

    def get_linear_method(self, layer: nn.Module, prefix: str) -> LinearMethodBase | None:
        if self._is_ignored(prefix):
            return None
        if not self._matches_linear_target():
            return None
        if self.uses_fp8():
            return Fp8LinearMethod(fp8_scheme=self.infer_fp8_scheme())
        return CompressedTensorsLinearMethod()

    def prefers_raw_checkpoint_loading(self) -> bool:
        return self.uses_fp8()

    def build_runtime_compression_config(self):
        try:
            from compressed_tensors.quantization.quant_config import QuantizationConfig as CTQuantizationConfig
        except Exception:
            return None

        for ctor_name in ("model_validate", "parse_obj"):
            ctor = getattr(CTQuantizationConfig, ctor_name, None)
            if ctor is None:
                continue
            try:
                return ctor(self.raw_config)
            except Exception:
                continue

        try:
            return CTQuantizationConfig(**self.raw_config)
        except Exception:
            return None


def is_compressed_tensors_config(config: dict[str, Any] | None) -> bool:
    if not config:
        return False
    return config.get("quant_method") == "compressed-tensors"
