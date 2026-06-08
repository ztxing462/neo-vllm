from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


class LinearMethodBase(ABC):
    def create_weights(
        self,
        layer: nn.Module,
        input_size: int,
        output_size: int,
        bias: bool = False,
        params_dtype: torch.dtype | None = None,
    ) -> None:
        dtype = params_dtype or torch.get_default_dtype()
        layer.weight = nn.Parameter(torch.empty(output_size, input_size, dtype=dtype))
        if bias:
            layer.bias = nn.Parameter(torch.empty(output_size, dtype=dtype))
        else:
            layer.register_parameter("bias", None)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return F.linear(x, layer.weight, bias if bias is not None else getattr(layer, "bias", None))

    def process_loaded_weight(
        self,
        layer: nn.Module,
        param_name: str,
        loaded_weight: torch.Tensor,
    ) -> torch.Tensor:
        return loaded_weight

    def load_named_tensor(
        self,
        layer: nn.Module,
        tensor_name: str,
        loaded_weight: torch.Tensor,
        shard_id: Any | None = None,
    ) -> bool:
        """Give quant methods a chance to consume non-parameter checkpoint tensors.

        Returns True if the tensor was handled by the quant method.
        """
        return False

    def post_load(self, layer: nn.Module) -> None:
        return None


class UnquantizedLinearMethod(LinearMethodBase):
    pass


class QuantizationConfig(ABC):
    """Base quantization config, inspired by vLLM's QuantizationConfig."""

    def __init__(self, raw_config: dict[str, Any] | None = None):
        self.raw_config = raw_config or {}

    @classmethod
    @abstractmethod
    def get_name(cls) -> str:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def from_config(cls, config: dict[str, Any]) -> "QuantizationConfig":
        raise NotImplementedError

    @abstractmethod
    def get_linear_method(self, layer: nn.Module, prefix: str) -> LinearMethodBase | None:
        raise NotImplementedError

    def prefers_raw_checkpoint_loading(self) -> bool:
        return False
