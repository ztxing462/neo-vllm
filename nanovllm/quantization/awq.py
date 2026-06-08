from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from nanovllm.quantization.base import LinearMethodBase, QuantizationConfig


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def is_awq_config(config: dict[str, Any] | None) -> bool:
    if not config:
        return False
    return str(config.get("quant_method") or "").lower() == "awq"


# todo 下面有点问题，加载时cuda算子错误
class AwqConfig(QuantizationConfig):
    def __init__(self, raw_config: dict[str, Any]):
        super().__init__(raw_config)
        self.bits = int(raw_config.get("bits") or raw_config.get("w_bit") or 4)
        self.group_size = int(raw_config.get("group_size") or raw_config.get("q_group_size") or 128)
        self.zero_point = bool(raw_config.get("zero_point", True))
        self.version = str(raw_config.get("version") or "gemm").lower()
        self.modules_to_not_convert = list(raw_config.get("modules_to_not_convert") or raw_config.get("ignore") or [])
        if self.bits != 4:
            raise ValueError(f"nano-vllm AWQ currently supports only 4-bit weights, but got bits={self.bits}.")
        if self.group_size <= 0:
            raise ValueError(f"nano-vllm AWQ requires a positive group_size, but got {self.group_size}.")

    @classmethod
    def get_name(cls) -> str:
        return "awq"

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "AwqConfig":
        return cls(config)

    def _is_ignored(self, prefix: str) -> bool:
        for item in self.modules_to_not_convert:
            if prefix == item or prefix.endswith(item) or item in prefix:
                return True
        return False

    def get_linear_method(self, layer: nn.Module, prefix: str) -> LinearMethodBase | None:
        if self._is_ignored(prefix):
            return None
        return AwqLinearMethod(
            group_size=self.group_size,
            bits=self.bits,
            zero_point=self.zero_point,
            version=self.version,
        )


class AwqLinearMethod(LinearMethodBase):

    def __init__(
        self,
        group_size: int = 128,
        bits: int = 4,
        zero_point: bool = True,
        version: str = "gemm",
    ):
        if bits != 4:
            raise ValueError(f"AwqLinearMethod currently supports only 4-bit weights, but got bits={bits}.")
        self.group_size = int(group_size)
        self.bits = int(bits)
        self.zero_point = bool(zero_point)
        self.version = str(version or "gemm").lower()
        self.pack_factor = 32 // self.bits

    def _debug_nonfinite_enabled(self) -> bool:
        return os.environ.get("NANOVLLM_AWQ_DEBUG_FINITE", "").strip() == "1"

    def _raise_nonfinite(self, layer: nn.Module, where: str, tensor: torch.Tensor) -> None:
        layer_name = getattr(layer, "_nanovllm_module_name", layer.__class__.__name__)
        finite_mask = torch.isfinite(tensor)
        num_bad = int((~finite_mask).sum().item())
        bad_kind = "non-finite"
        if num_bad > 0:
            bad_values = tensor[~finite_mask]
            if torch.isnan(bad_values).any():
                bad_kind = "nan"
            elif torch.isinf(bad_values).any():
                bad_kind = "inf"
        absmax = float(torch.nan_to_num(tensor.detach().to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0).abs().max().item())
        raise RuntimeError(
            f"AWQ layer {layer_name} produced {bad_kind} values at {where}: "
            f"num_bad={num_bad}, shape={tuple(tensor.shape)}, absmax={absmax:.6g}"
        )

    def create_weights(
        self,
        layer: nn.Module,
        input_size: int,
        output_size: int,
        bias: bool = False,
        params_dtype: torch.dtype | None = None,
    ) -> None:
        num_groups = _ceil_div(input_size, self.group_size)
        packed_output_size = _ceil_div(output_size, self.pack_factor)
        layer.register_buffer("qweight", torch.zeros(input_size, packed_output_size, dtype=torch.int32))
        layer.register_buffer("qzeros", torch.zeros(num_groups, packed_output_size, dtype=torch.int32))
        layer.register_buffer("scales", torch.zeros(num_groups, output_size, dtype=torch.float16))
        layer.register_buffer("g_idx", torch.zeros(input_size, dtype=torch.int32))
        layer._nanovllm_awq_ready = False
        layer._nanovllm_awq_loaded_tensors = set()
        layer._nanovllm_awq_g_idx_loaded = False
        if bias:
            dtype = params_dtype or torch.get_default_dtype()
            layer.bias = nn.Parameter(torch.empty(output_size, dtype=dtype))
        else:
            layer.register_parameter("bias", None)

    def _packed_output_slice(self, layer: nn.Module, shard_id: Any) -> tuple[int, int] | None:
        if shard_id is None:
            return None
        if hasattr(layer, "output_sizes"):
            shard_id = int(shard_id)
            offset = sum(layer.output_sizes[:shard_id]) // layer.tp_size
            size = layer.output_sizes[shard_id] // layer.tp_size
            return offset, size
        if hasattr(layer, "num_heads") and hasattr(layer, "num_kv_heads") and hasattr(layer, "head_size"):
            if shard_id == "q":
                size = layer.num_heads * layer.head_size
                offset = 0
            elif shard_id == "k":
                size = layer.num_kv_heads * layer.head_size
                offset = layer.num_heads * layer.head_size
            elif shard_id == "v":
                size = layer.num_kv_heads * layer.head_size
                offset = (layer.num_heads + layer.num_kv_heads) * layer.head_size
            else:
                raise ValueError(f"Unknown packed shard id: {shard_id!r}")
            return offset, size
        return None

    def _copy_narrowed(self, target: torch.Tensor, source: torch.Tensor, dim: int, start: int, size: int) -> None:
        target_view = target.data.narrow(dim, start, size)
        target_view.copy_(source.to(device=target.device, dtype=target.dtype))

    def _load_qweight(self, layer: nn.Module, loaded_weight: torch.Tensor, shard_id: Any | None = None) -> None:
        source = loaded_weight.detach().to(torch.int32).contiguous()
        packed = self._packed_output_slice(layer, shard_id)
        if packed is not None:
            offset, size = packed
            packed_offset = offset // self.pack_factor
            packed_size = _ceil_div(size, self.pack_factor)
            if getattr(layer, "tp_size", 1) > 1 and source.shape[1] == packed_size * layer.tp_size:
                source = source.chunk(layer.tp_size, 1)[layer.tp_rank]
            self._copy_narrowed(layer.qweight, source[:, :packed_size], 1, packed_offset, packed_size)
            layer._nanovllm_awq_loaded_tensors.add("qweight")
            return

        target = layer.qweight
        if source.shape == target.shape:
            target.data.copy_(source.to(device=target.device, dtype=target.dtype))
            layer._nanovllm_awq_loaded_tensors.add("qweight")
            return
        if getattr(layer, "tp_dim", None) == 1 and source.shape[0] == target.shape[0] * layer.tp_size:
            start = layer.tp_rank * target.shape[0]
            self._copy_narrowed(target, source.narrow(0, start, target.shape[0]), 0, 0, target.shape[0])
            layer._nanovllm_awq_loaded_tensors.add("qweight")
            return
        if getattr(layer, "tp_dim", None) == 0 and source.shape[1] == target.shape[1] * layer.tp_size:
            start = layer.tp_rank * target.shape[1]
            self._copy_narrowed(target, source.narrow(1, start, target.shape[1]), 1, 0, target.shape[1])
            layer._nanovllm_awq_loaded_tensors.add("qweight")
            return
        target.data.copy_(source[: target.shape[0], : target.shape[1]].to(device=target.device, dtype=target.dtype))
        layer._nanovllm_awq_loaded_tensors.add("qweight")

    def _load_qzeros(self, layer: nn.Module, loaded_weight: torch.Tensor, shard_id: Any | None = None) -> None:
        source = loaded_weight.detach().to(torch.int32).contiguous()
        packed = self._packed_output_slice(layer, shard_id)
        if packed is not None:
            offset, size = packed
            packed_offset = offset // self.pack_factor
            packed_size = _ceil_div(size, self.pack_factor)
            if getattr(layer, "tp_size", 1) > 1 and source.shape[1] == packed_size * layer.tp_size:
                source = source.chunk(layer.tp_size, 1)[layer.tp_rank]
            self._copy_narrowed(layer.qzeros, source[:, :packed_size], 1, packed_offset, packed_size)
            layer._nanovllm_awq_loaded_tensors.add("qzeros")
            return

        target = layer.qzeros
        if source.shape == target.shape:
            target.data.copy_(source.to(device=target.device, dtype=target.dtype))
            layer._nanovllm_awq_loaded_tensors.add("qzeros")
            return
        if getattr(layer, "tp_dim", None) == 1 and source.shape[0] == target.shape[0] * layer.tp_size:
            start = layer.tp_rank * target.shape[0]
            self._copy_narrowed(target, source.narrow(0, start, target.shape[0]), 0, 0, target.shape[0])
            layer._nanovllm_awq_loaded_tensors.add("qzeros")
            return
        if getattr(layer, "tp_dim", None) == 0 and source.shape[1] == target.shape[1] * layer.tp_size:
            start = layer.tp_rank * target.shape[1]
            self._copy_narrowed(target, source.narrow(1, start, target.shape[1]), 1, 0, target.shape[1])
            layer._nanovllm_awq_loaded_tensors.add("qzeros")
            return
        target.data.copy_(source[: target.shape[0], : target.shape[1]].to(device=target.device, dtype=target.dtype))
        layer._nanovllm_awq_loaded_tensors.add("qzeros")

    def _load_scales(self, layer: nn.Module, loaded_weight: torch.Tensor, shard_id: Any | None = None) -> None:
        source = loaded_weight.detach().to(torch.float16).contiguous()
        packed = self._packed_output_slice(layer, shard_id)
        if packed is not None:
            offset, size = packed
            if getattr(layer, "tp_size", 1) > 1 and source.shape[1] == size * layer.tp_size:
                source = source.chunk(layer.tp_size, 1)[layer.tp_rank]
            self._copy_narrowed(layer.scales, source[:, :size], 1, offset, size)
            layer._nanovllm_awq_loaded_tensors.add("scales")
            return

        target = layer.scales
        if source.shape == target.shape:
            target.data.copy_(source.to(device=target.device, dtype=target.dtype))
            layer._nanovllm_awq_loaded_tensors.add("scales")
            return
        if getattr(layer, "tp_dim", None) == 1 and source.shape[0] == target.shape[0] * layer.tp_size:
            start = layer.tp_rank * target.shape[0]
            self._copy_narrowed(target, source.narrow(0, start, target.shape[0]), 0, 0, target.shape[0])
            layer._nanovllm_awq_loaded_tensors.add("scales")
            return
        if getattr(layer, "tp_dim", None) == 0 and source.shape[1] == target.shape[1] * layer.tp_size:
            start = layer.tp_rank * target.shape[1]
            self._copy_narrowed(target, source.narrow(1, start, target.shape[1]), 1, 0, target.shape[1])
            layer._nanovllm_awq_loaded_tensors.add("scales")
            return
        target.data.copy_(source[: target.shape[0], : target.shape[1]].to(device=target.device, dtype=target.dtype))
        layer._nanovllm_awq_loaded_tensors.add("scales")

    def _load_g_idx(self, layer: nn.Module, loaded_weight: torch.Tensor) -> None:
        source = loaded_weight.detach().to(torch.int32).view(-1).contiguous()
        target = layer.g_idx
        if source.numel() == target.numel():
            target.data.copy_(source.to(device=target.device, dtype=target.dtype))
            layer._nanovllm_awq_g_idx_loaded = True
            return
        if getattr(layer, "tp_dim", None) == 1 and source.numel() == target.numel() * layer.tp_size:
            start = layer.tp_rank * target.numel()
            target.data.copy_(source.narrow(0, start, target.numel()).to(device=target.device, dtype=target.dtype))
            layer._nanovllm_awq_g_idx_loaded = True
            return
        target.data.copy_(source[: target.numel()].to(device=target.device, dtype=target.dtype))
        layer._nanovllm_awq_g_idx_loaded = True

    def load_named_tensor(
        self,
        layer: nn.Module,
        tensor_name: str,
        loaded_weight: torch.Tensor,
        shard_id: Any | None = None,
    ) -> bool:
        if tensor_name == "qweight":
            self._load_qweight(layer, loaded_weight, shard_id=shard_id)
            return True
        if tensor_name == "qzeros":
            self._load_qzeros(layer, loaded_weight, shard_id=shard_id)
            return True
        if tensor_name == "scales":
            self._load_scales(layer, loaded_weight, shard_id=shard_id)
            return True
        if tensor_name in {"g_idx", "weight_g_idx"}:
            self._load_g_idx(layer, loaded_weight)
            return True
        return False

    def _default_out_dtype(self, layer: nn.Module, x: torch.Tensor) -> torch.dtype:
        bias = getattr(layer, "bias", None)
        if bias is not None:
            return bias.dtype
        if x.dtype in (torch.float16, torch.bfloat16, torch.float32):
            return x.dtype
        return torch.float16

    def _unpack_packed_int4(self, packed: torch.Tensor) -> torch.Tensor:
        shifts = torch.arange(0, 32, self.bits, device=packed.device, dtype=torch.int32)
        unpacked = torch.bitwise_right_shift(packed.unsqueeze(-1), shifts).bitwise_and((1 << self.bits) - 1)
        unpacked = unpacked.view(packed.shape[0], packed.shape[1], 4, 2)
        unpacked = unpacked.permute(0, 1, 3, 2).contiguous()
        return unpacked.reshape(packed.shape[0], packed.shape[1] * self.pack_factor)

    def _group_indices(self, layer: nn.Module) -> torch.Tensor:
        k = layer.qweight.shape[0]
        num_groups = layer.scales.shape[0]
        g_idx = getattr(layer, "g_idx", None)
        if g_idx is not None and g_idx.numel() == k and torch.any(g_idx != 0):
            return g_idx.to(device=layer.qweight.device, dtype=torch.long).clamp_(0, num_groups - 1)
        base = torch.arange(k, device=layer.qweight.device, dtype=torch.long)
        return torch.div(base, self.group_size, rounding_mode="floor").clamp_(0, num_groups - 1)

    def _dequantize_weight(self, layer: nn.Module) -> torch.Tensor:
        unpacked_weight = self._unpack_packed_int4(layer.qweight)[:, : layer.scales.shape[1]]
        group_indices = self._group_indices(layer)
        scales = layer.scales.to(device=layer.qweight.device, dtype=torch.float32)[group_indices]

        if self.zero_point:
            unpacked_zeros = self._unpack_packed_int4(layer.qzeros)[:, : layer.scales.shape[1]]
            zeros = unpacked_zeros.to(device=layer.qweight.device, dtype=torch.float32)[group_indices]
            weight = (unpacked_weight.to(torch.float32) - (zeros + 1.0)) * scales
        else:
            weight = (unpacked_weight.to(torch.float32) - 8.0) * scales
        return weight.t().contiguous()

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bias = bias if bias is not None else getattr(layer, "bias", None)
        out_dtype = self._default_out_dtype(layer, x)
        weight = self._dequantize_weight(layer).to(dtype=out_dtype)
        x = x.to(dtype=out_dtype)
        if self._debug_nonfinite_enabled():
            if not torch.isfinite(weight).all():
                self._raise_nonfinite(layer, "dequantized_weight", weight)
            if not torch.isfinite(x).all():
                self._raise_nonfinite(layer, "input", x)
            if bias is not None and not torch.isfinite(bias).all():
                self._raise_nonfinite(layer, "bias", bias)
        out = F.linear(x, weight, bias)
        if self._debug_nonfinite_enabled() and not torch.isfinite(out).all():
            self._raise_nonfinite(layer, "output", out)
        return out

    def post_load(self, layer: nn.Module) -> None:
        loaded_tensors = set(getattr(layer, "_nanovllm_awq_loaded_tensors", set()))
        required_tensors = {"qweight", "qzeros", "scales"}
        missing_tensors = sorted(required_tensors - loaded_tensors)
        if missing_tensors:
            layer_name = getattr(layer, "_nanovllm_module_name", layer.__class__.__name__)
            raise RuntimeError(
                f"AWQ layer {layer_name} is missing required checkpoint tensors: {', '.join(missing_tensors)}. "
                "This usually means the checkpoint format does not match nano-vllm's current AWQ loader."
            )
        if getattr(layer, "g_idx", None) is not None and layer.g_idx.numel() > 0 and not getattr(layer, "_nanovllm_awq_g_idx_loaded", False):
            base = torch.arange(layer.g_idx.numel(), device=layer.g_idx.device, dtype=torch.int32)
            layer.g_idx.data.copy_(torch.div(base, self.group_size, rounding_mode="floor"))
        layer._nanovllm_awq_ready = True
