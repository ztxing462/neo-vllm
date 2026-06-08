from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from nanovllm.quantization.base import LinearMethodBase, QuantizationConfig
from nanovllm.quantization.fp8_kernels import launch_w8a16_gemm, launch_w8a8_static_gemm


_FP8_DTYPES = tuple(
    dtype
    for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
    if (dtype := getattr(torch, name, None)) is not None
)
_DEFAULT_FP8_DTYPE = getattr(torch, "float8_e4m3fn", None)


def _normalize_fp8_scheme(scheme: str | None) -> str:
    scheme = str(scheme or "w8a16").lower()
    if scheme == "w8a8":
        return "w8a8_static"
    if scheme not in {"w8a16", "w8a8_static"}:
        raise ValueError(f"Unsupported fp8_scheme: {scheme!r}")
    return scheme


def is_fp8_config(config: dict[str, Any] | None) -> bool:
    if not config:
        return False
    return str(config.get("quant_method") or "").lower() == "fp8"


class Fp8Config(QuantizationConfig):
    def __init__(self, raw_config: dict[str, Any]):
        super().__init__(raw_config)
        self.fp8_scheme = self._infer_fp8_scheme(raw_config)

    @classmethod
    def get_name(cls) -> str:
        return "fp8"

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Fp8Config":
        return cls(config)

    @staticmethod
    def _infer_fp8_scheme(config: dict[str, Any]) -> str:
        explicit = config.get("fp8_scheme")
        if explicit is not None:
            return _normalize_fp8_scheme(str(explicit))
        if str(config.get("activation_scheme") or "").lower() == "static":
            return "w8a8_static"
        return "w8a16"

    def get_linear_method(self, layer: nn.Module, prefix: str) -> LinearMethodBase | None:
        return Fp8LinearMethod(fp8_scheme=self.fp8_scheme)

    def prefers_raw_checkpoint_loading(self) -> bool:
        return True


class Fp8LinearMethod(LinearMethodBase):
    """FP8 linear runtime for native nano-vllm exports and compressed-tensors FP8 weights.

    Internal storage keeps checkpoint weights in ``qweight`` (uint8 view of E4M3 data) with
    the same ``[out, in]`` layout as dense ``Linear.weight``. Runtime matmuls use:

    - ``w8a16``: BF16 activations x FP8 weights via the Triton kernel when available.
    - ``w8a8_static``: static FP8 activation quantization + ``torch._scaled_mm``.

    Both paths fall back to dense dequantization so the model remains usable without the
    optimized backend.
    """

    def __init__(self, fp8_scheme: str = "w8a16", out_dtype: torch.dtype | None = None):
        self.fp8_scheme = _normalize_fp8_scheme(fp8_scheme)
        self.out_dtype = out_dtype

    def _layer_debug_name(self, layer: nn.Module) -> str:
        explicit_name = getattr(layer, "_nanovllm_module_name", None)
        if explicit_name:
            return explicit_name
        input_size = getattr(layer, "input_size", "?")
        output_size = getattr(layer, "output_size", "?")
        return f"{layer.__class__.__name__}({input_size}->{output_size})"

    def _fallback_bucket(self, layer: nn.Module) -> dict[str, Any]:
        stats = getattr(layer, "_nanovllm_fp8_fallback_stats", None)
        if stats is None:
            stats = {}
            setattr(layer, "_nanovllm_fp8_fallback_stats", stats)
        bucket = stats.setdefault(
            self.fp8_scheme,
            {
                "count": 0,
                "reasons": {},
                "logged_reasons": set(),
            },
        )
        return bucket

    def _record_fallback(self, layer: nn.Module, reason: str) -> None:
        bucket = self._fallback_bucket(layer)
        bucket["count"] += 1
        bucket["reasons"][reason] = bucket["reasons"].get(reason, 0) + 1
        if reason not in bucket["logged_reasons"]:
            print(f"[fp8] {self.fp8_scheme} fallback at {self._layer_debug_name(layer)}: {reason}")
            bucket["logged_reasons"].add(reason)

    def create_weights(
        self,
        layer: nn.Module,
        input_size: int,
        output_size: int,
        bias: bool = False,
        params_dtype: torch.dtype | None = None,
    ) -> None:
        layer.register_buffer("qweight", torch.empty(output_size, input_size, dtype=torch.uint8))
        layer.register_buffer("weight_scale", torch.ones(output_size, dtype=torch.float32))
        input_scale = torch.zeros(1, dtype=torch.float32) if self.fp8_scheme == "w8a8_static" else torch.empty(0, dtype=torch.float32)
        layer.register_buffer("input_scale", input_scale)
        layer.register_buffer("qweight_t", torch.empty(0, dtype=torch.uint8), persistent=False)
        layer._nanovllm_fp8_ready = False
        if bias:
            dtype = params_dtype or torch.get_default_dtype()
            layer.bias = nn.Parameter(torch.empty(output_size, dtype=dtype))
        else:
            layer.register_parameter("bias", None)

    def _copy_buffer(self, layer: nn.Module, name: str, value: torch.Tensor) -> torch.Tensor:
        value = value.detach().contiguous()
        target = getattr(layer, name, None)
        if target is not None and isinstance(target, torch.Tensor) and target.shape == value.shape and target.dtype == value.dtype:
            target.data.copy_(value.to(device=target.device, dtype=target.dtype))
            return target
        new_value = value.to(device=getattr(target, "device", value.device))
        layer._buffers[name] = new_value
        return new_value

    def _qweight_to_uint8(self, loaded_weight: torch.Tensor) -> torch.Tensor:
        if loaded_weight.dtype == torch.uint8:
            return loaded_weight.detach().contiguous()
        if loaded_weight.dtype in _FP8_DTYPES:
            return loaded_weight.detach().contiguous().view(torch.uint8)
        if _DEFAULT_FP8_DTYPE is None:
            raise RuntimeError("This PyTorch build does not expose float8 dtypes required for FP8 checkpoints.")
        return loaded_weight.detach().to(torch.float32).to(_DEFAULT_FP8_DTYPE).contiguous().view(torch.uint8)

    def _load_full_qweight(self, layer: nn.Module, loaded_weight: torch.Tensor) -> None:
        target = layer.qweight
        source = self._qweight_to_uint8(loaded_weight)
        if source.ndim == 0:
            target.data.fill_(int(source.item()))
            return
        tp_dim = getattr(layer, "tp_dim", None)
        if tp_dim is not None and tp_dim < source.ndim:
            target_size = target.shape[tp_dim]
            if source.shape != target.shape and source.shape[tp_dim] == target_size * max(getattr(layer, "tp_size", 1), 1):
                start = getattr(layer, "tp_rank", 0) * target_size
                source = source.narrow(tp_dim, start, target_size)
        target.data.copy_(source.to(device=target.device, dtype=torch.uint8))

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

    def _load_packed_qweight(self, layer: nn.Module, loaded_weight: torch.Tensor, shard_id: Any) -> None:
        packed = self._packed_output_slice(layer, shard_id)
        if packed is None:
            self._load_full_qweight(layer, loaded_weight)
            return
        offset, size = packed
        source = self._qweight_to_uint8(loaded_weight)
        if source.ndim > 0 and getattr(layer, "tp_size", 1) > 1:
            source = source.chunk(layer.tp_size, 0)[layer.tp_rank]
        target = layer.qweight.data.narrow(0, offset, size)
        target.copy_(source.to(device=layer.qweight.device, dtype=torch.uint8))

    def _load_weight_scale(self, layer: nn.Module, loaded_weight: torch.Tensor, shard_id: Any | None = None) -> None:
        flat = loaded_weight.detach().to(torch.float32).view(-1)
        target = layer.weight_scale
        packed = self._packed_output_slice(layer, shard_id)
        if packed is not None:
            offset, size = packed
            target_view = target.data.narrow(0, offset, size)
            if flat.numel() == 1:
                target_view.fill_(flat.item())
            else:
                source = flat
                if getattr(layer, "tp_size", 1) > 1 and source.numel() == size * layer.tp_size:
                    source = source.chunk(layer.tp_size, 0)[layer.tp_rank]
                target_view.copy_(source[:size].to(device=target.device, dtype=target.dtype))
            return

        if flat.numel() == 1:
            target.data.fill_(flat.item())
            return
        if getattr(layer, "tp_dim", None) == 0 and flat.numel() == target.numel() * max(getattr(layer, "tp_size", 1), 1):
            flat = flat.chunk(layer.tp_size, 0)[layer.tp_rank]
        target.data.copy_(flat[: target.numel()].to(device=target.device, dtype=target.dtype))

    def _load_input_scale(self, layer: nn.Module, loaded_weight: torch.Tensor) -> None:
        flat = loaded_weight.detach().to(torch.float32).view(-1)
        if flat.numel() == 0:
            return
        value = flat[:1].to(device=layer.qweight.device, dtype=torch.float32)
        target = getattr(layer, "input_scale", None)
        if target is None or target.numel() == 0:
            self._copy_buffer(layer, "input_scale", value)
            return
        if torch.all(target <= 0):
            target.data.copy_(value)
            return
        target.data.copy_(torch.maximum(target.to(device=value.device, dtype=torch.float32), value))

    def load_named_tensor(
        self,
        layer: nn.Module,
        tensor_name: str,
        loaded_weight: torch.Tensor,
        shard_id: Any | None = None,
    ) -> bool:
        if tensor_name in {"qweight", "weight"}:
            if shard_id is not None:
                self._load_packed_qweight(layer, loaded_weight, shard_id)
            else:
                self._load_full_qweight(layer, loaded_weight)
            return True
        if tensor_name == "weight_scale":
            self._load_weight_scale(layer, loaded_weight, shard_id=shard_id)
            return True
        if tensor_name == "input_scale":
            self._load_input_scale(layer, loaded_weight)
            return True
        return False

    def _default_out_dtype(self, layer: nn.Module, x: torch.Tensor) -> torch.dtype:
        if self.out_dtype is not None:
            return self.out_dtype
        bias = getattr(layer, "bias", None)
        if bias is not None:
            return bias.dtype
        if x.dtype in (torch.float16, torch.bfloat16, torch.float32):
            return x.dtype
        return torch.float16

    def _qweight_fp8(self, layer: nn.Module) -> torch.Tensor:
        if _DEFAULT_FP8_DTYPE is None:
            raise RuntimeError("This PyTorch build does not support float8 tensors.")
        return layer.qweight.view(_DEFAULT_FP8_DTYPE)

    def _qweight_transposed_fp8(self, layer: nn.Module) -> torch.Tensor:
        qweight_t = getattr(layer, "qweight_t", None)
        if qweight_t is not None and qweight_t.numel() > 0:
            return qweight_t.view(_DEFAULT_FP8_DTYPE)
        return self._qweight_fp8(layer).t().contiguous()

    def _dequantize_weight(self, layer: nn.Module) -> torch.Tensor:
        weight = self._qweight_fp8(layer).float()
        scale = getattr(layer, "weight_scale", None)
        if scale is None or scale.numel() == 0:
            return weight
        scale = scale.to(device=weight.device, dtype=torch.float32)
        if scale.ndim == 0 or scale.numel() == 1:
            return weight * scale.reshape(1, 1)
        return weight * scale.reshape(-1, 1)

    def _dense_fallback(
        self,
        layer: nn.Module,
        x_2d: torch.Tensor,
        bias: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        weight = self._dequantize_weight(layer).to(dtype=out_dtype)
        return F.linear(x_2d.to(dtype=out_dtype), weight, bias)

    def _apply_w8a16(
        self,
        layer: nn.Module,
        x_2d: torch.Tensor,
        bias: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        if _DEFAULT_FP8_DTYPE is None:
            self._record_fallback(layer, "torch.float8_e4m3fn is unavailable")
            return self._dense_fallback(layer, x_2d, bias, out_dtype)
        if not x_2d.is_cuda:
            self._record_fallback(layer, "input tensor is not on CUDA")
            return self._dense_fallback(layer, x_2d, bias, out_dtype)
        if not layer.qweight.is_cuda:
            self._record_fallback(layer, "qweight buffer is not on CUDA")
            return self._dense_fallback(layer, x_2d, bias, out_dtype)
        try:
            x_bf16 = x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)
            out = launch_w8a16_gemm(
                x_bf16,
                self._qweight_transposed_fp8(layer),
                layer.weight_scale,
                bias,
            )
            return out.to(dtype=out_dtype)
        except Exception as exc:
            self._record_fallback(layer, f"{type(exc).__name__}: {exc}")
            return self._dense_fallback(layer, x_2d, bias, out_dtype)

    def _apply_w8a8_static(
        self,
        layer: nn.Module,
        x_2d: torch.Tensor,
        bias: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        input_scale = getattr(layer, "input_scale", None)
        if (
            _DEFAULT_FP8_DTYPE is None
            or input_scale is None
            or input_scale.numel() == 0
            or not torch.all(input_scale > 0)
            or not x_2d.is_cuda
            or not layer.qweight.is_cuda
            or not hasattr(torch, "_scaled_mm")
        ):
            return self._dense_fallback(layer, x_2d, bias, out_dtype)
        try:
            out = launch_w8a8_static_gemm(
                x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16),
                input_scale,
                self._qweight_transposed_fp8(layer),
                layer.weight_scale,
                bias,
                w_fp8_nk=self._qweight_fp8(layer),
            )
            return out.to(dtype=out_dtype)
        except Exception:
            return self._dense_fallback(layer, x_2d, bias, out_dtype)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bias = bias if bias is not None else getattr(layer, "bias", None)
        original_shape = x.shape[:-1]
        x_2d = x.reshape(-1, x.shape[-1])
        out_dtype = self._default_out_dtype(layer, x)

        if self.fp8_scheme == "w8a16":
            out = self._apply_w8a16(layer, x_2d, bias, out_dtype)
        elif self.fp8_scheme == "w8a8_static":
            out = self._apply_w8a8_static(layer, x_2d, bias, out_dtype)
        else:
            raise ValueError(f"Unknown fp8_scheme: {self.fp8_scheme}")
        return out.reshape(*original_shape, -1)

    def post_load(self, layer: nn.Module) -> None:
        input_scale = getattr(layer, "input_scale", None)
        if self.fp8_scheme == "w8a8_static" and input_scale is not None and input_scale.numel() > 0 and torch.any(input_scale <= 0):
            input_scale.data.fill_(1.0)
        if getattr(layer, "qweight", None) is not None:
            self._copy_buffer(layer, "qweight_t", layer.qweight.t().contiguous())
        layer._nanovllm_fp8_ready = bool(getattr(layer, "qweight", None) is not None)
