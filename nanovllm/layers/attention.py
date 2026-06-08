from __future__ import annotations

import importlib
import warnings
from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn

from nanovllm.utils.context import get_context

try:
    import triton
    import triton.language as tl
except Exception:  
    triton = None
    tl = None


@dataclass(frozen=True)
class _FlashBackend:
    name: str
    varlen_func: Callable | None
    with_kvcache_func: Callable | None


def _resolve_flash_backend() -> _FlashBackend:
    candidates = [
        ("flash_attn_v3", "flash_attn_interface"),
        ("flash_attn_v3", "hopper.flash_attn_interface"),
        ("flash_attn_v2", "flash_attn"),
        ("flash_attn_v2", "flash_attn.flash_attn_interface"),
    ]
    for backend_name, module_name in candidates:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        varlen_func = getattr(module, "flash_attn_varlen_func", None)
        with_kvcache_func = getattr(module, "flash_attn_with_kvcache", None)
        if callable(varlen_func) and callable(with_kvcache_func):
            return _FlashBackend(backend_name, varlen_func, with_kvcache_func)
    return _FlashBackend("plain_attention", None, None)


_FLASH_BACKEND = _resolve_flash_backend()
_FLASH_DISABLE_WARNED = False


def get_attention_backend_name() -> str:
    return _FLASH_BACKEND.name


def _maybe_disable_flash_backend(exc: Exception) -> bool:
    global _FLASH_BACKEND, _FLASH_DISABLE_WARNED

    message = str(exc).lower()
    fallback_markers = (
        "no module named",
        "undefined symbol",
        "no kernel image",
        "not implemented",
        "requires cuda",
        "requires sm",
        "operator not found",
        "not supported on this gpu",
    )
    if not any(marker in message for marker in fallback_markers):
        return False

    if _FLASH_BACKEND.varlen_func is not None and not _FLASH_DISABLE_WARNED:
        warnings.warn(
            f"Disabling {_FLASH_BACKEND.name} after runtime failure: {exc}. "
            "Falling back to plain attention.",
            RuntimeWarning,
            stacklevel=2,
        )
        _FLASH_DISABLE_WARNED = True
    _FLASH_BACKEND = _FlashBackend("plain_attention", None, None)
    return True


if triton is not None:
    @triton.jit
    def store_kvcache_kernel(
        key_ptr,
        key_stride,
        value_ptr,
        value_stride,
        k_cache_ptr,
        v_cache_ptr,
        slot_mapping_ptr,
        D: tl.constexpr,
    ):
        idx = tl.program_id(0)
        key_offsets = idx * key_stride + tl.arange(0, D)
        value_offsets = idx * value_stride + tl.arange(0, D)
        key = tl.load(key_ptr + key_offsets)
        value = tl.load(value_ptr + value_offsets)
        slot = tl.load(slot_mapping_ptr + idx)
        cache_offsets = slot * D + tl.arange(0, D)
        tl.store(k_cache_ptr + cache_offsets, key)
        tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
):
    n_tokens, num_heads, head_dim = key.shape
    assert slot_mapping.numel() == n_tokens

    if triton is not None:
        d_model = num_heads * head_dim
        assert key.stride(-1) == 1 and value.stride(-1) == 1
        assert key.stride(1) == head_dim and value.stride(1) == head_dim
        assert k_cache.stride(1) == d_model and v_cache.stride(1) == d_model
        store_kvcache_kernel[(n_tokens,)](
            key,
            key.stride(0),
            value,
            value.stride(0),
            k_cache,
            v_cache,
            slot_mapping,
            d_model,
        )
        return

    flat_k_cache = k_cache.view(-1, num_heads, head_dim)
    flat_v_cache = v_cache.view(-1, num_heads, head_dim)
    indices = slot_mapping.to(dtype=torch.long)
    flat_k_cache.index_copy_(0, indices, key)
    flat_v_cache.index_copy_(0, indices, value)


def _expand_kv_heads(x: torch.Tensor, num_q_heads: int) -> torch.Tensor:
    if x.size(1) == num_q_heads:
        return x
    assert num_q_heads % x.size(1) == 0
    return x.repeat_interleave(num_q_heads // x.size(1), dim=1)


def _bottom_right_causal_mask(q_len: int, k_len: int, device: torch.device) -> torch.Tensor:
    q_idx = torch.arange(q_len, device=device)
    k_idx = torch.arange(k_len, device=device)
    max_k_idx = (k_len - q_len) + q_idx
    return k_idx.unsqueeze(0) <= max_k_idx.unsqueeze(1)


def _paged_cache_to_tokens(cache: torch.Tensor, block_row: torch.Tensor, seqlen: int) -> torch.Tensor:
    if seqlen <= 0:
        return cache.new_empty((0, cache.size(2), cache.size(3)))

    parts = []
    remaining = seqlen
    for block_id in block_row.tolist():
        block_id = int(block_id)
        if block_id < 0 or remaining <= 0:
            break
        take = min(cache.size(1), remaining)
        parts.append(cache[block_id, :take])
        remaining -= take
    if not parts:
        return cache.new_empty((0, cache.size(2), cache.size(3)))
    return torch.cat(parts, dim=0)


def _plain_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    k = _expand_kv_heads(k, q.size(1))
    v = _expand_kv_heads(v, q.size(1))

    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * scale
    mask = _bottom_right_causal_mask(q.size(0), k.size(0), q.device)
    scores = scores.masked_fill(~mask.unsqueeze(0), torch.finfo(scores.dtype).min)
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
    return torch.einsum("hqk,khd->qhd", probs.to(v.dtype), v)


def _plain_prefill_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    context = get_context()
    outputs = []
    batch_size = int(context.cu_seqlens_q.numel() - 1)

    for batch_idx in range(batch_size):
        q_start = int(context.cu_seqlens_q[batch_idx].item())
        q_end = int(context.cu_seqlens_q[batch_idx + 1].item())
        q_seq = q[q_start:q_end]

        if context.block_tables is None:
            k_seq = k[q_start:q_end]
            v_seq = v[q_start:q_end]
        else:
            k_start = int(context.cu_seqlens_k[batch_idx].item())
            k_end = int(context.cu_seqlens_k[batch_idx + 1].item())
            k_len = k_end - k_start
            block_row = context.block_tables[batch_idx]
            k_seq = _paged_cache_to_tokens(k_cache, block_row, k_len)
            v_seq = _paged_cache_to_tokens(v_cache, block_row, k_len)

        outputs.append(_plain_attention(q_seq, k_seq, v_seq, scale))

    return torch.cat(outputs, dim=0) if outputs else q.new_empty((0, q.size(1), q.size(2)))


def _plain_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    context = get_context()
    outputs = []
    batch_size = q.size(0)

    for batch_idx in range(batch_size):
        q_seq = q[batch_idx]
        seqlen = int(context.context_lens[batch_idx].item())
        block_row = context.block_tables[batch_idx]
        k_seq = _paged_cache_to_tokens(k_cache, block_row, seqlen)
        v_seq = _paged_cache_to_tokens(v_cache, block_row, seqlen)
        outputs.append(_plain_attention(q_seq, k_seq, v_seq, scale))

    return torch.stack(outputs, dim=0) if outputs else q.new_empty((0,) + q.shape[1:])


class Attention(nn.Module):
    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        o: torch.Tensor
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache

        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)

        if context.is_prefill:
            if context.block_tables is not None:
                k, v = k_cache, v_cache
            if _FLASH_BACKEND.varlen_func is not None:
                try:
                    o = _FLASH_BACKEND.varlen_func(
                        q,
                        k,
                        v,
                        max_seqlen_q=context.max_seqlen_q,
                        cu_seqlens_q=context.cu_seqlens_q,
                        max_seqlen_k=context.max_seqlen_k,
                        cu_seqlens_k=context.cu_seqlens_k,
                        softmax_scale=self.scale,
                        causal=True,
                        block_table=context.block_tables,
                    )
                except (RuntimeError, NotImplementedError) as exc:
                    if not _maybe_disable_flash_backend(exc):
                        raise
                    o = _plain_prefill_attention(q, k, v, k_cache, v_cache, self.scale)
            else:
                o = _plain_prefill_attention(q, k, v, k_cache, v_cache, self.scale)
        else:
            if context.is_speculative:
                q = q.reshape(-1, context.num_speculative_tokens + 1, self.num_heads, self.head_dim)
            else:
                q = q.unsqueeze(1)

            if _FLASH_BACKEND.with_kvcache_func is not None:
                try:
                    o = _FLASH_BACKEND.with_kvcache_func(
                        q,
                        k_cache,
                        v_cache,
                        cache_seqlens=context.context_lens,
                        block_table=context.block_tables,
                        softmax_scale=self.scale,
                        causal=True,
                    )
                except (RuntimeError, NotImplementedError) as exc:
                    if not _maybe_disable_flash_backend(exc):
                        raise
                    o = _plain_decode_attention(q, k_cache, v_cache, self.scale)
            else:
                o = _plain_decode_attention(q, k_cache, v_cache, self.scale)

        o = o.view(-1, self.num_heads * self.head_dim)
        return o
