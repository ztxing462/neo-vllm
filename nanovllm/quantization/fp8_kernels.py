from __future__ import annotations

import torch
import torch.nn.functional as F


_FP8_DTYPE = getattr(torch, "float8_e4m3fn", None)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


def _scaled_mm(*args, **kwargs) -> torch.Tensor:
    out = torch._scaled_mm(*args, **kwargs)
    if isinstance(out, tuple):
        return out[0]
    return out


if _HAS_TRITON:
    @triton.jit
    def _quantize_bf16_to_fp8_kernel(
        x_ptr,
        out_ptr,
        inv_scale_ptr,
        M,
        K,
        stride_xm,
        stride_xk,
        stride_om,
        stride_ok,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        inv_s = tl.load(inv_scale_ptr)
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < M

        for kk in range(0, tl.cdiv(K, BLOCK_K)):
            cur_k = kk * BLOCK_K + offs_k
            mask_k = cur_k < K
            mask = mask_m[:, None] & mask_k[None, :]
            a = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + cur_k[None, :] * stride_xk,
                mask=mask,
                other=0.0,
            )
            x_f = a.to(tl.float32) * inv_s
            x_f = tl.clamp(x_f, -448.0, 448.0)
            fp8v = x_f.to(tl.float8e4nv)
            tl.store(
                out_ptr + offs_m[:, None] * stride_om + cur_k[None, :] * stride_ok,
                fp8v,
                mask=mask,
            )


    def _quantize_bf16_to_fp8_triton(x_bf16: torch.Tensor, input_scale: torch.Tensor) -> torch.Tensor:
        assert _FP8_DTYPE is not None
        assert x_bf16.is_cuda and x_bf16.dtype == torch.bfloat16 and x_bf16.is_contiguous()
        dev = x_bf16.device
        M, K = x_bf16.shape
        s_x = input_scale.to(device=dev, dtype=torch.float32).reshape(())
        inv_scale = torch.reciprocal(s_x)
        out = torch.empty((M, K), device=dev, dtype=_FP8_DTYPE)
        BLOCK_M, BLOCK_K = 64, 256
        grid = (triton.cdiv(M, BLOCK_M),)
        _quantize_bf16_to_fp8_kernel[grid](
            x_bf16,
            out,
            inv_scale,
            M,
            K,
            x_bf16.stride(0),
            x_bf16.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
        )
        return out


    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 256}, num_stages=4, num_warps=4),
            triton.Config({"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128}, num_stages=4, num_warps=8),
            triton.Config({"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128}, num_stages=3, num_warps=8),
            triton.Config({"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64}, num_stages=3, num_warps=8),
        ],
        key=["M", "N", "K"],
    )
    @triton.jit
    def _w8a16_gemm_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        w_scale_ptr,
        bias_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
        num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        offs_k = tl.arange(0, BLOCK_SIZE_K)

        a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

        w_scale = tl.load(w_scale_ptr + offs_bn)
        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

        for kk in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            k_mask = (kk * BLOCK_SIZE_K + offs_k) < K
            a_bf16 = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
            b_fp8 = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
            b_bf16 = b_fp8.to(tl.bfloat16)
            acc += tl.dot(a_bf16, b_bf16, out_dtype=tl.float32)
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K * stride_bk

        c = acc * w_scale[None, :]
        if bias_ptr is not None:
            c += tl.load(bias_ptr + offs_bn)[None, :]

        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        tl.store(
            c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :],
            c.to(tl.bfloat16),
            mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < N),
        )


    def launch_w8a16_gemm(
        x_bf16: torch.Tensor,
        w_fp8: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        assert x_bf16.is_cuda and w_fp8.is_cuda
        M, K = x_bf16.shape
        N = w_fp8.shape[1]
        out = torch.empty((M, N), device=x_bf16.device, dtype=torch.bfloat16)
        grid = lambda META: (triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),)
        _w8a16_gemm_kernel[grid](
            x_bf16,
            w_fp8,
            out,
            weight_scale,
            bias,
            M,
            N,
            K,
            x_bf16.stride(0),
            x_bf16.stride(1),
            w_fp8.stride(0),
            w_fp8.stride(1),
            out.stride(0),
            out.stride(1),
            GROUP_SIZE_M=8,
        )
        return out


else:
    def _quantize_bf16_to_fp8_triton(x_bf16: torch.Tensor, input_scale: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("Triton is not available for FP8 quantization.")


    def launch_w8a16_gemm(
        x_bf16: torch.Tensor,
        w_fp8: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        raise RuntimeError("Triton is not available for the W8A16 FP8 kernel.")


def _quantize_activation_to_fp8(x: torch.Tensor, input_scale: torch.Tensor, dev: torch.device) -> torch.Tensor:
    if _FP8_DTYPE is None:
        raise RuntimeError("This PyTorch build does not support float8 tensors.")
    s_x = input_scale.to(device=dev, dtype=torch.float32).reshape(())
    if x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous() and x.device == dev and _HAS_TRITON:
        return _quantize_bf16_to_fp8_triton(x, input_scale)
    finfo = torch.finfo(_FP8_DTYPE)
    x_f = x.float() if x.dtype != torch.float32 else x
    return (x_f / s_x).clamp(finfo.min, finfo.max).to(_FP8_DTYPE)


def launch_w8a8_static_gemm(
    x: torch.Tensor,
    input_scale: torch.Tensor,
    w_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    w_fp8_nk: torch.Tensor | None = None,
) -> torch.Tensor:
    if _FP8_DTYPE is None:
        raise RuntimeError("This PyTorch build does not support float8 tensors.")
    assert x.is_cuda and w_fp8.is_cuda
    assert hasattr(torch, "_scaled_mm")
    dev = x.device
    s_x = input_scale.to(device=dev, dtype=torch.float32).reshape(())
    w_s = weight_scale.to(device=dev, dtype=torch.float32)
    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    x_fp8 = _quantize_activation_to_fp8(x_bf16.contiguous(), input_scale, dev)

    K = x_fp8.shape[1]
    K_w, N = w_fp8.shape
    assert K == K_w

    K_pad = (K + 15) // 16 * 16
    N_pad = (N + 15) // 16 * 16
    if K_pad != K or N_pad != N:
        x_fp8 = F.pad(x_fp8, (0, K_pad - K), value=0)
        w_use = F.pad(w_fp8, (0, N_pad - N, 0, K_pad - K), value=0)
        mat2 = w_use.t().contiguous().t()
    elif w_fp8_nk is not None:
        w_nk = w_fp8_nk if w_fp8_nk.dtype == _FP8_DTYPE else w_fp8_nk.view(_FP8_DTYPE)
        mat2 = w_nk.t()
    else:
        mat2 = w_fp8.t().contiguous().t()

    kwargs = {
        "out_dtype": torch.bfloat16,
    }
    try:
        out = _scaled_mm(x_fp8, mat2, s_x, torch.ones((), device=dev, dtype=torch.float32), use_fast_accum=True, **kwargs)
    except TypeError:
        out = _scaled_mm(x_fp8, mat2, s_x, torch.ones((), device=dev, dtype=torch.float32), **kwargs)

    out = out[:, :N].float() * w_s
    if bias is not None:
        out = out + bias.to(device=dev, dtype=torch.float32)
    return out.to(torch.bfloat16)
