from __future__ import annotations

import os
from glob import glob
from typing import Any

import torch
from torch import nn
from safetensors import safe_open

from nanovllm.quantization.compressed_tensors import CompressedTensorsConfig


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight.to(device=param.device, dtype=param.dtype))


def _iter_dense_safetensors_weights(path: str):
    for file in sorted(glob(os.path.join(path, "*.safetensors"))):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                yield weight_name, f.get_tensor(weight_name)


def _build_runtime_quant_config(quant_config: CompressedTensorsConfig | None):
    return quant_config.build_runtime_compression_config() if quant_config is not None else None


def _fallback_match_named_modules(model: nn.Module, targets, ignore=None):
    import re

    targets = list(targets or [])
    ignore = list(ignore or [])

    def _match_name(name: str, pattern: str) -> bool:
        if pattern.startswith("re:"):
            return re.match(pattern.removeprefix("re:"), name) is not None
        return pattern == name

    def _match_class(module: nn.Module, target: str) -> bool:
        return any(
            issubclass(cls, nn.Module)
            and (cls.__name__ == target or (cls.__name__ == "LinearBase" and target == "Linear"))
            for cls in module.__class__.__mro__
        )

    for name, module in model.named_modules():
        if not name:
            continue
        is_target = any(_match_name(name, target) or _match_class(module, target) for target in targets)
        is_ignored = any(_match_name(name, item) or _match_class(module, item) for item in ignore)
        if is_target and not is_ignored:
            yield name, module



def _build_names_to_scheme(model: nn.Module, runtime_cfg) -> dict[str, Any]:
    if runtime_cfg is None:
        return {}

    try:
        from compressed_tensors.utils.match import match_named_modules
    except Exception:
        match_named_modules = _fallback_match_named_modules

    names_to_scheme: dict[str, Any] = {}
    config_groups = getattr(runtime_cfg, "config_groups", {}) or {}
    ignore = list(getattr(runtime_cfg, "ignore", []) or [])

    for _group_name, scheme in config_groups.items():
        targets = list(getattr(scheme, "targets", []) or [])
        if not targets:
            continue
        for module_name, _module in match_named_modules(model, targets=targets, ignore=ignore):
            names_to_scheme[module_name] = scheme
    return names_to_scheme



def _flatten_loaded_entries(entries):
    for weight_name, value in entries:
        if isinstance(value, dict):
            for param_name, tensor in value.items():
                full_name = f"{weight_name}.{param_name}" if weight_name else param_name
                yield full_name, tensor
        else:
            yield weight_name, value



def _direct_quantized_decompress(file: str, runtime_cfg, names_to_scheme: dict[str, Any]):
    from compressed_tensors.compressors import BaseCompressor

    model_format = getattr(runtime_cfg, "format", None)
    if model_format and model_format != "mixed_precision":
        format_to_scheme = {model_format: names_to_scheme}
    else:
        format_to_scheme: dict[str, dict[str, Any]] = {}
        for module_name, scheme in names_to_scheme.items():
            fmt = getattr(scheme, "format", None)
            if fmt is None:
                continue
            format_to_scheme.setdefault(fmt, {})[module_name] = scheme

    for fmt, scoped_names_to_scheme in format_to_scheme.items():
        if not scoped_names_to_scheme:
            continue
        compressor = BaseCompressor.load_from_registry(fmt, config=runtime_cfg)
        yield from _flatten_loaded_entries(
            compressor.decompress(
                file,
                names_to_scheme=scoped_names_to_scheme,
                device="cpu",
            )
        )



def _try_load_compressed_file(
    file: str,
    quant_config: CompressedTensorsConfig | None,
    model: nn.Module | None,
):
    runtime_cfg = _build_runtime_quant_config(quant_config)
    names_to_scheme = (
        _build_names_to_scheme(model, runtime_cfg)
        if (runtime_cfg is not None and model is not None)
        else {}
    )

    last_error = None
    try:
        from compressed_tensors import load_compressed
    except Exception as exc:
        raise ImportError(
            "This model uses llmcompressor/compressed-tensors weights, but the runtime "
            "dependency is missing. Please install `compressed-tensors` (and typically "
            "`llmcompressor`) in the nano-vllm environment."
        ) from exc

    helper_attempts = []
    if runtime_cfg is not None:
        attempt = {"compression_config": runtime_cfg, "device": "cpu"}
        if names_to_scheme:
            attempt["names_to_scheme"] = names_to_scheme
        helper_attempts.append(attempt)
    helper_attempts.append({"device": "cpu"})
    helper_attempts.append({"compression_config": None, "device": "cpu"})

    for kwargs in helper_attempts:
        try:
            return _flatten_loaded_entries(load_compressed(file, **kwargs))
        except TypeError as exc:
            last_error = exc
            continue
        except Exception as exc:
            last_error = exc
            break

    if runtime_cfg is not None and names_to_scheme:
        try:
            return _direct_quantized_decompress(file, runtime_cfg, names_to_scheme)
        except Exception as exc:
            last_error = exc

    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Failed to load compressed checkpoint shard: {file}")



def _iter_compressed_tensors_weights(path: str, quant_config: CompressedTensorsConfig, model: nn.Module):
    if quant_config.prefers_raw_checkpoint_loading():
        yield from _iter_dense_safetensors_weights(path)
        return
    for file in sorted(glob(os.path.join(path, "*.safetensors"))):
        for weight_name, tensor in _try_load_compressed_file(file, quant_config, model):
            yield weight_name, tensor



def _iter_checkpoint_weights(path: str, model: nn.Module, quant_config=None):
    if isinstance(quant_config, CompressedTensorsConfig):
        yield from _iter_compressed_tensors_weights(path, quant_config, model)
    else:
        yield from _iter_dense_safetensors_weights(path)



def _resolve_param(model: nn.Module, name: str):
    try:
        return model.get_parameter(name)
    except Exception:
        return None



def _resolve_buffer(model: nn.Module, name: str):
    try:
        return model.get_buffer(name)
    except Exception:
        return None



def _resolve_module_and_local_name(model: nn.Module, name: str):
    if "." not in name:
        return model, name
    module_name, local_name = name.rsplit(".", 1)
    try:
        module = model.get_submodule(module_name)
    except Exception:
        return None, None
    return module, local_name



def _is_aux_quant_tensor(name: str) -> bool:
    suffixes = (
        "qzeros",
        "scales",
        "g_idx",
        "weight_scale",
        "weight_zero_point",
        "weight_packed",
        "weight_shape",
        "weight_g_idx",
        "weight_global_scale",
        "input_scale",
        "input_zero_point",
        "output_scale",
        "output_zero_point",
        "k_scale",
        "v_scale",
        "q_scale",
        "k_zero_point",
        "v_zero_point",
        "q_zero_point",
    )
    return name.endswith(suffixes)



def _load_into_named_tensor(model: nn.Module, full_name: str, loaded_weight: torch.Tensor, shard_id=None) -> bool:
    module, local_name = _resolve_module_and_local_name(model, full_name)
    if module is None or local_name is None:
        return False
    load_tensor = getattr(module, "load_tensor", None)
    if load_tensor is None:
        return False
    return bool(load_tensor(local_name, loaded_weight, shard_id=shard_id))



def load_model(model: nn.Module, path: str, quant_config=None):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    checkpoint_prefix_rewrites = tuple(getattr(model, "checkpoint_prefix_rewrites", ()))
    loaded_param_names: set[str] = set()
    skipped_weight_names: list[str] = []

    for module_name, module in model.named_modules():
        if module_name:
            setattr(module, "_nanovllm_module_name", module_name)

    for weight_name, loaded_weight in _iter_checkpoint_weights(path, model=model, quant_config=quant_config):
        for old_prefix, new_prefix in checkpoint_prefix_rewrites:
            if weight_name.startswith(old_prefix):
                weight_name = f"{new_prefix}{weight_name[len(old_prefix):]}"
                break
        matched = False
        for k in packed_modules_mapping:
            if k in weight_name:
                v, shard_id = packed_modules_mapping[k]
                mapped_name = weight_name.replace(k, v)
                if _load_into_named_tensor(model, mapped_name, loaded_weight, shard_id=shard_id):
                    loaded_param_names.add(mapped_name)
                else:
                    skipped_weight_names.append(weight_name)
                matched = True
                break
        if matched:
            continue

        if _load_into_named_tensor(model, weight_name, loaded_weight, shard_id=None):
            loaded_param_names.add(weight_name)
            continue

        param = _resolve_param(model, weight_name)
        if param is not None:
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded_param_names.add(weight_name)
            continue

        buf = _resolve_buffer(model, weight_name)
        if buf is not None:
            buf.data.copy_(loaded_weight.to(device=buf.device, dtype=buf.dtype))
            loaded_param_names.add(weight_name)
            continue

        if not _is_aux_quant_tensor(weight_name):
            skipped_weight_names.append(weight_name)

    for module in model.modules():
        quant_method = getattr(module, "quant_method", None)
        if quant_method is not None:
            quant_method.post_load(module)

    if skipped_weight_names:
        preview = ", ".join(skipped_weight_names[:8])
        if len(skipped_weight_names) > 8:
            preview += ", ..."
        print(f"[loader] skipped {len(skipped_weight_names)} checkpoint tensors: {preview}")
