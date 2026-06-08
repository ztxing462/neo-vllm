from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
import re
from typing import Any


def _normalize_identifier(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _iter_architectures(config: Any):
    architectures = getattr(config, "architectures", None) or []
    for architecture in architectures:
        if architecture:
            yield architecture


@dataclass(frozen=True)
class ModelSpec:
    canonical_name: str
    backend: str
    model_class_path: str | None = None
    config_path: tuple[str, ...] = field(default_factory=tuple)
    aliases: tuple[str, ...] = field(default_factory=tuple)

    def iter_identifiers(self):
        yield self.canonical_name
        for alias in self.aliases:
            yield alias

    def get_model_config(self, hf_config: Any) -> Any:
        config = hf_config
        for attr in self.config_path:
            nested = getattr(config, attr, None)
            if nested is None:
                break
            config = nested
        return config

    def load_model_class(self):
        if self.model_class_path is None:
            raise ValueError(f"Model {self.canonical_name} does not provide a nano-vllm model class.")
        module_name, class_name = self.model_class_path.rsplit(".", 1)
        module = import_module(module_name)
        return getattr(module, class_name)


class ModelRegistry:

    def __init__(self):
        self._specs: dict[str, ModelSpec] = {}
        self._aliases: dict[str, str] = {}
        self._register_default_models()

    def _register_default_models(self):
        self.register(
            ModelSpec(
                canonical_name="qwen3",
                backend="nano_vllm",
                model_class_path="nanovllm.models.qwen3.Qwen3ForCausalLM",
                aliases=(
                    "Qwen3ForCausalLM",
                    "Qwen3",
                    "qwen3",
                ),
            )
        )
        self.register(
            ModelSpec(
                canonical_name="qwen3_5",
                backend="nano_vllm",
                model_class_path="nanovllm.models.qwen3_5.Qwen3_5ForCausalLM",
                config_path=("text_config",),
                aliases=(
                    "Qwen3_5ForConditionalGeneration",
                    "Qwen3_5ForCausalLM",
                    "Qwen3.5",
                    "Qwen3_5",
                    "qwen3_5",
                    "qwen3_5_text",
                ),
            )
        )

    def register(self, spec: ModelSpec):
        self._specs[spec.canonical_name] = spec
        for identifier in spec.iter_identifiers():
            self._aliases[_normalize_identifier(identifier)] = spec.canonical_name

    def _candidate_identifiers(self, hf_config: Any):
        seen: set[str] = set()

        def _push(value: str | None):
            if not value:
                return
            normalized = _normalize_identifier(value)
            if normalized and normalized not in seen:
                seen.add(normalized)
                yield value

        for value in _iter_architectures(hf_config):
            yield from _push(value)
        yield from _push(getattr(hf_config, "model_type", None))
        yield from _push(hf_config.__class__.__name__)

        text_config = getattr(hf_config, "text_config", None)
        if text_config is not None:
            for value in _iter_architectures(text_config):
                yield from _push(value)
            yield from _push(getattr(text_config, "model_type", None))
            yield from _push(text_config.__class__.__name__)

    def resolve(self, hf_config: Any) -> ModelSpec:
        for candidate in self._candidate_identifiers(hf_config):
            canonical_name = self._aliases.get(_normalize_identifier(candidate))
            if canonical_name is not None:
                return self._specs[canonical_name]

        architectures = list(_iter_architectures(hf_config))
        text_config = getattr(hf_config, "text_config", None)
        text_architectures = list(_iter_architectures(text_config)) if text_config is not None else []
        raise ValueError(
            "Unsupported model configuration. "
            f"architectures={architectures}, "
            f"model_type={getattr(hf_config, 'model_type', None)}, "
            f"text_architectures={text_architectures}, "
            f"text_model_type={getattr(text_config, 'model_type', None) if text_config is not None else None}. "
            f"Supported models: {sorted(self._specs)}"
        )

    def list_supported_models(self) -> dict[str, ModelSpec]:
        return self._specs.copy()


model_registry = ModelRegistry()


def resolve_model_spec(hf_config: Any) -> ModelSpec:
    return model_registry.resolve(hf_config)


def list_supported_models() -> dict[str, ModelSpec]:
    return model_registry.list_supported_models()
