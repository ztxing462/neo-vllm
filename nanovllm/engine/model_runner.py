from __future__ import annotations

from typing import Any


def normalize_model_runner_version(config_or_version: Any) -> str:
    version = getattr(config_or_version, "model_runner_version", config_or_version)
    version = "v1" if version is None else str(version).lower()
    if version not in {"v1", "v2"}:
        raise ValueError(
            f"Unsupported model runner version {version!r}. Expected 'v1' or 'v2'."
        )
    return version


def get_model_runner_class_name(config_or_version: Any) -> str:
    version = normalize_model_runner_version(config_or_version)
    return "ModelRunner" if version == "v1" else "ModelRunnerV2"


def get_model_runner_class(config_or_version):
    version = normalize_model_runner_version(config_or_version)
    if version == "v1":
        from nanovllm.engine.model_runner_v1 import ModelRunner as ModelRunnerV1

        return ModelRunnerV1
    from nanovllm.engine.model_runner_v2 import ModelRunnerV2

    return ModelRunnerV2


class ModelRunner:
    """Backward-compatible default import path for the legacy runner."""

    def __new__(cls, *args, **kwargs):
        runner_cls = get_model_runner_class("v1")
        return runner_cls(*args, **kwargs)


def __getattr__(name: str):
    if name == "ModelRunnerV1":
        return get_model_runner_class("v1")
    if name == "ModelRunnerV2":
        return get_model_runner_class("v2")
    raise AttributeError(name)

__all__ = [
    "ModelRunner",
    "normalize_model_runner_version",
    "get_model_runner_class_name",
    "get_model_runner_class",
]
