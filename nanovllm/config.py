import os
from dataclasses import dataclass, field
from typing import Any
from transformers import AutoConfig

from nanovllm.model_registry import ModelSpec, resolve_model_spec


@dataclass
class Config:
    model: str
    model_runner_version: str = "v1"
    max_num_batched_tokens: int = 16384  # 4096 * 4
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    data_parallel_size: int = 1
    gpu_ids: list[int] | None = None
    base_dist_port: int = 2333
    dist_init_method: str | None = None
    device_ids: list[int] | None = None
    shm_name: str = "nanovllm"
    replica_id: int = 0
    enforce_eager: bool = False
    quantization: str | None = None
    backend: str | None = None
    hf_config: AutoConfig | None = None
    model_config: Any | None = None
    model_spec: ModelSpec | None = None
    hf_quant_config: dict | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    enable_chunked_prefill: bool = True
    max_num_partial_prefills: int = 1
    speculative_model: str | None = None
    num_speculative_tokens: int = 0
    num_draft_kvcache_blocks: int = 0

    def __post_init__(self):
        assert os.path.isdir(self.model)
        self.model_runner_version = str(self.model_runner_version).lower()
        if self.model_runner_version not in {"v1", "v2"}:
            raise ValueError(
                f"Unsupported model_runner_version={self.model_runner_version!r}. "
                "Expected one of {'v1', 'v2'}."
            )
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        assert self.data_parallel_size >= 1
        self.hf_config = AutoConfig.from_pretrained(self.model, trust_remote_code=True)
        self.model_spec = resolve_model_spec(self.hf_config)
        if self.backend is None:
            self.backend = self.model_spec.backend
        elif self.backend != self.model_spec.backend:
            raise ValueError(
                f"Model {self.model_spec.canonical_name} uses backend={self.model_spec.backend}, "
                f"but got backend={self.backend}."
            )
        self.model_config = self.model_spec.get_model_config(self.hf_config)
        self.hf_quant_config = (
            getattr(self.hf_config, "quantization_config", None)
            or getattr(self.hf_config, "compression_config", None)
        )
        if self.quantization is None and isinstance(self.hf_quant_config, dict):
            quant_method = str(self.hf_quant_config.get("quant_method") or "").lower()
            if quant_method == "awq":
                self.quantization = "awq"
            elif quant_method == "fp8":
                self.quantization = "fp8"
            elif quant_method == "compressed-tensors":
                self.quantization = "compressed-tensors"
        max_position_embeddings = getattr(self.model_config, "max_position_embeddings", None)
        if max_position_embeddings is None:
            max_position_embeddings = getattr(self.hf_config, "max_position_embeddings", None)
        if max_position_embeddings is not None:
            self.max_model_len = min(self.max_model_len, max_position_embeddings)
        assert self.max_num_batched_tokens >= self.max_model_len

        total_workers = self.data_parallel_size * self.tensor_parallel_size
        if self.gpu_ids is None:
            self.gpu_ids = list(range(total_workers))
        else:
            self.gpu_ids = [int(x) for x in self.gpu_ids]
        assert len(self.gpu_ids) == total_workers, (
            f"gpu_ids count ({len(self.gpu_ids)}) must equal "
            f"data_parallel_size * tensor_parallel_size ({total_workers})"
        )

        if self.device_ids is None:
            start = self.replica_id * self.tensor_parallel_size
            end = start + self.tensor_parallel_size
            self.device_ids = list(self.gpu_ids[start:end])
        else:
            self.device_ids = [int(x) for x in self.device_ids]
        assert len(self.device_ids) == self.tensor_parallel_size

        if self.dist_init_method is None:
            self.dist_init_method = f"tcp://127.0.0.1:{self.base_dist_port + self.replica_id}"
        if self.shm_name == "nanovllm" and self.data_parallel_size > 1:
            self.shm_name = f"nanovllm_replica_{self.replica_id}"
