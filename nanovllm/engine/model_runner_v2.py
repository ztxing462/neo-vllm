from __future__ import annotations

import torch

from nanovllm.engine.model_runner_v1 import ModelRunner as ModelRunnerV1
from nanovllm.engine.persistent_batch import PersistentBatchV2
from nanovllm.engine.sequence import Sequence
from nanovllm.utils.context import reset_context, set_context


class ModelRunnerV2(ModelRunnerV1):
    """
    A lightweight MRV2-inspired runner.

    Compared with v1, it introduces:
    - stable per-request slots (`PersistentBatchV2`)
    - separation between persistent request state and per-step batch views
    - centralized batch preparation helpers for prefill/decode/verify
    """

    def __init__(self, config, rank: int, event):
        self.model_runner_version = "v2"
        self.persistent_batch = PersistentBatchV2(
            max_num_reqs=config.max_num_seqs,
            max_model_len=config.max_model_len,
            block_size=config.kvcache_block_size,
        )
        super().__init__(config, rank, event)
        self.persistent_batch.reset()

    def _ensure_gpu_block_tables(self) -> None:
        self.persistent_batch.enable_gpu_block_tables("cuda")

    def _to_cuda_tensor(self, values, *, dtype: torch.dtype):
        if isinstance(values, torch.Tensor):
            if values.device.type == "cuda" and values.dtype == dtype:
                return values
            if values.device.type == "cuda":
                return values.to(dtype=dtype)
            return values.to(device="cuda", dtype=dtype, non_blocking=True)
        return torch.tensor(values, dtype=dtype, pin_memory=True).cuda(non_blocking=True)

    def release_finished_state_slots(self, seqs: list[Sequence]):
        super().release_finished_state_slots(seqs)
        self.persistent_batch.release_finished(seqs)

    def prepare_block_tables(self, seqs: list[Sequence]):
        self._ensure_gpu_block_tables()
        block_tables = self.persistent_batch.prepare_block_tables(seqs)
        return self._to_cuda_tensor(block_tables, dtype=torch.int32)

    def prepare_prefill(self, seqs: list[Sequence]):
        self._ensure_gpu_block_tables()
        prepared = self.persistent_batch.prepare_prefill(seqs)

        input_ids = self._to_cuda_tensor(prepared.input_ids, dtype=torch.int64)
        positions = self._to_cuda_tensor(prepared.positions, dtype=torch.int64)
        cu_seqlens_q = self._to_cuda_tensor(prepared.cu_seqlens_q, dtype=torch.int32)
        cu_seqlens_k = self._to_cuda_tensor(prepared.cu_seqlens_k, dtype=torch.int32)
        slot_mapping = self._to_cuda_tensor(prepared.slot_mapping, dtype=torch.int32)
        block_tables = None
        if prepared.block_tables is not None:
            block_tables = self._to_cuda_tensor(prepared.block_tables, dtype=torch.int32)

        sequence_state_slots = self.get_sequence_state_slots(seqs)
        set_context(
            False,
            self.num_speculative_tokens,
            True,
            cu_seqlens_q,
            cu_seqlens_k,
            prepared.max_seqlen_q,
            prepared.max_seqlen_k,
            slot_mapping,
            None,
            block_tables,
            sequence_state_slots,
        )
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence], is_draft: bool = False):
        del is_draft
        self._ensure_gpu_block_tables()
        prepared = self.persistent_batch.prepare_decode(seqs)

        input_ids = self._to_cuda_tensor(prepared.input_ids, dtype=torch.int64)
        positions = self._to_cuda_tensor(prepared.positions, dtype=torch.int64)
        slot_mapping = self._to_cuda_tensor(prepared.slot_mapping, dtype=torch.int32)
        context_lens = self._to_cuda_tensor(prepared.context_lens, dtype=torch.int32)
        block_tables = self._to_cuda_tensor(prepared.block_tables, dtype=torch.int32)

        sequence_state_slots = self.get_sequence_state_slots(seqs)
        set_context(
            False,
            self.num_speculative_tokens,
            False,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            sequence_state_slots=sequence_state_slots,
        )
        return input_ids, positions

    def prepare_verify_decode(self, seqs: list[Sequence]):
        self._ensure_gpu_block_tables()
        prepared = self.persistent_batch.prepare_verify_decode(
            seqs, self.num_speculative_tokens
        )

        input_ids = self._to_cuda_tensor(prepared.input_ids, dtype=torch.int64)
        positions = self._to_cuda_tensor(prepared.positions, dtype=torch.int64)
        slot_mapping = self._to_cuda_tensor(prepared.slot_mapping, dtype=torch.int32)
        context_lens = self._to_cuda_tensor(prepared.context_lens, dtype=torch.int32)
        block_tables = self._to_cuda_tensor(prepared.block_tables, dtype=torch.int32)

        sequence_state_slots = self.get_sequence_state_slots(seqs)
        set_context(
            True,
            self.num_speculative_tokens,
            False,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            sequence_state_slots=sequence_state_slots,
        )
        return input_ids, positions

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        if not is_prefill and self.speculative_decoding and self.rank == 0:
            return self.run_speculative_decode(seqs, temperatures)

        input_ids, positions = (
            self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        )
        logits = self.run_model(input_ids, positions, is_prefill)
        if logits is not None:
            self.vocab_size = logits.size(-1)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids
