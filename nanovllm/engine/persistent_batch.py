from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from nanovllm.engine.sequence import Sequence


def _get_torch():
    import torch

    return torch


@dataclass
class RequestSlotState:
    slot_id: int
    seq_id: int | None = None
    token_ids: list[int] = field(default_factory=list)
    num_tokens: int = 0
    num_prompt_tokens: int = 0
    num_processed_tokens: int = 0
    num_tokens_to_process: int | None = None
    last_token: int = 0
    temperature: float = 1.0
    block_table: list[int] = field(default_factory=list)
    draft_block_table: list[int] = field(default_factory=list)
    draft_num_processed_tokens: int = 0
    draft_num_tokens_to_process: int = 0

    def clear(self) -> None:
        self.seq_id = None
        self.token_ids.clear()
        self.num_tokens = 0
        self.num_prompt_tokens = 0
        self.num_processed_tokens = 0
        self.num_tokens_to_process = None
        self.last_token = 0
        self.temperature = 1.0
        self.block_table.clear()
        self.draft_block_table.clear()
        self.draft_num_processed_tokens = 0
        self.draft_num_tokens_to_process = 0


@dataclass
class PreparedPrefillInputs:
    input_ids: list[int]
    positions: list[int]
    cu_seqlens_q: list[int]
    cu_seqlens_k: list[int]
    max_seqlen_q: int
    max_seqlen_k: int
    slot_mapping: list[int]
    block_tables: Any | None


@dataclass
class PreparedDecodeInputs:
    input_ids: list[int]
    positions: list[int]
    slot_mapping: list[int]
    context_lens: list[int]
    block_tables: Any


class PersistentBatchV2:
    """
    MRV2-lite request state store.

    It keeps a stable slot per active sequence and separates:
    - persistent per-request state (`RequestSlotState`)
    - ephemeral per-step batch views (`Prepared*Inputs`)
    """

    def __init__(self, max_num_reqs: int, max_model_len: int, block_size: int):
        self.max_num_reqs = max_num_reqs
        self.max_model_len = max_model_len
        self.block_size = block_size
        self.max_num_blocks = (max_model_len + block_size - 1) // block_size
        self.slots = [RequestSlotState(slot_id=i) for i in range(max_num_reqs)]
        self.free_slots: deque[int] = deque(range(max_num_reqs))
        self.seq_to_slot: dict[int, int] = {}
        self._device = None
        self._block_table_buffer = None
        self._draft_block_table_buffer = None
        self.reset_perf_stats()

    def get_slot_id(self, seq_id: int) -> int | None:
        return self.seq_to_slot.get(seq_id)

    def reset(self) -> None:
        self.seq_to_slot.clear()
        self.free_slots = deque(range(self.max_num_reqs))
        for slot in self.slots:
            slot.clear()
        if self._block_table_buffer is not None:
            self._block_table_buffer.fill_(-1)
        if self._draft_block_table_buffer is not None:
            self._draft_block_table_buffer.fill_(-1)

    def reset_perf_stats(self) -> None:
        self._perf_stats = {
            "persistent_upsert_s": 0.0,
            "persistent_upsert_calls": 0,
        }

    def get_perf_stats(self) -> dict[str, float | int]:
        return dict(self._perf_stats)

    def _record_perf(self, name: str, elapsed_s: float) -> None:
        self._perf_stats[f"{name}_s"] += elapsed_s
        self._perf_stats[f"{name}_calls"] += 1

    def sync_sequences(self, seqs: list[Sequence]) -> list[RequestSlotState]:
        return [self.upsert(seq) for seq in seqs]

    def enable_gpu_block_tables(self, device: str = "cuda") -> None:
        torch = _get_torch()
        device_obj = torch.device(device)
        if (
            self._block_table_buffer is not None
            and self._draft_block_table_buffer is not None
            and self._device == device_obj
        ):
            return

        self._device = device_obj
        shape = (self.max_num_reqs, self.max_num_blocks)
        self._block_table_buffer = torch.full(
            shape,
            -1,
            dtype=torch.int32,
            device=device_obj,
        )
        self._draft_block_table_buffer = torch.full(
            shape,
            -1,
            dtype=torch.int32,
            device=device_obj,
        )
        for slot in self.slots:
            self._sync_device_rows(slot)

    def upsert(self, seq: Sequence) -> RequestSlotState:
        t0 = perf_counter()
        try:
            slot_id = self.seq_to_slot.get(seq.seq_id)
            if slot_id is None:
                if not self.free_slots:
                    raise RuntimeError(
                        "PersistentBatchV2 has no free request slots. "
                        "Increase max_num_seqs or release finished requests sooner."
                    )
                slot_id = self.free_slots.popleft()
                self.seq_to_slot[seq.seq_id] = slot_id

            slot = self.slots[slot_id]
            self._validate_block_table_len(seq.block_table, "block_table")
            self._validate_block_table_len(seq.draft_block_table, "draft_block_table")
            slot.seq_id = seq.seq_id
            slot.token_ids = self._materialize_token_ids(slot, seq)
            slot.num_tokens = seq.num_tokens
            slot.num_prompt_tokens = seq.num_prompt_tokens
            slot.num_processed_tokens = seq.num_processed_tokens
            slot.num_tokens_to_process = seq.num_tokens_to_process
            slot.last_token = seq.last_token
            slot.temperature = seq.temperature
            slot.block_table = list(seq.block_table)
            slot.draft_block_table = list(seq.draft_block_table)
            slot.draft_num_processed_tokens = seq.draft_num_processed_tokens
            slot.draft_num_tokens_to_process = seq.draft_num_tokens_to_process
            self._sync_device_rows(slot)
            return slot
        finally:
            self._record_perf("persistent_upsert", perf_counter() - t0)

    def release(self, seq_id: int) -> None:
        slot_id = self.seq_to_slot.pop(seq_id, None)
        if slot_id is None:
            return
        self.slots[slot_id].clear()
        self._clear_device_rows(slot_id)
        self.free_slots.append(slot_id)

    def release_finished(self, seqs: list[Sequence]) -> None:
        for seq in seqs:
            if seq.is_finished:
                self.release(seq.seq_id)

    def prepare_block_tables(self, seqs: list[Sequence]) -> list[list[int]]:
        states = self.sync_sequences(seqs)
        return self._gather_block_rows(states, use_draft=bool(seqs and seqs[0].is_draft))

    def prepare_prefill(self, seqs: list[Sequence]) -> PreparedPrefillInputs:
        states = self.sync_sequences(seqs)
        input_ids: list[int] = []
        positions: list[int] = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping: list[int] = []
        use_draft = bool(seqs and seqs[0].is_draft)

        for seq, state in zip(seqs, states):
            if use_draft:
                num_tokens_to_process = state.draft_num_tokens_to_process
                num_processed_tokens = state.draft_num_processed_tokens
                block_table = state.draft_block_table
            else:
                num_tokens_to_process = state.num_tokens_to_process
                num_processed_tokens = state.num_processed_tokens
                block_table = state.block_table

            if num_tokens_to_process is not None:
                start = num_processed_tokens
                end = num_processed_tokens + num_tokens_to_process
                input_ids.extend(self._read_tokens(state, seq, start, end))
                positions.extend(range(start, end))
                seqlen_q = num_tokens_to_process
                seqlen_k = num_processed_tokens + num_tokens_to_process
                for pos in range(start, end):
                    block_idx = pos // self.block_size
                    offset_in_block = pos % self.block_size
                    if block_idx < len(block_table):
                        slot_mapping.append(
                            block_table[block_idx] * self.block_size + offset_in_block
                        )
            else:
                start = seq.num_cached_tokens
                end = state.num_tokens
                input_ids.extend(self._read_tokens(state, seq, start, end))
                positions.extend(range(start, end))
                seqlen_q = end - start
                seqlen_k = end
                for pos in range(start, end):
                    block_idx = pos // self.block_size
                    offset_in_block = pos % self.block_size
                    if block_idx < len(block_table):
                        slot_mapping.append(
                            block_table[block_idx] * self.block_size + offset_in_block
                        )

            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(max_seqlen_q, seqlen_q)
            max_seqlen_k = max(max_seqlen_k, seqlen_k)

        block_tables = None
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:
            block_tables = self._gather_block_rows(states, use_draft=use_draft)

        return PreparedPrefillInputs(
            input_ids=input_ids,
            positions=positions,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
        )

    def prepare_decode(self, seqs: list[Sequence]) -> PreparedDecodeInputs:
        states = self.sync_sequences(seqs)
        use_draft = bool(seqs and seqs[0].is_draft)
        input_ids: list[int] = []
        positions: list[int] = []
        slot_mapping: list[int] = []
        context_lens: list[int] = []

        for state in states:
            block_table = state.draft_block_table if use_draft else state.block_table
            input_ids.append(state.last_token)
            positions.append(state.num_tokens - 1)
            context_lens.append(state.num_tokens)
            last_block_tokens = state.num_tokens - (len(block_table) - 1) * self.block_size
            slot_mapping.append(
                block_table[-1] * self.block_size + last_block_tokens - 1
            )

        return PreparedDecodeInputs(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=self._gather_block_rows(states, use_draft=use_draft),
        )

    def prepare_verify_decode(
        self,
        seqs: list[Sequence],
        num_speculative_tokens: int,
    ) -> PreparedDecodeInputs:
        states = self.sync_sequences(seqs)
        input_ids: list[int] = []
        positions: list[int] = []
        slot_mapping: list[int] = []
        context_lens: list[int] = []

        for seq, state in zip(seqs, states):
            start_idx = max(0, state.num_tokens - num_speculative_tokens - 1)
            end_idx = state.num_tokens - 1
            input_ids.extend(self._read_tokens(state, seq, start_idx, end_idx + 1))
            positions.extend(range(start_idx, end_idx + 1))
            context_lens.append(state.num_tokens)
            for pos in range(start_idx, end_idx + 1):
                block_idx = pos // self.block_size
                offset_in_block = pos % self.block_size
                if block_idx < len(state.block_table):
                    slot_mapping.append(
                        state.block_table[block_idx] * self.block_size + offset_in_block
                    )

        return PreparedDecodeInputs(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=self._gather_block_rows(states, use_draft=False),
        )

    def _gather_block_rows(
        self,
        states: list[RequestSlotState],
        *,
        use_draft: bool,
    ) -> Any:
        if self._block_table_buffer is not None and self._draft_block_table_buffer is not None:
            return self._gather_device_block_rows(states, use_draft=use_draft)
        tables = [state.draft_block_table if use_draft else state.block_table for state in states]
        max_len = max((len(table) for table in tables), default=0)
        if max_len == 0:
            return [[] for _ in tables]
        return [table + [-1] * (max_len - len(table)) for table in tables]

    def _gather_device_block_rows(
        self,
        states: list[RequestSlotState],
        *,
        use_draft: bool,
    ):
        torch = _get_torch()
        buffer = self._draft_block_table_buffer if use_draft else self._block_table_buffer
        if buffer is None:
            raise RuntimeError("GPU block table buffers are not initialized.")
        max_len = max(
            (
                len(state.draft_block_table if use_draft else state.block_table)
                for state in states
            ),
            default=0,
        )
        if not states:
            return buffer[:0, :0]
        slot_ids = torch.tensor(
            [state.slot_id for state in states],
            dtype=torch.int64,
            device=buffer.device,
        )
        rows = buffer.index_select(0, slot_ids)
        return rows[:, :max_len] if max_len > 0 else rows[:, :0]

    def _sync_device_rows(self, slot: RequestSlotState) -> None:
        if self._block_table_buffer is None or self._draft_block_table_buffer is None:
            return
        self._write_device_row(slot.slot_id, slot.block_table, use_draft=False)
        self._write_device_row(slot.slot_id, slot.draft_block_table, use_draft=True)

    def _clear_device_rows(self, slot_id: int) -> None:
        if self._block_table_buffer is not None:
            self._block_table_buffer[slot_id].fill_(-1)
        if self._draft_block_table_buffer is not None:
            self._draft_block_table_buffer[slot_id].fill_(-1)

    def _write_device_row(
        self,
        slot_id: int,
        block_table: list[int],
        *,
        use_draft: bool,
    ) -> None:
        torch = _get_torch()
        buffer = self._draft_block_table_buffer if use_draft else self._block_table_buffer
        if buffer is None:
            return
        buffer[slot_id].fill_(-1)
        if not block_table:
            return
        row = torch.tensor(
            block_table[: self.max_num_blocks],
            dtype=torch.int32,
            device=buffer.device,
        )
        buffer[slot_id, : row.numel()] = row

    def _validate_block_table_len(self, block_table: list[int], field_name: str) -> None:
        if len(block_table) > self.max_num_blocks:
            raise RuntimeError(
                f"{field_name} length {len(block_table)} exceeds max_num_blocks "
                f"{self.max_num_blocks}."
            )

    def _read_tokens(
        self,
        state: RequestSlotState,
        seq: Sequence,
        start: int,
        end: int,
    ) -> list[int]:
        if end <= start:
            return []
        if len(state.token_ids) >= end:
            return list(state.token_ids[start:end])
        if len(seq.token_ids) >= end:
            return list(seq.token_ids[start:end])

        result = [0] * (end - start)
        if end == state.num_tokens and result:
            result[-1] = seq.last_token
        return result

    def _materialize_token_ids(
        self,
        slot: RequestSlotState,
        seq: Sequence,
    ) -> list[int]:
        if len(seq.token_ids) == seq.num_tokens:
            return list(seq.token_ids)

        if slot.seq_id == seq.seq_id and len(slot.token_ids) >= max(seq.num_tokens - 1, 0):
            token_ids = list(slot.token_ids[: max(seq.num_tokens - 1, 0)])
        else:
            token_ids = [0] * max(seq.num_tokens - 1, 0)
        if seq.num_tokens > 0:
            token_ids.append(seq.last_token)
        return token_ids
