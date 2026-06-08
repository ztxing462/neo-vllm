from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


@dataclass(slots=True)
class ScheduledBatch:
    seqs: list[Sequence]
    is_prefill: bool


if TYPE_CHECKING:
    from nanovllm.config import Config


class Scheduler:

    def __init__(self, config: "Config"):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.max_num_partial_prefills = max(1, getattr(config, "max_num_partial_prefills", 1))
        self.eos = config.eos
        self.enable_chunked_prefill = config.enable_chunked_prefill
        self.speculative_decoding = config.speculative_model is not None and config.num_speculative_tokens > 0
        self.num_speculative_tokens = config.num_speculative_tokens
        self.block_manager = BlockManager(
            config.num_kvcache_blocks,
            config.kvcache_block_size,
            num_draft_blocks=config.num_draft_kvcache_blocks,
            speculative_decoding=self.speculative_decoding,
            num_speculative_tokens=self.num_speculative_tokens,
        )
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        """Compatibility wrapper for legacy callers that expect a single batch."""
        batches = self.schedule_batches()
        assert batches
        batch = batches[0]
        return batch.seqs, batch.is_prefill

    def schedule_batches(self) -> list[ScheduledBatch]:
        if self.enable_chunked_prefill:
            return self._decode_first_unified_schedule()
        seqs, is_prefill = self._default_schedule()
        return [ScheduledBatch(seqs=seqs, is_prefill=is_prefill)]

    def _needs_prefill(self, seq: Sequence) -> bool:
        return seq.num_processed_tokens < seq.num_prompt_tokens

    def _sync_cached_prefix(self, seq: Sequence):
        self.block_manager.materialize_cached_prefix(seq)
        if seq.num_processed_tokens < seq.num_cached_tokens:
            seq.num_processed_tokens = seq.num_cached_tokens

    def _decode_context_tokens(self, seq: Sequence) -> int:

        return max(seq.num_processed_tokens, len(seq) - 1)

    def _ensure_decode_context(self, seq: Sequence) -> bool:
        self._sync_cached_prefix(seq)
        target_tokens = self._decode_context_tokens(seq)
        if not self.block_manager.can_restore_tokens(seq, target_tokens):
            return False
        self.block_manager.restore_tokens(seq, target_tokens)
        return True

    def _raise_no_progress(self) -> None:
        raise RuntimeError(
            "Scheduler could not make progress with unfinished requests. "
            f"running={len(self.running)}, waiting={len(self.waiting)}, "
            f"free_kv_blocks={len(self.block_manager.free_block_ids)}, "
            f"max_num_seqs={self.max_num_seqs}, "
            f"max_num_batched_tokens={self.max_num_batched_tokens}. "
            "This usually means the current request mix does not fit into KV cache capacity. "
            "Try lowering batch size or token lengths, or increase available KV cache."
        )

    def _default_schedule(self) -> tuple[list[Sequence], bool]:
        # prefill first, then decode.
        scheduled_seqs: list[Sequence] = []
        num_seqs = 0
        num_batched_tokens = 0
        while self.waiting and num_seqs < self.max_num_seqs:
            seq = self.waiting[0]
            self._sync_cached_prefix(seq)
            prefill_tokens = seq.num_prompt_tokens - seq.num_processed_tokens
            if prefill_tokens <= 0:
                self.waiting.popleft()
                self.running.append(seq)
                continue
            if (
                num_batched_tokens + prefill_tokens > self.max_num_batched_tokens
                or not self.block_manager.can_allocate_prefill(seq, prefill_tokens)
            ):
                break
            num_seqs += 1
            self.block_manager.allocate_prefill(seq, prefill_tokens)
            num_batched_tokens += prefill_tokens
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            self.running.append(seq)
            scheduled_seqs.append(seq)
            seq.num_tokens_to_process = prefill_tokens
        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and num_seqs < self.max_num_seqs:
            seq = self.running.popleft()
            while not (self._ensure_decode_context(seq) and self.block_manager.can_append(seq)):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    seq = None
                    break
            if seq is None:
                continue
            else:
                num_seqs += 1
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        if not scheduled_seqs:
            self._raise_no_progress()
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def _decode_first_unified_schedule(self) -> list[ScheduledBatch]:
        token_budget = self.max_num_batched_tokens
        batches: list[ScheduledBatch] = []
        partial_prefills = 0

        current_running = deque(self.running)
        self.running.clear()

        scheduled_decode: list[Sequence] = []
        deferred_prefills: deque[Sequence] = deque()
        while current_running and token_budget > 0:
            seq = current_running.popleft()
            self._sync_cached_prefix(seq)
            if self._needs_prefill(seq):
                deferred_prefills.append(seq)
                continue

            while not (self._ensure_decode_context(seq) and self.block_manager.can_append(seq)):
                victim = None
                if current_running:
                    victim = current_running.pop()
                elif deferred_prefills:
                    victim = deferred_prefills.pop()
                if victim is None:
                    self.preempt(seq)
                    seq = None
                    break
                self.preempt(victim)
            if seq is None:
                continue

            self.block_manager.may_append(seq)
            scheduled_decode.append(seq)
            token_budget -= 1

        pending_running = deque()
        pending_running.extend(deferred_prefills)
        pending_running.extend(current_running)

        scheduled_prefill_running: list[Sequence] = []
        remaining_running = deque()
        while pending_running:
            seq = pending_running.popleft()
            self._sync_cached_prefix(seq)
            if not self._needs_prefill(seq):
                remaining_running.append(seq)
                continue
            if token_budget <= 0:
                remaining_running.append(seq)
                remaining_running.extend(pending_running)
                break

            prompt_tokens_left = seq.num_prompt_tokens - seq.num_processed_tokens
            chunk_size = min(
                prompt_tokens_left,
                token_budget,
                self.block_manager.max_prefill_chunk_tokens(seq),
            )
            if chunk_size <= 0:
                remaining_running.append(seq)
                remaining_running.extend(pending_running)
                break
            if not self.block_manager.can_allocate_prefill(seq, chunk_size):
                remaining_running.append(seq)
                remaining_running.extend(pending_running)
                break

            self.block_manager.allocate_prefill(seq, chunk_size)
            seq.status = SequenceStatus.RUNNING
            seq.num_tokens_to_process = chunk_size
            scheduled_prefill_running.append(seq)
            token_budget -= chunk_size
            if chunk_size < prompt_tokens_left:
                partial_prefills += 1
                if partial_prefills >= self.max_num_partial_prefills:
                    remaining_running.extend(pending_running)
                    break

        scheduled_prefill_waiting: list[Sequence] = []
        temp_waiting = deque()
        active_running = (
            len(scheduled_decode)
            + len(scheduled_prefill_running)
            + len(remaining_running)
        )
        while self.waiting and token_budget > 0 and active_running < self.max_num_seqs:
            seq = self.waiting.popleft()
            self._sync_cached_prefix(seq)
            prompt_tokens_left = seq.num_prompt_tokens - seq.num_processed_tokens
            if prompt_tokens_left <= 0:
                if self._ensure_decode_context(seq) and self.block_manager.can_append(seq):
                    self.block_manager.may_append(seq)
                    seq.status = SequenceStatus.RUNNING
                    scheduled_decode.append(seq)
                    token_budget -= 1
                    active_running += 1
                else:
                    if seq.block_table:
                        self.block_manager.deallocate(seq)
                    seq.status = SequenceStatus.WAITING
                    temp_waiting.append(seq)
                continue

            if (not seq.block_table) and (not self.block_manager.can_allocate(seq)):
                temp_waiting.append(seq)
                continue

            chunk_size = min(
                prompt_tokens_left,
                token_budget,
                self.block_manager.max_prefill_chunk_tokens(seq),
            )
            if chunk_size <= 0:
                temp_waiting.appendleft(seq)
                break
            if not self.block_manager.can_allocate_prefill(seq, chunk_size):
                temp_waiting.appendleft(seq)
                break

            self.block_manager.allocate_prefill(seq, chunk_size)
            seq.status = SequenceStatus.RUNNING
            seq.num_tokens_to_process = chunk_size
            scheduled_prefill_waiting.append(seq)
            token_budget -= chunk_size
            active_running += 1
            if chunk_size < prompt_tokens_left:
                partial_prefills += 1
                if partial_prefills >= self.max_num_partial_prefills:
                    break

        if temp_waiting:
            self.waiting.extendleft(reversed(temp_waiting))

        self.running.extend(scheduled_decode)
        self.running.extend(scheduled_prefill_running)
        self.running.extend(remaining_running)
        self.running.extend(scheduled_prefill_waiting)

        if scheduled_decode:
            batches.append(ScheduledBatch(seqs=scheduled_decode, is_prefill=False))

        prefill_seqs = scheduled_prefill_running + scheduled_prefill_waiting
        if prefill_seqs:
            batches.append(ScheduledBatch(seqs=prefill_seqs, is_prefill=True))

        if not batches:
            self._raise_no_progress()
        return batches

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.num_tokens_to_process = None
        seq.is_speculative = False
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[bool]:
        def reach_end(seq: Sequence):
            return (not seq.ignore_eos and seq.last_token == self.eos) or seq.num_completion_tokens == seq.max_tokens

        for seq, token_id in zip(seqs, token_ids):
            if seq.is_speculative:  # Speculative decoding
                accepted_count = len(seq.pending_accepted_tokens)
                if accepted_count > 0:
                    end_index = -1
                    for i, t in enumerate(seq.pending_accepted_tokens):
                        if (not seq.ignore_eos and t == self.eos) or (seq.num_completion_tokens - self.num_speculative_tokens + i + 1 == seq.max_tokens):
                            end_index = i
                            break
                    if end_index != -1:
                        to_pop = self.num_speculative_tokens - (end_index + 1)
                        if to_pop > 0:
                            seq.pop_last_n_tokens(to_pop)
                        seq.pending_accepted_tokens.clear()
                        seq.num_tokens_to_process = None
                        seq.is_speculative = False
                        seq.status = SequenceStatus.FINISHED
                        self.block_manager.deallocate(seq)
                        if seq in self.running:
                            self.running.remove(seq)
                        continue

                seq.num_processed_tokens += 1 + accepted_count
                seq.num_tokens_to_process = None
                seq.is_speculative = False
                if accepted_count < self.num_speculative_tokens:
                    to_pop = self.num_speculative_tokens - accepted_count
                    seq.pop_last_n_tokens(to_pop)
                    seq.draft_num_processed_tokens = seq.num_processed_tokens
                else:  # the last draft token is not processed by draft model
                    seq.draft_num_processed_tokens = seq.num_processed_tokens - 1
                seq.pending_accepted_tokens.clear()

                # append next token
                seq.append_token(token_id)
                if reach_end(seq):
                    seq.status = SequenceStatus.FINISHED
                    self.block_manager.deallocate(seq)
                    if seq in self.running:
                        self.running.remove(seq)
            elif seq.num_tokens_to_process is not None:  # Prefill
                seq.num_processed_tokens += seq.num_tokens_to_process
                seq.num_tokens_to_process = None  # Reset for next iteration
                if seq.num_processed_tokens >= seq.num_prompt_tokens:  # Move to decode phase
                    seq.status = SequenceStatus.RUNNING
                    if seq in self.waiting:
                        self.waiting.remove(seq)
                    if seq not in self.running:
                        self.running.append(seq)

                    seq.append_token(token_id)
                    if reach_end(seq):
                        seq.status = SequenceStatus.FINISHED
                        self.block_manager.deallocate(seq)
                        self.running.remove(seq)
                else: 
                    seq.status = SequenceStatus.RUNNING
                    if seq not in self.running:
                        self.running.append(seq)
            else: 
                seq.append_token(token_id)
                if reach_end(seq):
                    seq.status = SequenceStatus.FINISHED
                    self.block_manager.deallocate(seq)
                    self.running.remove(seq)
