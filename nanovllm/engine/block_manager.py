from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int, num_draft_blocks: int = 0, speculative_decoding: bool = False, num_speculative_tokens: int = 0):
        assert num_blocks > 0
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

        self.speculative_decoding = speculative_decoding
        self.num_speculative_tokens = num_speculative_tokens

        self.draft_blocks = None
        self.hash_to_draft_block_id: dict[int, int] = dict()
        self.free_draft_block_ids = None
        self.used_draft_block_ids = None
        if self.speculative_decoding and num_draft_blocks > 0:
            self.draft_blocks: list[Block] = [Block(i) for i in range(num_draft_blocks)]
            self.free_draft_block_ids: deque[int] = deque(range(num_draft_blocks))
            self.used_draft_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self, block_id: int) -> Block:
        block = self.blocks[block_id]
        assert block.ref_count == 0
        block.reset()
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        return self.blocks[block_id]

    def _allocate_draft_block(self, block_id: int) -> Block:
        block = self.draft_blocks[block_id]
        assert block.ref_count == 0
        block.reset()
        self.free_draft_block_ids.remove(block_id)
        self.used_draft_block_ids.add(block_id)
        return self.draft_blocks[block_id]

    def _deallocate_block(self, block_id: int) -> Block:
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def _deallocate_draft_block(self, block_id: int) -> Block:
        assert self.draft_blocks[block_id].ref_count == 0
        self.used_draft_block_ids.remove(block_id)
        self.free_draft_block_ids.append(block_id)

    def _ensure_sequence_block_size(self, seq: Sequence) -> None:
        if seq.block_size == self.block_size:
            return
        if seq.block_table or seq.draft_block_table:
            raise ValueError(
                "Sequence block_size does not match KV cache block size after blocks were "
                f"allocated (seq.block_size={seq.block_size}, manager.block_size={self.block_size})."
            )
        seq.block_size = self.block_size

    def can_allocate(self, seq: Sequence) -> bool:
        self._ensure_sequence_block_size(seq)
        if not self.speculative_decoding:
            return len(self.free_block_ids) >= seq.num_blocks
        else:
            return len(self.free_block_ids) >= seq.num_blocks and len(self.free_draft_block_ids) >= seq.num_blocks

    def materialize_cached_prefix(self, seq: Sequence):
        self._ensure_sequence_block_size(seq)
        prompt_full_blocks = seq.num_prompt_tokens // self.block_size
        cached_blocks = seq.num_cached_tokens // self.block_size
        if prompt_full_blocks <= cached_blocks:
            return
        if len(seq.block_table) != cached_blocks:
            return

        while cached_blocks < prompt_full_blocks:
            token_ids = seq.block(cached_blocks)
            prefix = self.blocks[seq.block_table[cached_blocks - 1]].hash if cached_blocks > 0 else -1
            h = self.compute_hash(token_ids, prefix)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            if block_id in self.used_block_ids:
                block = self.blocks[block_id]
                block.ref_count += 1
            else:
                block = self._allocate_block(block_id)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block_id
            seq.block_table.append(block_id)
            seq.num_cached_tokens += self.block_size
            cached_blocks += 1

    def can_allocate_prefill(self, seq: Sequence, num_new_tokens: int) -> bool:
        self._ensure_sequence_block_size(seq)
        if num_new_tokens <= 0:
            return True
        target_tokens = seq.num_processed_tokens + num_new_tokens
        required_blocks = self._required_prefill_blocks(len(seq.block_table), target_tokens)
        if not self.speculative_decoding:
            return len(self.free_block_ids) >= required_blocks
        required_draft_blocks = self._required_prefill_blocks(len(seq.draft_block_table), target_tokens)
        return (
            len(self.free_block_ids) >= required_blocks
            and len(self.free_draft_block_ids) >= required_draft_blocks
        )

    def can_restore_tokens(self, seq: Sequence, target_tokens: int) -> bool:
        self._ensure_sequence_block_size(seq)
        if target_tokens <= 0:
            return True
        required_blocks = self._required_prefill_blocks(len(seq.block_table), target_tokens)
        if not self.speculative_decoding:
            return len(self.free_block_ids) >= required_blocks
        required_draft_blocks = self._required_prefill_blocks(len(seq.draft_block_table), target_tokens)
        return (
            len(self.free_block_ids) >= required_blocks
            and len(self.free_draft_block_ids) >= required_draft_blocks
        )

    def max_prefill_chunk_tokens(self, seq: Sequence) -> int:
        self._ensure_sequence_block_size(seq)
        main_capacity = (len(seq.block_table) + len(self.free_block_ids)) * self.block_size
        main_capacity -= seq.num_processed_tokens
        if not self.speculative_decoding:
            return max(0, main_capacity)

        draft_capacity = (len(seq.draft_block_table) + len(self.free_draft_block_ids)) * self.block_size
        draft_capacity -= seq.num_processed_tokens
        return max(0, min(main_capacity, draft_capacity))

    def allocate_prefill(self, seq: Sequence, num_new_tokens: int):
        self._ensure_sequence_block_size(seq)
        if num_new_tokens <= 0:
            return
        target_tokens = seq.num_processed_tokens + num_new_tokens
        self._ensure_prefill_blocks(seq, target_tokens, use_draft=False)
        if self.speculative_decoding:
            self._ensure_prefill_blocks(seq, target_tokens, use_draft=True)

    def restore_tokens(self, seq: Sequence, target_tokens: int):
        self._ensure_sequence_block_size(seq)
        if target_tokens <= 0:
            return
        self._ensure_prefill_blocks(seq, target_tokens, use_draft=False)
        if self.speculative_decoding:
            self._ensure_prefill_blocks(seq, target_tokens, use_draft=True)

    def allocate(self, seq: Sequence):
        self._ensure_sequence_block_size(seq)
        assert not seq.block_table
        h = -1
        cache_miss = False
        for i in range(seq.num_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h) if len(token_ids) == self.block_size else -1
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                cache_miss = True
            if cache_miss:
                block_id = self.free_block_ids[0]
                block = self._allocate_block(block_id)
            else:
                seq.num_cached_tokens += self.block_size
                if block_id in self.used_block_ids:
                    block = self.blocks[block_id]
                    block.ref_count += 1
                else:
                    block = self._allocate_block(block_id)
            if h != -1:
                block.update(h, token_ids)
                self.hash_to_block_id[h] = block_id
            seq.block_table.append(block_id)

        # Allocate draft blocks
        if self.speculative_decoding:
            assert not seq.draft_block_table
            h = -1
            cache_miss = False
            for i in range(seq.num_blocks):
                token_ids = seq.block(i)
                h = self.compute_hash(token_ids, h) if len(token_ids) == self.block_size else -1
                block_id = self.hash_to_draft_block_id.get(h, -1)
                if block_id == -1 or self.draft_blocks[block_id].token_ids != token_ids:
                    cache_miss = True
                if cache_miss:
                    block_id = self.free_draft_block_ids[0]
                    block = self._allocate_draft_block(block_id)
                else:
                    if block_id in self.used_draft_block_ids:
                        block = self.draft_blocks[block_id]
                        block.ref_count += 1
                    else:
                        block = self._allocate_draft_block(block_id)
                if h != -1:
                    block.update(h, token_ids)
                    self.hash_to_draft_block_id[h] = block_id
                seq.draft_block_table.append(block_id)

    def _required_prefill_blocks(self, current_blocks: int, target_tokens: int) -> int:
        if target_tokens <= 0:
            return 0
        required_blocks = (target_tokens + self.block_size - 1) // self.block_size
        return max(0, required_blocks - current_blocks)

    def _ensure_prefill_blocks(self, seq: Sequence, target_tokens: int, *, use_draft: bool):
        if target_tokens <= 0:
            return

        if use_draft:
            blocks = self.draft_blocks
            hash_to_block_id = self.hash_to_draft_block_id
            used_block_ids = self.used_draft_block_ids
            allocate_block = self._allocate_draft_block
            block_table = seq.draft_block_table
        else:
            blocks = self.blocks
            hash_to_block_id = self.hash_to_block_id
            used_block_ids = self.used_block_ids
            allocate_block = self._allocate_block
            block_table = seq.block_table

        required_blocks = (target_tokens + self.block_size - 1) // self.block_size
        full_blocks = target_tokens // self.block_size

        for block_idx in range(min(full_blocks, len(block_table))):
            block_id = block_table[block_idx]
            block = blocks[block_id]
            if block.hash != -1:
                continue
            token_ids = seq.block(block_idx)
            prefix = blocks[block_table[block_idx - 1]].hash if block_idx > 0 else -1
            h = self.compute_hash(token_ids, prefix)
            block.update(h, token_ids)
            hash_to_block_id[h] = block_id

        while len(block_table) < required_blocks:
            block_idx = len(block_table)
            block_end = (block_idx + 1) * self.block_size
            is_full_block = block_end <= target_tokens
            h = -1
            token_ids = []

            if is_full_block:
                token_ids = seq.block(block_idx)
                prefix = blocks[block_table[block_idx - 1]].hash if block_idx > 0 else -1
                h = self.compute_hash(token_ids, prefix)
                cached_block_id = hash_to_block_id.get(h, -1)
                if cached_block_id != -1 and blocks[cached_block_id].token_ids == token_ids:
                    if cached_block_id in used_block_ids:
                        block = blocks[cached_block_id]
                        block.ref_count += 1
                    else:
                        block = allocate_block(cached_block_id)
                    block.update(h, token_ids)
                    hash_to_block_id[h] = cached_block_id
                    block_table.append(cached_block_id)
                    if not use_draft:
                        seq.num_cached_tokens += self.block_size
                    continue

            block_id = 0
            if use_draft:
                block_id = self.free_draft_block_ids[0]
            else:
                block_id = self.free_block_ids[0]
            block = allocate_block(block_id)
            if h != -1:
                block.update(h, token_ids)
                hash_to_block_id[h] = block_id
            block_table.append(block_id)

    def deallocate(self, seq: Sequence):
        self._ensure_sequence_block_size(seq)
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

        # Deallocate draft blocks
        if self.speculative_decoding:
            for block_id in reversed(seq.draft_block_table):
                block = self.draft_blocks[block_id]
                block.ref_count -= 1
                if block.ref_count == 0:
                    self._deallocate_draft_block(block_id)
            seq.draft_block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        self._ensure_sequence_block_size(seq)
        if self.speculative_decoding:
            target_len = len(seq) + self.num_speculative_tokens
            needed_blocks = (target_len + self.block_size - 1) // self.block_size
            required_blocks = max(0, needed_blocks - len(seq.block_table))
            return len(self.free_block_ids) >= required_blocks and len(self.free_draft_block_ids) >= required_blocks
        else:
            required_blocks = 1 if (len(seq) % self.block_size == 1) else 0
            return len(self.free_block_ids) >= required_blocks

    def may_append(self, seq: Sequence):
        self._ensure_sequence_block_size(seq)
        block_table = seq.block_table
        draft_block_table = seq.draft_block_table
        last_block = self.blocks[block_table[-1]]

        if self.speculative_decoding:
            need_new_block = (len(seq) + self.num_speculative_tokens > len(block_table) * self.block_size)
            if need_new_block:
                if last_block.hash == -1:
                    token_ids = seq.block(seq.num_blocks - 1)
                    if len(token_ids) == self.block_size:
                        prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1
                        h = self.compute_hash(token_ids, prefix)
                        last_block.update(h, token_ids)
                        self.hash_to_block_id[h] = last_block.block_id
                    else:
                        assert last_block.hash == -1

                main_block_id = self.free_block_ids[0]
                self._allocate_block(main_block_id)
                block_table.append(main_block_id)
                last_block = self.blocks[block_table[-1]]

                draft_block_id = self.free_draft_block_ids[0]
                self._allocate_draft_block(draft_block_id)
                draft_block_table.append(draft_block_id)
            else:
                assert last_block.hash == -1
        else:
            if len(seq) % self.block_size == 1:  # 分配block
                assert last_block.hash != -1
                block_id = self.free_block_ids[0]
                self._allocate_block(block_id)
                block_table.append(block_id)
            elif len(seq) % self.block_size == 0: 
                assert last_block.hash == -1
                token_ids = seq.block(seq.num_blocks - 1)
                prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1
                h = self.compute_hash(token_ids, prefix)
                last_block.update(h, token_ids)
                self.hash_to_block_id[h] = last_block.block_id
            else:
                assert last_block.hash == -1
