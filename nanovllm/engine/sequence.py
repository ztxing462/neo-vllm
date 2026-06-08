from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    DEFAULT_BLOCK_SIZE = 256
    block_size = DEFAULT_BLOCK_SIZE
    counter = count()

    def __init__(
        self,
        token_ids: list[int],
        sampling_params=SamplingParams(),
        *,
        block_size: int = DEFAULT_BLOCK_SIZE,
    ):
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.block_size = int(block_size)
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}.")
        self.num_cached_tokens = 0
        self.num_processed_tokens = 0
        self.num_tokens_to_process = None
        self.block_table = []
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

        # Speculative decoding fields
        self.is_speculative = False  # Whether this sequence is doing verify step of speculative decoding
        self.pending_accepted_tokens = []

        self.is_draft = False  # Whether this sequence is doing propose step by draft model
        self.draft_block_table = []
        self.draft_num_processed_tokens = 0
        self.draft_num_tokens_to_process = 0

        # Speculative decoding metrics, sequence level
        self.num_speculative_proposed_total = 0
        self.num_speculative_accepted_total = 0

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_cached_blocks(self):
        return self.num_cached_tokens // self.block_size

    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def pop_last_n_tokens(self, n: int):
        if n <= 0:
            return
        if n >= self.num_tokens - 1:
            n = self.num_tokens - 1
        del self.token_ids[-n:]
        self.num_tokens -= n
        self.last_token = self.token_ids[-1]

    def __getstate__(self):
        return {
            "seq_id": self.seq_id,
            "status": self.status,
            "token_ids": self.token_ids if self.num_completion_tokens == 0 else None,
            "last_token": self.last_token,
            "num_tokens": self.num_tokens,
            "num_prompt_tokens": self.num_prompt_tokens,
            "block_size": self.block_size,
            "num_cached_tokens": self.num_cached_tokens,
            "num_processed_tokens": self.num_processed_tokens,
            "num_tokens_to_process": self.num_tokens_to_process,
            "block_table": self.block_table,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "ignore_eos": self.ignore_eos,
            "is_speculative": self.is_speculative,
            "pending_accepted_tokens": self.pending_accepted_tokens,
            "is_draft": self.is_draft,
            "draft_block_table": self.draft_block_table,
            "draft_num_processed_tokens": self.draft_num_processed_tokens,
            "draft_num_tokens_to_process": self.draft_num_tokens_to_process,
            "num_speculative_proposed_total": self.num_speculative_proposed_total,
            "num_speculative_accepted_total": self.num_speculative_accepted_total,
        }

    def __setstate__(self, state):
        self.seq_id = state["seq_id"]
        self.status = state["status"]
        self.num_tokens = state["num_tokens"]
        self.num_prompt_tokens = state["num_prompt_tokens"]
        self.block_size = int(state.get("block_size", self.DEFAULT_BLOCK_SIZE))
        self.num_cached_tokens = state["num_cached_tokens"]
        self.num_processed_tokens = state["num_processed_tokens"]
        self.num_tokens_to_process = state["num_tokens_to_process"]
        self.block_table = state["block_table"]
        self.temperature = state["temperature"]
        self.max_tokens = state["max_tokens"]
        self.ignore_eos = state["ignore_eos"]
        self.is_speculative = state["is_speculative"]
        self.pending_accepted_tokens = state["pending_accepted_tokens"]
        self.is_draft = state["is_draft"]
        self.draft_block_table = state["draft_block_table"]
        self.draft_num_processed_tokens = state["draft_num_processed_tokens"]
        self.draft_num_tokens_to_process = state["draft_num_tokens_to_process"]
        self.num_speculative_proposed_total = state["num_speculative_proposed_total"]
        self.num_speculative_accepted_total = state["num_speculative_accepted_total"]
        token_ids = state["token_ids"]
        if token_ids is None:
            self.token_ids = [0] * max(self.num_prompt_tokens - 1, 0) + [state["last_token"]]
            self.last_token = state["last_token"]
        else:
            self.token_ids = token_ids
            self.last_token = self.token_ids[-1]
