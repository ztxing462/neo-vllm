import pickle
import os
from collections import deque
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory
from transformers import AutoTokenizer, AutoConfig

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.model_registry import resolve_model_spec
from nanovllm.quantization import Fp8Config, get_quantization_config
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model
from nanovllm.sampling_params import SamplingParams

torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")


def _debug_parallel_enabled() -> bool:
    return os.environ.get("NANOVLLM_DEBUG_PARALLEL", "").strip() == "1"


def _debug(msg: str) -> None:
    if _debug_parallel_enabled():
        print(f"[parallel-debug][model_runner] {msg}", flush=True)


def _should_force_eager_for_quantization(quant_config) -> str | None:
    if isinstance(quant_config, Fp8Config) and quant_config.fp8_scheme == "w8a8_static":
        return "FP8 w8a8_static currently uses torch._scaled_mm and is not CUDA-graph safe in this runtime."
    return None


class ModelRunner:

    def __init__(self, config: Config, rank: int, event):
        self.config = config
        hf_config = config.model_config or config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager  # use eager mode instead of cudagraphs
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self._dist_initialized = False
        self.shm = None
        self.model_name = config.model_spec.canonical_name if config.model_spec is not None else "unknown"
        self.supports_linear_attention = self.model_name == "qwen3_5"
        if self.supports_linear_attention:
            if config.tensor_parallel_size != 1 or config.data_parallel_size != 1:
                raise NotImplementedError("Qwen3.5 support currently requires tensor_parallel_size=1 and data_parallel_size=1.")
            if config.speculative_model:
                raise NotImplementedError("Qwen3.5 support does not currently support speculative decoding.")
            self.enforce_eager = True
        self.sequence_state_slots: dict[int, int] = {}
        self.free_sequence_state_slots: deque[int] = deque()

        default_dtype = torch.get_default_dtype()
        try:
            torch.cuda.set_device(self.config.device_ids[rank])
            if self.world_size > 1 or self.config.dist_init_method is not None:
                dist.init_process_group(
                    "nccl",
                    init_method=self.config.dist_init_method,
                    world_size=self.world_size,
                    rank=rank,
                )
                self._dist_initialized = True
            _debug(
                f"rank={rank}/{self.world_size} bootstrap "
                f"| pid={os.getpid()} "
                f"| device_id={self.config.device_ids[rank]} "
                f"| current_device={torch.cuda.current_device()} "
                f"| visible_device_count={torch.cuda.device_count()} "
                f"| cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES')} "
                f"| dist_init_method={self.config.dist_init_method} "
                f"| replica_id={self.config.replica_id}"
            )
            torch.set_default_dtype(hf_config.torch_dtype)
            torch.set_default_device("cuda")
            self.quant_config = get_quantization_config(config.hf_quant_config, config.quantization)
            eager_reason = _should_force_eager_for_quantization(self.quant_config)
            if eager_reason is not None and not self.enforce_eager:
                print(f"[model_runner] enabling eager mode: {eager_reason}")
                self.enforce_eager = True
            model_class = config.model_spec.load_model_class()
            self.model = model_class(hf_config, quant_config=self.quant_config)
            load_model(self.model, config.model, quant_config=self.quant_config)
            _debug(
                f"rank={rank}/{self.world_size} model loaded "
                f"| pid={os.getpid()} "
                f"| model={self.model_name}"
            )
            self.sampler = Sampler()
            self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True, trust_remote_code=True)

            self.speculative_model = None
            self.num_speculative_tokens = 0
            self.speculative_decoding = config.speculative_model and config.num_speculative_tokens > 0
            if self.speculative_decoding:
                spec_root_config = AutoConfig.from_pretrained(config.speculative_model, trust_remote_code=True)
                spec_model_spec = resolve_model_spec(spec_root_config)
                self.speculative_model_hf_config = spec_model_spec.get_model_config(spec_root_config)
                spec_hf_quant_config = (
                    getattr(spec_root_config, "quantization_config", None)
                    or getattr(spec_root_config, "compression_config", None)
                )
                self.speculative_quant_config = get_quantization_config(spec_hf_quant_config, None)
                spec_model_class = spec_model_spec.load_model_class()
                self.speculative_model = spec_model_class(
                    self.speculative_model_hf_config,
                    quant_config=self.speculative_quant_config,
                )
                load_model(
                    self.speculative_model,
                    config.speculative_model,
                    quant_config=self.speculative_quant_config,
                )
                self.num_speculative_tokens = config.num_speculative_tokens

                self.speculative_model_tokenizer = AutoTokenizer.from_pretrained(
                    config.speculative_model,
                    use_fast=True,
                    trust_remote_code=True,
                )
                assert self.speculative_model_tokenizer.vocab == self.tokenizer.vocab
            self.vocab_size = self.tokenizer.vocab_size

            if not self.supports_linear_attention:
                self.warmup_model()
            self.allocate_kv_cache() 
            if not self.enforce_eager:
                self.capture_cudagraph()
                if self.speculative_decoding:
                    self.capture_speculative_cudagraph()
                    self.capture_verify_cudagraph()
            torch.set_default_device("cpu")
            torch.set_default_dtype(default_dtype)

            if self.world_size > 1:
                if rank == 0:
                    self.shm = SharedMemory(name=self.config.shm_name, create=True, size=2**20)
                    dist.barrier()
                    _debug(
                        f"rank=0/{self.world_size} shm created "
                        f"| name={self.config.shm_name}"
                    )
                else:
                    dist.barrier()
                    self.shm = SharedMemory(name=self.config.shm_name)
                    _debug(
                        f"rank={rank}/{self.world_size} shm attached "
                        f"| name={self.config.shm_name}"
                    )
                    self.loop()
        except Exception:
            torch.set_default_device("cpu")
            torch.set_default_dtype(default_dtype)
            self._cleanup_failed_init()
            raise

    @staticmethod
    def _format_bytes(num_bytes: int) -> str:
        value = float(num_bytes)
        for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
            if abs(value) < 1024.0 or unit == "TiB":
                if unit == "B":
                    return f"{int(value)} {unit}"
                return f"{value:.2f} {unit}"
            value /= 1024.0
        return f"{num_bytes} B"

    def _cleanup_failed_init(self):
        if self.shm is not None:
            try:
                self.shm.close()
            except Exception:
                pass
            if self.rank == 0:
                try:
                    self.shm.unlink()
                except FileNotFoundError:
                    pass
                except Exception:
                    pass
            self.shm = None
        if self._dist_initialized and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass

    def _raise_kv_cache_allocation_error(
        self,
        *,
        cache_name: str,
        budget_bytes: int,
        block_bytes: int,
        available_bytes: int,
        total_bytes: int,
        used_bytes: int,
        peak_bytes: int,
        current_bytes: int,
    ) -> None:
        activation_reserve = max(peak_bytes - current_bytes, 0)
        target_budget = int(total_bytes * self.config.gpu_memory_utilization)
        raise RuntimeError(
            f"Failed to allocate {cache_name}: only {self._format_bytes(budget_bytes)} available for cache blocks, "
            f"but one KV block requires {self._format_bytes(block_bytes)}. "
            f"Memory snapshot: target_budget={self._format_bytes(target_budget)} "
            f"(gpu_memory_utilization={self.config.gpu_memory_utilization}), total={self._format_bytes(total_bytes)}, "
            f"used={self._format_bytes(used_bytes)}, warmup_peak_reserve={self._format_bytes(activation_reserve)}, "
            f"available_for_kv={self._format_bytes(available_bytes)}. "
            f"Runtime config: max_model_len={self.config.max_model_len}, "
            f"max_num_batched_tokens={self.config.max_num_batched_tokens}, max_num_seqs={self.config.max_num_seqs}. "
            "Try increasing gpu_memory_utilization, lowering max_model_len/max_num_batched_tokens to reduce warmup peak, "
            "or using quantization / a smaller model."
        )

    def exit(self):
        if self.world_size > 1 and self.shm is not None:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
            if self.speculative_decoding:
                del self.speculative_graphs, self.speculative_graph_pool
                del self.verify_graphs, self.verify_graph_pool
        torch.cuda.synchronize()
        if self._dist_initialized and dist.is_initialized():
            dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):  # for rank > 0
        assert self.world_size > 1 and self.rank
        request_event, ack_event = self.event
        request_event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        _debug(
            f"rank={self.rank}/{self.world_size} read_shm "
            f"| method={method_name} "
            f"| payload_bytes={n}"
        )
        request_event.clear()
        ack_event.set()
        return method_name, args

    def write_shm(self, method_name, *args):  # for rank = 0
        assert self.world_size > 1 and not self.rank
        for _, ack_event in self.event:
            ack_event.clear()
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        _debug(
            f"rank=0/{self.world_size} write_shm "
            f"| method={method_name} "
            f"| payload_bytes={n}"
        )
        for request_event, _ in self.event:
            request_event.set()
        for _, ack_event in self.event:
            ack_event.wait()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        num_seqs = min(max_num_batched_tokens // max_model_len, self.config.max_num_seqs)
        warmup_sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=1,
            ignore_eos=True,
        )
        seqs = [
            Sequence(
                [0] * max_model_len,
                sampling_params=warmup_sampling_params,
                block_size=self.block_size,
            )
            for _ in range(num_seqs)
        ]
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.model_config or config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]

        # Total bytes available for KV cache allocation (respecting utilization)
        available_bytes = int(total * config.gpu_memory_utilization - used - peak + current)

        target_split = 1.0
        if self.speculative_decoding:
            sconf = self.speculative_model_hf_config
            main_head_dim = getattr(hf_config, "head_dim", None) or (hf_config.hidden_size // hf_config.num_attention_heads)
            spec_head_dim = getattr(sconf, "head_dim", None) or (sconf.hidden_size // sconf.num_attention_heads)
            split_ratio = (
                hf_config.num_hidden_layers * hf_config.num_key_value_heads * main_head_dim * hf_config.torch_dtype.itemsize
            ) / (
                sconf.num_hidden_layers * sconf.num_key_value_heads * spec_head_dim * sconf.torch_dtype.itemsize
            )
            target_split = split_ratio / (1 + split_ratio)
            assert target_split >= 0.5 and target_split < 1.0
            print('target_split: ', target_split)

        # Split between main and speculative models
        main_budget = int(available_bytes * target_split)
        spec_budget = available_bytes - main_budget

        full_attn_modules = [
            module for module in self.model.modules()
            if hasattr(module, "k_cache") and hasattr(module, "v_cache")
        ]
        linear_attn_modules = [
            module for module in self.model.modules()
            if hasattr(module, "conv_state_cache") and hasattr(module, "recurrent_state_cache")
        ]

        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", None) or (hf_config.hidden_size // hf_config.num_attention_heads)
        block_bytes = 2 * max(len(full_attn_modules), 1) * self.block_size * num_kv_heads * head_dim * hf_config.torch_dtype.itemsize

        if linear_attn_modules:
            state_budget_capacity = main_budget - block_bytes
            if state_budget_capacity <= 0:
                raise RuntimeError("Not enough GPU memory left for Qwen3.5 state caches after reserving one KV block.")
            main_budget = self.allocate_sequence_state_caches(linear_attn_modules, state_budget_capacity) + block_bytes

        # Main model KV cache
        config.num_kvcache_blocks = main_budget // block_bytes
        if config.num_kvcache_blocks <= 0:
            self._raise_kv_cache_allocation_error(
                cache_name="KV cache",
                budget_bytes=main_budget,
                block_bytes=block_bytes,
                available_bytes=available_bytes,
                total_bytes=total,
                used_bytes=used,
                peak_bytes=peak,
                current_bytes=current,
            )
        self.kv_cache = torch.zeros(
            2,
            max(len(full_attn_modules), 1),
            config.num_kvcache_blocks,
            self.block_size,
            num_kv_heads,
            head_dim,
            dtype=hf_config.torch_dtype,
        )
        layer_id = 0
        for module in full_attn_modules:
            module.k_cache = self.kv_cache[0, layer_id]
            module.v_cache = self.kv_cache[1, layer_id]
            layer_id += 1

        config.num_draft_kvcache_blocks = 0
        self.draft_kv_cache = None
        # Speculative model KV cache, if present
        if self.speculative_decoding and spec_budget > 0:
            s_num_kv_heads = sconf.num_key_value_heads // self.world_size
            s_head_dim = getattr(sconf, "head_dim", None) or (sconf.hidden_size // sconf.num_attention_heads)
            s_full_attn_modules = [
                module for module in self.speculative_model.modules()
                if hasattr(module, "k_cache") and hasattr(module, "v_cache")
            ]
            s_block_bytes = 2 * max(len(s_full_attn_modules), 1) * self.block_size * s_num_kv_heads * s_head_dim * sconf.torch_dtype.itemsize
            config.num_draft_kvcache_blocks = spec_budget // s_block_bytes
            if config.num_draft_kvcache_blocks <= 0:
                self._raise_kv_cache_allocation_error(
                    cache_name="speculative KV cache",
                    budget_bytes=spec_budget,
                    block_bytes=s_block_bytes,
                    available_bytes=available_bytes,
                    total_bytes=total,
                    used_bytes=used,
                    peak_bytes=peak,
                    current_bytes=current,
                )
            self.draft_kv_cache = torch.zeros(
                2,
                max(len(s_full_attn_modules), 1),
                config.num_draft_kvcache_blocks,
                self.block_size,
                s_num_kv_heads,
                s_head_dim,
                dtype=sconf.torch_dtype,
            )
            layer_id = 0
            for module in s_full_attn_modules:
                module.k_cache = self.draft_kv_cache[0, layer_id]
                module.v_cache = self.draft_kv_cache[1, layer_id]
                layer_id += 1

    def allocate_sequence_state_caches(self, linear_attn_modules, available_bytes: int) -> int:
        model_dtype_size = (self.config.model_config or self.config.hf_config).torch_dtype.itemsize
        recurrent_dtype_size = torch.tensor([], dtype=torch.float32).element_size()
        bytes_per_slot = 0
        for module in linear_attn_modules:
            conv_shape = module.conv_state_shape
            recurrent_shape = module.recurrent_state_shape
            bytes_per_slot += conv_shape[0] * conv_shape[1] * model_dtype_size
            bytes_per_slot += recurrent_shape[0] * recurrent_shape[1] * recurrent_shape[2] * recurrent_dtype_size

        if available_bytes < bytes_per_slot:
            raise RuntimeError(
                "Not enough GPU memory to allocate Qwen3.5 linear attention state for even one sequence slot."
            )

        max_slots = max(1, min(self.config.max_num_seqs, available_bytes // max(bytes_per_slot, 1)))
        if max_slots < self.config.max_num_seqs:
            print(
                f"[Qwen3.5] reducing max_num_seqs from {self.config.max_num_seqs} to {max_slots} "
                "to fit linear attention state caches"
            )
            self.config.max_num_seqs = max_slots

        self.sequence_state_slots.clear()
        self.free_sequence_state_slots = deque(range(self.config.max_num_seqs))

        state_budget = bytes_per_slot * self.config.max_num_seqs
        for module in linear_attn_modules:
            module.conv_state_cache = torch.zeros(
                self.config.max_num_seqs,
                *module.conv_state_shape,
                dtype=(self.config.model_config or self.config.hf_config).torch_dtype,
            )
            module.recurrent_state_cache = torch.zeros(
                self.config.max_num_seqs,
                *module.recurrent_state_shape,
                dtype=torch.float32,
            )

        return available_bytes - state_budget

    def get_sequence_state_slots(self, seqs: list[Sequence]) -> torch.Tensor | None:
        if not self.supports_linear_attention:
            return None
        slots = []
        for seq in seqs:
            slot = self.sequence_state_slots.get(seq.seq_id)
            if slot is None:
                if not self.free_sequence_state_slots:
                    raise RuntimeError("No free Qwen3.5 sequence state slots available.")
                slot = self.free_sequence_state_slots.popleft()
                self.sequence_state_slots[seq.seq_id] = slot
            slots.append(slot)
        return torch.tensor(slots, dtype=torch.int32)

    def reset_sequence_state_slot(self, slot: int):
        for module in self.model.modules():
            if hasattr(module, "conv_state_cache") and module.conv_state_cache.numel():
                module.conv_state_cache[slot].zero_()
            if hasattr(module, "recurrent_state_cache") and module.recurrent_state_cache.numel():
                module.recurrent_state_cache[slot].zero_()

    def release_finished_state_slots(self, seqs: list[Sequence]):
        if not self.supports_linear_attention:
            return
        for seq in seqs:
            if not seq.is_finished:
                continue
            slot = self.sequence_state_slots.pop(seq.seq_id, None)
            if slot is None:
                continue
            self.reset_sequence_state_slot(slot)
            self.free_sequence_state_slots.append(slot)

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        if seqs[0].is_draft:
            block_tables = [seq.draft_block_table + [-1] * (max_len - len(seq.draft_block_table)) for seq in seqs]
        else:
            block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for seq in seqs:
            if seq.is_draft:
                num_tokens_to_process = seq.draft_num_tokens_to_process
                num_processed_tokens = seq.draft_num_processed_tokens
                block_table = seq.draft_block_table
            else:
                num_tokens_to_process = seq.num_tokens_to_process
                num_processed_tokens = seq.num_processed_tokens
                block_table = seq.block_table
            seqlen = len(seq)
            # Handle chunked prefill: only process specified number of tokens
            if num_tokens_to_process is not None:  # Chunked prefill or Speculative verify or generate draft tokens
                input_ids.extend(seq[num_processed_tokens: num_processed_tokens + num_tokens_to_process])
                positions.extend(list(range(num_processed_tokens, num_processed_tokens + num_tokens_to_process)))
                seqlen_q = num_tokens_to_process
                seqlen_k = num_processed_tokens + num_tokens_to_process
                start_pos = num_processed_tokens
                if block_table:
                    for pos in range(start_pos, start_pos + num_tokens_to_process):
                        block_idx = pos // self.block_size
                        offset_in_block = pos % self.block_size
                        block_id = block_table[block_idx]
                        slot_mapping.append(block_id * self.block_size + offset_in_block)
            else:
                input_ids.extend(seq[seq.num_cached_tokens:])
                positions.extend(list(range(seq.num_cached_tokens, seqlen)))
                seqlen_q = seqlen - seq.num_cached_tokens
                seqlen_k = seqlen
                if seq.block_table:
                    for i in range(seq.num_cached_blocks, seq.num_blocks):
                        start = seq.block_table[i] * self.block_size
                        if i != seq.num_blocks - 1:
                            end = start + self.block_size
                        else:
                            end = start + seq.last_block_num_tokens
                        slot_mapping.extend(list(range(start, end)))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)  # cumulative sequence lengths
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        sequence_state_slots = self.get_sequence_state_slots(seqs)
        set_context(
            False,
            self.num_speculative_tokens,
            True,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            slot_mapping,
            None,
            block_tables,
            sequence_state_slots,
        )
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence], is_draft: bool = False):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            if seq.is_draft:
                block_table = seq.draft_block_table
            else:
                block_table = seq.block_table
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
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
        # Build (B*(K+1)) tokens for decode verify: last normal token + K draft tokens per seq
        input_ids: list[int] = []
        positions: list[int] = []
        slot_mapping: list[int] = []
        context_lens: list[int] = []
        K = self.num_speculative_tokens
        for seq in seqs:
            block_table = seq.block_table
            start_idx = max(0, len(seq) - K - 1)
            end_idx = len(seq) - 1
            input_ids.extend(seq[start_idx: end_idx + 1])
            positions.extend(list(range(start_idx, end_idx + 1)))
            for pos in range(start_idx, end_idx + 1):
                block_idx = pos // self.block_size
                offset_in_block = pos % self.block_size
                block_id = block_table[block_idx]
                slot_mapping.append(block_id * self.block_size + offset_in_block)
            context_lens.append(len(seq))

        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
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

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = []
        for seq in seqs:
            temperatures.append(seq.temperature)
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            if context.is_speculative:
                K1 = self.num_speculative_tokens + 1
                assert bs % K1 == 0, "Speculative verify expects (batch_size * (K+1)) tokens"
                B = bs // K1
                graph = self.verify_graphs[next(x for x in self.graph_bs if x >= B)]
                graph_vars = self.verify_graph_vars
                for k, v in graph_vars.items():
                    if k != "outputs":
                        v.zero_()
                graph_vars["input_ids"][:bs] = input_ids
                graph_vars["positions"][:bs] = positions
                graph_vars["slot_mapping"][:bs] = context.slot_mapping
                graph_vars["context_lens"][:B] = context.context_lens
                graph_vars["block_tables"][:B, :context.block_tables.size(1)] = context.block_tables
            else:
                graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
                graph_vars = self.graph_vars
                for k, v in graph_vars.items():
                    if k != "outputs":
                        v.zero_()
                graph_vars["input_ids"][:bs] = input_ids
                graph_vars["positions"][:bs] = positions
                graph_vars["slot_mapping"][:bs] = context.slot_mapping
                graph_vars["context_lens"][:bs] = context.context_lens
                graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables

            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    @torch.inference_mode()
    def run_speculative_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.speculative_model.compute_logits(self.speculative_model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.speculative_graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.speculative_graph_vars
            for k, v in graph_vars.items():
                if k != "outputs":
                    v.zero_()
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.speculative_model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        _debug(
            f"rank={self.rank}/{self.world_size} run "
            f"| is_prefill={is_prefill} "
            f"| num_seqs={len(seqs)}"
        )
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        if not is_prefill and self.speculative_decoding and self.rank == 0:
            return self.run_speculative_decode(seqs, temperatures)

        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        logits = self.run_model(input_ids, positions, is_prefill)
        _debug(
            f"rank={self.rank}/{self.world_size} run_done "
            f"| input_tokens={int(input_ids.size(0))} "
            f"| logits_is_none={logits is None}"
        )
        if logits is not None:
            self.vocab_size = logits.size(-1)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    def run_speculative_decode(self, seqs: list[Sequence], temperatures: torch.Tensor) -> list[int]:
        device = self.model.lm_head.weight.device
        dtype = self.model.lm_head.weight.dtype

        draft_tokens, draft_probs = self.generate_draft_tokens(seqs, temperatures, device, dtype)
        final_token_ids = self.verify_draft_tokens(seqs, draft_tokens, draft_probs, temperatures)

        reset_context()
        return final_token_ids

    @torch.inference_mode()
    def generate_draft_tokens(
        self,
        seqs: list[Sequence],
        temps: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype
    ):
        for seq in seqs:
            seq.is_speculative = False
            seq.is_draft = True
            seq.draft_num_tokens_to_process = seq.num_tokens - seq.draft_num_processed_tokens

        draft_tokens = torch.empty((len(seqs), self.num_speculative_tokens), dtype=torch.int64, device=device)
        draft_probs = torch.empty((len(seqs), self.num_speculative_tokens, self.vocab_size), dtype=dtype, device=device)

        is_prefill = any(seq.draft_num_tokens_to_process > 1 for seq in seqs)
        for t in range(self.num_speculative_tokens):
            if t == 0 and is_prefill:
                input_ids, positions = self.prepare_prefill(seqs)
                last_logits = self.run_speculative_model(input_ids, positions, True)
            else:
                input_ids, positions = self.prepare_decode(seqs)
                last_logits = self.run_speculative_model(input_ids, positions, False)

            next_tokens, probs = self.sampler(last_logits, temps, return_probs=True)

            draft_tokens[:, t] = next_tokens  # (B,)
            draft_probs[:, t] = probs  # (B, V)

            for i, seq in enumerate(seqs):
                token = int(next_tokens[i].item())
                seq.append_token(token)
                seq.draft_num_processed_tokens += seq.draft_num_tokens_to_process
                seq.draft_num_tokens_to_process = 1

        return draft_tokens, draft_probs

    @torch.inference_mode()
    def verify_draft_tokens(
        self,
        seqs: list[Sequence],
        draft_tokens: torch.Tensor,
        draft_probs: torch.Tensor,
        temps: torch.Tensor
    ) -> list[int]:
        for seq in seqs:
            seq.is_speculative = True
            seq.is_draft = False
            seq.num_tokens_to_process = self.num_speculative_tokens + 1

        input_ids, positions = self.prepare_verify_decode(seqs)
        logits = self.run_model(input_ids, positions, False)
        if bool(torch.all(temps == 0).item()):
            return self._verify_draft_tokens_greedy(seqs, draft_tokens, logits)

        batch_size = len(seqs)
        vocab_size = logits.size(-1)
        K = self.num_speculative_tokens
        zero_temp_mask = temps == 0
        final_token_ids = torch.empty(batch_size, dtype=torch.int64, device=logits.device)
        num_accepted = torch.zeros(batch_size, dtype=torch.int64, device=logits.device)

        greedy_target_token_ids = None
        if bool(zero_temp_mask.any().item()):
            greedy_target_token_ids = logits.reshape(batch_size, K + 1, vocab_size)[:, :K, :].argmax(dim=-1)

        stochastic_mask = ~zero_temp_mask
        if bool(stochastic_mask.any().item()):
            temps_reshaped = temps.repeat_interleave(K + 1)
            probs = self.sampler.compute_temperature_scaled_probs(logits, temps_reshaped)
            probs = probs.reshape(batch_size, K + 1, probs.size(-1))  # (B, K + 1, V)
            target_probs = probs[:, :K, :]  # (B, K, V)

            stochastic_batch_indices = torch.nonzero(stochastic_mask, as_tuple=False).squeeze(1)
            stochastic_draft_tokens = draft_tokens[stochastic_batch_indices]
            stochastic_draft_probs = draft_probs[stochastic_batch_indices]
            stochastic_target_probs = target_probs[stochastic_batch_indices]

            indices = stochastic_draft_tokens.unsqueeze(-1)  # (Bs, K, 1)
            draft_token_probs_from_draft = torch.gather(stochastic_draft_probs, 2, indices).squeeze(-1)
            draft_token_probs_from_target = torch.gather(stochastic_target_probs, 2, indices).squeeze(-1)
            accept_ratio = torch.exp(
                torch.log(draft_token_probs_from_target) - torch.log(draft_token_probs_from_draft)
            )
            accept_probs = torch.min(torch.ones_like(accept_ratio), accept_ratio)

            accepted = (torch.rand_like(accept_probs) < accept_probs)
            valid_tokens_mask = torch.cumprod(accepted.to(torch.int32), dim=1).bool()
            stochastic_num_accepted = valid_tokens_mask.sum(dim=1)
            num_accepted[stochastic_batch_indices] = stochastic_num_accepted

            if (stochastic_num_accepted < K).any():
                rejection_positions = torch.clamp(stochastic_num_accepted, max=K - 1)
                row_indices = torch.arange(len(stochastic_batch_indices), device=rejection_positions.device)
                target_dist_at_rejection = stochastic_target_probs[row_indices, rejection_positions]
                draft_dist_at_rejection = stochastic_draft_probs[row_indices, rejection_positions]

                adjusted_probs = torch.clamp(target_dist_at_rejection - draft_dist_at_rejection, min=0)
                norm_sum = adjusted_probs.sum(dim=-1, keepdim=True)
                adjusted_probs = adjusted_probs / torch.clamp(norm_sum, min=1e-8)

                all_accepted_mask = stochastic_num_accepted == K
                last_probs = probs[stochastic_batch_indices, -1, :]
                final_next_probs = torch.where(all_accepted_mask.unsqueeze(-1), last_probs, adjusted_probs)
            else:
                final_next_probs = probs[stochastic_batch_indices, -1, :]

            final_token_ids[stochastic_batch_indices] = self.sampler.sample_from_probs(final_next_probs)

        if bool(zero_temp_mask.any().item()):
            zero_batch_indices = torch.nonzero(zero_temp_mask, as_tuple=False).squeeze(1)
            zero_draft_tokens = draft_tokens[zero_batch_indices]
            zero_target_token_ids = greedy_target_token_ids[zero_batch_indices]
            accepted = zero_target_token_ids.eq(zero_draft_tokens)
            valid_tokens_mask = torch.cumprod(accepted.to(torch.int32), dim=1).bool()
            zero_num_accepted = valid_tokens_mask.sum(dim=1)
            num_accepted[zero_batch_indices] = zero_num_accepted

            rejection_positions = torch.clamp(zero_num_accepted, max=K - 1)
            row_indices = torch.arange(len(zero_batch_indices), device=zero_num_accepted.device)
            rejection_token_ids = zero_target_token_ids[row_indices, rejection_positions]
            bonus_token_ids = logits.reshape(batch_size, K + 1, vocab_size)[zero_batch_indices, -1, :].argmax(dim=-1)
            final_token_ids[zero_batch_indices] = torch.where(
                zero_num_accepted == K,
                bonus_token_ids,
                rejection_token_ids,
            )

        self._record_speculative_step(seqs, draft_tokens, num_accepted)
        return final_token_ids.tolist()

    def _verify_draft_tokens_greedy(
        self,
        seqs: list[Sequence],
        draft_tokens: torch.Tensor,
        logits: torch.Tensor,
    ) -> list[int]:
        batch_size = len(seqs)
        K = self.num_speculative_tokens
        logits = logits.reshape(batch_size, K + 1, logits.size(-1))
        target_token_ids = logits[:, :K, :].argmax(dim=-1)
        accepted = target_token_ids.eq(draft_tokens)
        valid_tokens_mask = torch.cumprod(accepted.to(torch.int32), dim=1).bool()
        num_accepted = valid_tokens_mask.sum(dim=1)

        rejection_positions = torch.clamp(num_accepted, max=K - 1)
        batch_indices = torch.arange(batch_size, device=logits.device)
        rejection_token_ids = target_token_ids[batch_indices, rejection_positions]
        bonus_token_ids = logits[:, -1, :].argmax(dim=-1)
        final_token_ids = torch.where(num_accepted == K, bonus_token_ids, rejection_token_ids)

        self._record_speculative_step(seqs, draft_tokens, num_accepted)
        return final_token_ids.tolist()

    def _record_speculative_step(
        self,
        seqs: list[Sequence],
        draft_tokens: torch.Tensor,
        num_accepted: torch.Tensor,
    ) -> None:
        for i, seq in enumerate(seqs):
            accepted_count = int(num_accepted[i].item())
            seq.num_speculative_proposed_total += self.num_speculative_tokens
            seq.num_speculative_accepted_total += accepted_count
            seq.pending_accepted_tokens = draft_tokens[i, :accepted_count].tolist()

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, self.num_speculative_tokens, False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )

    @torch.inference_mode()
    def capture_speculative_cudagraph(self):
        config = self.config
        hf_config = self.speculative_model_hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.speculative_graphs = {}
        self.speculative_graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, self.num_speculative_tokens, False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.speculative_model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.speculative_graph_pool):
                outputs[:bs] = self.speculative_model(input_ids[:bs], positions[:bs])    # capture
            if self.speculative_graph_pool is None:
                self.speculative_graph_pool = graph.pool()
            self.speculative_graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.speculative_graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )

    @torch.inference_mode()
    def capture_verify_cudagraph(self):
        # Capture graphs for target model in speculative verify decode path (K+1 tokens per seq)
        config = self.config
        hf_config = config.hf_config
        max_B = min(self.config.max_num_seqs, 512)
        K1 = self.num_speculative_tokens + 1
        max_tokens = max_B * K1
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_tokens, dtype=torch.int64)
        positions = torch.zeros(max_tokens, dtype=torch.int64)
        slot_mapping = torch.zeros(max_tokens, dtype=torch.int32)
        context_lens = torch.zeros(max_B, dtype=torch.int32)
        block_tables = torch.zeros(max_B, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_tokens, hf_config.hidden_size)
        self.verify_graphs = {}
        self.verify_graph_pool = None

        for B in reversed(self.graph_bs):
            if B > max_B:
                continue
            graph = torch.cuda.CUDAGraph()
            n = B * K1
            set_context(True, self.num_speculative_tokens, False,
                        slot_mapping=slot_mapping[:n], context_lens=context_lens[:B], block_tables=block_tables[:B])
            outputs[:n] = self.model(input_ids[:n], positions[:n])  # warmup
            with torch.cuda.graph(graph, self.verify_graph_pool):
                outputs[:n] = self.model(input_ids[:n], positions[:n])  # capture
            if self.verify_graph_pool is None:
                self.verify_graph_pool = graph.pool()
            self.verify_graphs[B] = graph
            torch.cuda.synchronize()
            reset_context()

        self.verify_graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
