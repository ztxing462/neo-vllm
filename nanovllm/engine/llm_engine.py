import atexit
from dataclasses import fields, replace
from time import perf_counter

import torch.multiprocessing as mp
try:
    from tqdm.auto import tqdm
except ImportError:
    class _TqdmStub:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def set_postfix(self, *args, **kwargs):
            del args, kwargs

        def update(self, *args, **kwargs):
            del args, kwargs

        def close(self):
            return None

    def tqdm(*args, **kwargs):
        return _TqdmStub(*args, **kwargs)

from nanovllm.engine.protocol import EngineStepOutput
from nanovllm.sampling_params import SamplingParams


class LLMEngine:

    def __init__(self, model, **kwargs):
        from nanovllm.config import Config
        from nanovllm.engine.scheduler import Scheduler
        from nanovllm.engine.model_runner import get_model_runner_class
        from nanovllm.executor import DPWorker
        from transformers import AutoTokenizer

        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        self.config = Config(model, **config_kwargs)
        self.data_parallel_size = self.config.data_parallel_size
        self.seq_to_replica: dict[int, int] = {}
        self.next_replica = 0

        self.ps = []
        self.events = []
        self.dp_workers = []
        self.model_runner = None
        runner_cls = get_model_runner_class(self.config)

        if self.data_parallel_size == 1:
            ctx = mp.get_context("spawn")
            for i in range(1, self.config.tensor_parallel_size):
                request_event = ctx.Event()
                ack_event = ctx.Event()
                process = ctx.Process(
                    target=runner_cls,
                    args=(self.config, i, (request_event, ack_event)),
                )
                process.start()
                self.ps.append(process)
                self.events.append((request_event, ack_event))
            self.model_runner = runner_cls(self.config, 0, self.events)
        else:
            for replica_id in range(self.data_parallel_size):
                replica_config = replace(
                    self.config,
                    replica_id=replica_id,
                    dist_init_method=f"tcp://127.0.0.1:{self.config.base_dist_port + replica_id}",
                    shm_name=f"nanovllm_replica_{replica_id}",
                )
                self.dp_workers.append(DPWorker(replica_config))

            worker_blocks = [w.num_kvcache_blocks for w in self.dp_workers]
            worker_draft_blocks = [w.num_draft_kvcache_blocks for w in self.dp_workers]

            print(f"[DP] worker num_kvcache_blocks = {worker_blocks}")
            print(f"[DP] worker num_draft_kvcache_blocks = {worker_draft_blocks}")

            if not worker_blocks or min(worker_blocks) <= 0:
                raise RuntimeError(
                    f"Invalid num_kvcache_blocks reported by DP workers: {worker_blocks}"
                )

            self.config.num_kvcache_blocks = min(worker_blocks)
            self.config.num_draft_kvcache_blocks = (
                min(worker_draft_blocks) if worker_draft_blocks else 0
            )

        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model, use_fast=True)
        self.config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(self.config)

        atexit.register(self.exit)

    def exit(self):
        if self.model_runner is not None:
            try:
                self.model_runner.call("exit")
            except Exception:
                pass
            del self.model_runner
            self.model_runner = None
        for p in self.ps:
            p.join(timeout=10)
        self.ps.clear()
        self.events.clear()
        for worker in self.dp_workers:
            try:
                worker.close()
            except Exception:
                pass
        self.dp_workers.clear()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams) -> int:
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        from nanovllm.engine.sequence import Sequence

        seq = Sequence(
            prompt,
            sampling_params,
            block_size=self.config.kvcache_block_size,
        )
        self.scheduler.add(seq)
        return seq.seq_id

    def has_unfinished_requests(self) -> bool:
        return not self.scheduler.is_finished()

    def is_finished(self):
        return not self.has_unfinished_requests()

    def _assign_replica(self, seq) -> int:
        rid = self.seq_to_replica.get(seq.seq_id)
        if rid is None:
            rid = self.next_replica
            self.seq_to_replica[seq.seq_id] = rid
            self.next_replica = (self.next_replica + 1) % self.data_parallel_size
        return rid

    def _cleanup_finished_mappings(self, seqs):
        for seq in seqs:
            if seq.is_finished:
                self.seq_to_replica.pop(seq.seq_id, None)

    def _run_batch_dp(self, seqs, is_prefill: bool):
        if self.data_parallel_size == 1:
            return self.model_runner.call("run", seqs, is_prefill)

        shards: list[list[tuple[int, object]]] = [[] for _ in range(self.data_parallel_size)]
        for global_idx, seq in enumerate(seqs):
            rid = self._assign_replica(seq)
            shards[rid].append((global_idx, seq))

        merged = [None] * len(seqs)
        pending = []
        for rid, items in enumerate(shards):
            if not items:
                continue
            local_seqs = [seq for _, seq in items]
            self.dp_workers[rid].run(local_seqs, is_prefill)
            pending.append((rid, items))

        for rid, items in pending:
            token_ids = self.dp_workers[rid].recv()
            for (global_idx, _), token_id in zip(items, token_ids):
                merged[global_idx] = token_id

        assert all(token_id is not None for token_id in merged)
        return merged

    def step_incremental(self) -> tuple[list[EngineStepOutput], int]:
        scheduled_batches = self.scheduler.schedule_batches()
        outputs: list[EngineStepOutput] = []
        total_prefill_tokens = 0
        total_decode_tokens = 0

        for batch in scheduled_batches:
            seqs = batch.seqs
            is_prefill = batch.is_prefill
            if not seqs:
                continue

            old_completion_lens = [seq.num_completion_tokens for seq in seqs]
            batch_prefill_tokens = sum(
                seq.num_tokens_to_process
                if seq.num_tokens_to_process is not None
                else max(0, seq.num_prompt_tokens - seq.num_processed_tokens)
                for seq in seqs
            ) if is_prefill else 0

            token_ids = self._run_batch_dp(seqs, is_prefill)
            self.scheduler.postprocess(seqs, token_ids)
            if self.data_parallel_size == 1 and self.model_runner is not None:
                self.model_runner.call("release_finished_state_slots", seqs)
            self._cleanup_finished_mappings(seqs)

            for seq, old_len in zip(seqs, old_completion_lens):
                new_len = seq.num_completion_tokens
                new_token_ids = list(seq.completion_token_ids[old_len:new_len]) if new_len > old_len else []
                proposed = getattr(seq, "num_speculative_proposed_total", 0)
                accepted = getattr(seq, "num_speculative_accepted_total", 0)
                outputs.append(
                    EngineStepOutput(
                        seq_id=seq.seq_id,
                        new_token_ids=new_token_ids,
                        finished=seq.is_finished,
                        full_token_ids=list(seq.completion_token_ids) if seq.is_finished else None,
                        proposed=proposed,
                        accepted=accepted,
                    )
                )

            if is_prefill:
                total_prefill_tokens += batch_prefill_tokens
            else:
                total_decode_tokens += len(seqs)

        num_tokens = total_prefill_tokens if total_prefill_tokens > 0 else -total_decode_tokens
        return outputs, num_tokens

    def step(self):
        step_outputs, num_tokens = self.step_incremental()
        outputs = []
        for output in step_outputs:
            if output.finished:
                outputs.append(
                    (
                        output.seq_id,
                        output.full_token_ids or [],
                        output.proposed,
                        output.accepted,
                    )
                )
        return outputs, num_tokens

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        if use_tqdm:
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.0
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if use_tqdm:
                elapsed = max(perf_counter() - t, 1e-9)
                if num_tokens > 0:
                    prefill_throughput = num_tokens / elapsed
                elif num_tokens < 0:
                    decode_throughput = -num_tokens / elapsed
                pbar.set_postfix(
                    {
                        "Prefill": f"{int(prefill_throughput)}tok/s",
                        "Decode": f"{int(decode_throughput)}tok/s",
                    }
                )
            for item in output:
                seq_id, token_ids, proposed, accepted = item
                outputs[seq_id] = {
                    "token_ids": token_ids,
                    "proposed": proposed,
                    "accepted": accepted,
                }
                if use_tqdm:
                    pbar.update(1)
        ordered = [outputs[seq_id] for seq_id in sorted(outputs)]
        outputs = [
            {
                "text": self.tokenizer.decode(item["token_ids"], skip_special_tokens=True),
                "token_ids": item["token_ids"],
                "proposed": item["proposed"],
                "accepted": item["accepted"],
            }
            for item in ordered
        ]
        if use_tqdm:
            pbar.close()
        return outputs
