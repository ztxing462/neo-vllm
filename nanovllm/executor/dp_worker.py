from __future__ import annotations

import os
from dataclasses import replace
from typing import Any

import ray
import torch.multiprocessing as mp


class _RayState:
    started_by_worker = False


def _debug_parallel_enabled() -> bool:
    return os.environ.get("NANOVLLM_DEBUG_PARALLEL", "").strip() == "1"


def _debug(msg: str) -> None:
    if _debug_parallel_enabled():
        print(f"[parallel-debug][dp_worker] {msg}", flush=True)


def _ensure_ray_initialized() -> None:
    if ray.is_initialized():
        _debug("ray already initialized")
        return
    ray.init(ignore_reinit_error=True, include_dashboard=False, log_to_driver=False)
    _RayState.started_by_worker = True
    _debug(
        "ray initialized "
        f"| cluster_resources={ray.cluster_resources()} "
        f"| available_resources={ray.available_resources()}"
    )


@ray.remote(max_restarts=0)
class _ReplicaActor:
    def __init__(self, config):
        assigned = ray.get_runtime_context().get_accelerator_ids().get("GPU", [])
        self.assigned_gpu_ids = [int(x) for x in assigned] if assigned else []
        self.ps = []
        self.events = []
        self.runner = None
        tp_size = config.tensor_parallel_size

        # Ray masks the assigned physical GPU(s) into the actor's local namespace,
        # so inside the actor we should always address them by local ordinals.
        actor_config = replace(
            config,
            data_parallel_size=1,
            gpu_ids=list(range(tp_size)),
            device_ids=list(range(tp_size)),
            shm_name=f"nanovllm_replica_{config.replica_id}",
        )
        _debug(
            f"replica={config.replica_id} actor started "
            f"| assigned_gpu_ids={self.assigned_gpu_ids} "
            f"| local_gpu_ids={actor_config.gpu_ids} "
            f"| local_device_ids={actor_config.device_ids} "
            f"| tp={tp_size} "
            f"| cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES')}"
        )

        from nanovllm.engine.model_runner import get_model_runner_class
        runner_cls = get_model_runner_class(actor_config)
        try:
            if tp_size > 1:
                ctx = mp.get_context("spawn")
                for rank in range(1, tp_size):
                    request_event = ctx.Event()
                    ack_event = ctx.Event()
                    process = ctx.Process(
                        target=runner_cls,
                        args=(actor_config, rank, (request_event, ack_event)),
                    )
                    process.start()
                    self.ps.append(process)
                    self.events.append((request_event, ack_event))
                    _debug(
                        f"replica={config.replica_id} spawned tp rank={rank} "
                        f"| pid={process.pid}"
                    )
            self.runner = runner_cls(actor_config, 0, self.events)
            _debug(
                f"replica={config.replica_id} rank0 runner ready "
                f"| assigned_gpu_ids={self.assigned_gpu_ids}"
            )
        except Exception:
            self._cleanup_processes()
            raise

    def _cleanup_processes(self) -> None:
        for process in self.ps:
            process.join(timeout=10)
        for process in self.ps:
            if process.is_alive():
                process.terminate()
        for process in self.ps:
            process.join(timeout=5)
        self.ps.clear()
        self.events.clear()

    def ready(self) -> dict[str, Any]:
        return {
            "ok": True,
            "assigned_gpu_ids": self.assigned_gpu_ids,
            "num_kvcache_blocks": self.runner.config.num_kvcache_blocks,
            "num_draft_kvcache_blocks": self.runner.config.num_draft_kvcache_blocks,
        }

    def run(self, seqs, is_prefill: bool):
        return self.runner.call("run", seqs, is_prefill)

    def shutdown(self) -> bool:
        try:
            if self.runner is not None:
                self.runner.call("exit")
        finally:
            self.runner = None
            self._cleanup_processes()
        return True


class DPWorker:
    def __init__(self, config):
        _ensure_ray_initialized()
        self._closed = False
        self._pending_ref = None
        self.actor = _ReplicaActor.options(num_gpus=config.tensor_parallel_size).remote(config)
        ready = ray.get(self.actor.ready.remote())
        self.assigned_gpu_ids = ready.get("assigned_gpu_ids", [])
        self.num_kvcache_blocks = ready["num_kvcache_blocks"]
        self.num_draft_kvcache_blocks = ready.get("num_draft_kvcache_blocks", 0)
        _debug(
            f"replica={config.replica_id} worker ready "
            f"| assigned_gpu_ids={self.assigned_gpu_ids} "
            f"| num_kvcache_blocks={self.num_kvcache_blocks} "
            f"| num_draft_kvcache_blocks={self.num_draft_kvcache_blocks}"
        )

    def run(self, seqs, is_prefill: bool):
        if self._pending_ref is not None:
            raise RuntimeError("Previous DPWorker request has not been recv()'d yet.")
        self._pending_ref = self.actor.run.remote(seqs, is_prefill)

    def recv(self):
        if self._pending_ref is None:
            raise RuntimeError("DPWorker.recv() called without a pending run().")
        ref = self._pending_ref
        self._pending_ref = None
        return ray.get(ref)

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            ray.get(self.actor.shutdown.remote())
        except Exception:
            pass
        finally:
            try:
                ray.kill(self.actor, no_restart=True)
            except Exception:
                pass
