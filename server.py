from __future__ import annotations

import argparse
import json
import time
import uuid
from typing import Any

import zmq

from nanovllm.engine.online_engine import FinalOutput, IncomingRequest, OnlineEngine, StreamingOutput
from nanovllm.sampling_params import SamplingParams


class NanoServer:
    """基于 ZMQ ROUTER 的在线服务层。"""

    def __init__(
        self,
        model_path: str,
        *,
        host: str = "0.0.0.0",
        port: int = 8000,
        max_batch_size: int = 8,
        batch_timeout_ms: int = 5,
        online_engine: OnlineEngine | None = None,
        **engine_kwargs: Any,
    ):
        self.host = host
        self.port = port
        self.endpoint = f"tcp://{host}:{port}"
        self._running = True
        self.engine = online_engine or OnlineEngine(
            model_path,
            max_batch_size=max_batch_size,
            batch_timeout_ms=batch_timeout_ms,
            **engine_kwargs,
        )

    def _error_response(self, message: str) -> dict[str, Any]:
        return {"error": {"message": message, "type": "invalid_request_error"}}

    @staticmethod
    def _speculative_payload(proposed: int, accepted: int) -> dict[str, Any]:
        acceptance_rate = (accepted / proposed) if proposed > 0 else 0.0
        return {
            "proposed": int(proposed),
            "accepted": int(accepted),
            "acceptance_rate": acceptance_rate,
        }

    def _parse_generation_request(self, payload: dict[str, Any], reply_envelope: tuple[bytes, ...]) -> IncomingRequest:
        messages = payload.get("messages")
        prompt = payload.get("prompt")
        model = payload.get("model")
        temperature = float(payload.get("temperature", 1.0))
        max_tokens = int(payload.get("max_tokens", 64))
        stream = bool(payload.get("stream", False))
        n = int(payload.get("n", 1))
        ignore_eos = bool(payload.get("ignore_eos", False))

        if messages is None and prompt is None:
            raise ValueError("Either 'messages' or 'prompt' is required")

        sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            ignore_eos=ignore_eos,
        )
        input_mode = "chat" if messages is not None else "prompt"

        return IncomingRequest(
            request_id=f"chatcmpl-{uuid.uuid4().hex}",
            prompt=prompt,
            messages=messages,
            sampling_params=sampling_params,
            stream=stream,
            n=n,
            model=model,
            input_mode=input_mode,
            created_ts=int(time.time()),
            reply_envelope=reply_envelope,
        )

    def _format_stream_chunk(self, out: StreamingOutput) -> dict[str, Any]:
        if out.error:
            return {"error": {"message": out.error, "type": "server_error"}}

        if out.input_mode == "chat":
            return {
                "id": out.request_id,
                "object": "chat.completion.chunk",
                "created": out.created_ts,
                "model": out.model,
                "choices": [
                    {
                        "index": out.index,
                        "delta": {} if out.finished else {"content": out.text},
                        "finish_reason": "stop" if out.finished else None,
                        "speculative": self._speculative_payload(out.proposed, out.accepted),
                    }
                ],
            }

        return {
            "id": out.request_id,
            "object": "text.completion.chunk",
            "created": out.created_ts,
            "model": out.model,
            "choices": [
                {
                    "index": out.index,
                    "text": out.text,
                    "finish_reason": "stop" if out.finished else None,
                    "speculative": self._speculative_payload(out.proposed, out.accepted),
                }
            ],
        }

    def _format_final_response(self, out: FinalOutput) -> dict[str, Any]:
        if out.error:
            return {"error": {"message": out.error, "type": "server_error"}}

        if out.input_mode == "chat":
            choices = [
                {
                    "index": i,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                    "speculative": self._speculative_payload(out.proposed_list[i], out.accepted_list[i]),
                }
                for i, text in enumerate(out.texts)
            ]
            return {
                "id": out.request_id,
                "object": "chat.completion",
                "created": out.created_ts,
                "model": out.model,
                "choices": choices,
                "usage": {
                    "prompt_tokens": out.prompt_tokens,
                    "completion_tokens": out.completion_tokens,
                    "total_tokens": out.total_tokens,
                    "speculative": self._speculative_payload(sum(out.proposed_list), sum(out.accepted_list)),
                },
            }

        choices = [
            {
                "index": i,
                "text": text,
                "finish_reason": "stop",
                "speculative": self._speculative_payload(out.proposed_list[i], out.accepted_list[i]),
            }
            for i, text in enumerate(out.texts)
        ]
        return {
            "id": out.request_id,
            "object": "text.completion",
            "created": out.created_ts,
            "model": out.model,
            "choices": choices,
            "usage": {
                "prompt_tokens": out.prompt_tokens,
                "completion_tokens": out.completion_tokens,
                "total_tokens": out.total_tokens,
                "speculative": self._speculative_payload(sum(out.proposed_list), sum(out.accepted_list)),
            },
        }

    def run(self) -> None:
        context = zmq.Context()
        socket = context.socket(zmq.ROUTER)
        socket.setsockopt(zmq.LINGER, 0)
        socket.bind(self.endpoint)

        self.engine.start_background()
        print(f"🚀 ZMQ server running on {self.endpoint}")

        poller = zmq.Poller()
        poller.register(socket, zmq.POLLIN)

        try:
            while self._running:
                events = dict(poller.poll(timeout=5))

                if socket in events:
                    frames = socket.recv_multipart()
                    reply_envelope = tuple(frames[:-1])
                    raw = frames[-1]
                    try:
                        payload = json.loads(raw.decode("utf-8"))
                        op = payload.get("op", "generate")

                        if op == "healthz":
                            socket.send_multipart([*reply_envelope, json.dumps({"status": "ok"}).encode("utf-8")])
                            continue

                        if op != "generate":
                            raise ValueError(f"Unsupported op: {op}")

                        request = self._parse_generation_request(payload, reply_envelope)
                        self.engine.add_serving_request(request)
                    except Exception as exc:
                        error = self._error_response(str(exc))
                        socket.send_multipart([*reply_envelope, json.dumps(error, ensure_ascii=False).encode("utf-8")])

                outputs = self.engine.get_outputs(max_items=128)
                for out in outputs:
                    if isinstance(out, StreamingOutput):
                        payload = self._format_stream_chunk(out)
                    else:
                        payload = self._format_final_response(out)
                    socket.send_multipart([
                        *out.reply_envelope,
                        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    ])

        except KeyboardInterrupt:
            print("Server stopping...")
        finally:
            self._running = False
            self.engine.stop()
            socket.close(0)
            context.term()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="nanoVLLM ZMQ server")
    parser.add_argument("--model", type=str, required=True, help="Path to the HF model directory")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)

    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--data-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-ids", type=str, default=None, help="Comma-separated physical GPU ids, e.g. 0,1,2,3")
    parser.add_argument("--base-dist-port", type=int, default=2333)
    parser.add_argument("--enable-chunked-prefill", action="store_true")
    parser.add_argument("--max-num-partial-prefills", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--speculative-model", type=str, default=None)
    parser.add_argument("--num-speculative-tokens", type=int, default=0)

    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--batch-timeout-ms", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    engine_kwargs: dict[str, Any] = {
        "tensor_parallel_size": args.tensor_parallel_size,
        "data_parallel_size": args.data_parallel_size,
        "base_dist_port": args.base_dist_port,
        "enable_chunked_prefill": args.enable_chunked_prefill,
        "max_num_partial_prefills": args.max_num_partial_prefills,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enforce_eager": args.enforce_eager,
    }
    if args.gpu_ids:
        engine_kwargs["gpu_ids"] = [int(x) for x in args.gpu_ids.split(",") if x.strip() != ""]

    if args.speculative_model:
        engine_kwargs["speculative_model"] = args.speculative_model
        engine_kwargs["num_speculative_tokens"] = args.num_speculative_tokens

    server = NanoServer(
        args.model,
        host=args.host,
        port=args.port,
        max_batch_size=args.max_batch_size,
        batch_timeout_ms=args.batch_timeout_ms,
        **engine_kwargs,
    )
    server.run()


if __name__ == "__main__":
    main()
