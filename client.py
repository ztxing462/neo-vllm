from __future__ import annotations

import argparse
import json
import sys
import uuid
from typing import Any, Dict, List

import zmq


def _recv_json(socket: zmq.Socket) -> Dict[str, Any]:
    msg = socket.recv()
    return json.loads(msg.decode("utf-8"))


def non_streaming_request(endpoint: str, messages: List[Dict[str, str]], model: str, **kwargs: Any) -> None:
    context = zmq.Context.instance()
    socket = context.socket(zmq.DEALER)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.IDENTITY, f"client-{uuid.uuid4().hex}".encode("utf-8"))
    socket.connect(endpoint)

    payload = {"messages": messages, "model": model, "op": "generate"}
    payload.update(kwargs)
    socket.send(json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    resp = _recv_json(socket)
    print(json.dumps(resp, ensure_ascii=False, indent=2))
    socket.close(0)


def streaming_request(endpoint: str, messages: List[Dict[str, str]], model: str, **kwargs: Any) -> None:
    context = zmq.Context.instance()
    socket = context.socket(zmq.DEALER)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.IDENTITY, f"client-{uuid.uuid4().hex}".encode("utf-8"))
    socket.connect(endpoint)

    payload = {"messages": messages, "model": model, "stream": True, "op": "generate"}
    payload.update(kwargs)
    socket.send(json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    while True:
        event = _recv_json(socket)
        if "error" in event:
            print(json.dumps(event, ensure_ascii=False, indent=2))
            break

        choices = event.get("choices", [])
        if not choices:
            continue

        choice = choices[0]
        delta = choice.get("delta", {})
        content = delta.get("content", "")
        if content:
            sys.stdout.write(content)
            sys.stdout.flush()

        if choice.get("finish_reason") is not None:
            print()
            break

    socket.close(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Client for nanoVLLM ZMQ server")
    parser.add_argument("--endpoint", type=str, default="tcp://localhost:8000")
    parser.add_argument("--model", type=str, default="local-model")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--message", type=str, default="Introduce yourself")
    args = parser.parse_args()

    messages = [{"role": "user", "content": args.message}]

    if args.stream:
        streaming_request(
            args.endpoint,
            messages,
            args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
    else:
        non_streaming_request(
            args.endpoint,
            messages,
            args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )


if __name__ == "__main__":
    main()
