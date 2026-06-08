from __future__ import annotations

import queue
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional

from nanovllm.engine.protocol import EngineStepOutput
from nanovllm.sampling_params import SamplingParams


@dataclass(slots=True)
class IncomingRequest:
    """网络层提交给在线引擎的请求。"""

    request_id: str
    sampling_params: SamplingParams
    prompt: Optional[str | list[int]] = None
    messages: Optional[list[dict[str, Any]]] = None
    stream: bool = False
    n: int = 1
    model: Optional[str] = None
    input_mode: str = "chat"  # chat | prompt
    created_ts: int = field(default_factory=lambda: int(time.time()))
    reply_envelope: tuple[bytes, ...] = field(default_factory=tuple)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StreamingOutput:
    request_id: str
    text: str
    finished: bool
    index: int
    created_ts: int
    model: str
    input_mode: str
    proposed: int = 0
    accepted: int = 0
    reply_envelope: tuple[bytes, ...] = field(default_factory=tuple)
    error: Optional[str] = None


@dataclass(slots=True)
class FinalOutput:
    request_id: str
    texts: list[str]
    token_ids_list: list[list[int]]
    proposed_list: list[int]
    accepted_list: list[int]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    created_ts: int
    model: str
    input_mode: str
    reply_envelope: tuple[bytes, ...] = field(default_factory=tuple)
    error: Optional[str] = None


@dataclass(slots=True)
class _ChoiceState:
    seq_id: int
    request_id: str
    index: int
    stream: bool
    created_ts: int
    model: str
    input_mode: str
    reply_envelope: tuple[bytes, ...]
    token_ids: list[int] = field(default_factory=list)
    emitted_text: str = ""
    proposed: int = 0
    accepted: int = 0


@dataclass(slots=True)
class _RequestState:
    request: IncomingRequest
    prompt_tokens: int
    model: str
    pending_choices: int
    texts_by_index: dict[int, str] = field(default_factory=dict)
    token_ids_by_index: dict[int, list[int]] = field(default_factory=dict)
    proposed_by_index: dict[int, int] = field(default_factory=dict)
    accepted_by_index: dict[int, int] = field(default_factory=dict)


if TYPE_CHECKING:
    from nanovllm.engine.llm_engine import LLMEngine


class OnlineEngine:
    """
    面向 ZMQ online serving 的在线引擎：
    - 持有一个常驻 LLMEngine，而不是每批次 generate 一次
    - 连续接收请求并直接加入底层 scheduler，形成 continuous batching
    - 基于 step_incremental() 输出真正的增量 token
    """

    def __init__(
        self,
        model_path: str,
        *,
        max_batch_size: int = 8,
        batch_timeout_ms: int = 5,
        engine_factory: Optional[Callable[..., object]] = None,
        idle_timeout_s: float = 0.1,
        **engine_kwargs: Any,
    ):
        self.model_path = model_path
        self.engine_kwargs = engine_kwargs
        self.max_batch_size = max(1, int(max_batch_size))
        self.batch_timeout_ms = max(0, int(batch_timeout_ms))
        self.idle_timeout_s = max(0.001, float(idle_timeout_s))
        self.engine_factory = engine_factory

        self._request_queue: queue.Queue[IncomingRequest | object] = queue.Queue()
        self._output_queue: queue.Queue[StreamingOutput | FinalOutput] = queue.Queue()
        self._stop_event = threading.Event()
        self._startup_event = threading.Event()
        self._ready = False
        self._startup_error: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        self._engine: Optional[LLMEngine] = None
        self._sentinel = object()

        self._choices_by_seq_id: dict[int, _ChoiceState] = {}
        self._requests_by_id: dict[str, _RequestState] = {}

    def start_background(self, wait_ready: bool = False, timeout: Optional[float] = None) -> None:
        if self._thread is None:
            self._startup_event.clear()
            self._ready = False
            self._startup_error = None
            self._thread = threading.Thread(target=self._run_loop, name="nano-online-engine", daemon=True)
            self._thread.start()
        if wait_ready:
            finished = self._startup_event.wait(timeout=timeout)
            if not finished:
                raise TimeoutError(f"OnlineEngine startup timed out after {timeout}s")
            if self._startup_error:
                raise RuntimeError(self._startup_error)

    def is_ready(self) -> bool:
        return self._ready and self._startup_error is None and self._thread is not None

    def get_startup_error(self) -> Optional[str]:
        return self._startup_error

    def stop(self) -> None:
        self._stop_event.set()
        self._request_queue.put(self._sentinel)
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None
        self._ready = False

    def add_serving_request(self, request: IncomingRequest) -> None:
        self._request_queue.put(request)

    def add_request(self, request: IncomingRequest) -> None:
        self.add_serving_request(request)

    def get_outputs(self, max_items: int = 128, timeout: float = 0.0) -> list[StreamingOutput | FinalOutput]:
        outputs: list[StreamingOutput | FinalOutput] = []
        if max_items <= 0:
            return outputs

        try:
            if timeout and timeout > 0:
                outputs.append(self._output_queue.get(timeout=timeout))
            else:
                outputs.append(self._output_queue.get_nowait())
        except queue.Empty:
            return outputs

        while len(outputs) < max_items:
            try:
                outputs.append(self._output_queue.get_nowait())
            except queue.Empty:
                break
        return outputs

    def _run_loop(self) -> None:
        engine: Optional[object] = None
        try:
            engine_factory = self.engine_factory
            if engine_factory is None:
                from nanovllm.engine.llm_engine import LLMEngine
                engine_factory = LLMEngine
            engine = engine_factory(self.model_path, **self.engine_kwargs)
            self._engine = engine
            self._ready = True
            self._startup_event.set()

            while not self._stop_event.is_set():
                idle = not engine.has_unfinished_requests() and not self._choices_by_seq_id
                self._admit_requests(engine, block_if_idle=idle)

                if engine.has_unfinished_requests():
                    step_outputs, _ = engine.step_incremental()
                    self._handle_step_outputs(engine, step_outputs)
                elif idle:
                    continue
                else:
                    time.sleep(0.001)
        except Exception:
            error = traceback.format_exc(limit=12)
            self._startup_error = error
            self._ready = False
            self._startup_event.set()
            self._fail_all_pending(error)
        finally:
            if engine is not None:
                try:
                    engine.exit()
                except Exception:
                    pass
            self._engine = None
            if not self._startup_event.is_set():
                self._startup_event.set()
            self._ready = False

    def _admit_requests(self, engine, *, block_if_idle: bool) -> int:
        staged: list[IncomingRequest] = []

        def _normalize(item: IncomingRequest | object | None) -> Optional[IncomingRequest]:
            if item is None:
                return None
            if item is self._sentinel:
                self._request_queue.put(self._sentinel)
                self._stop_event.set()
                return None
            assert isinstance(item, IncomingRequest)
            return item

        first: Optional[IncomingRequest] = None
        if block_if_idle:
            try:
                first = _normalize(self._request_queue.get(timeout=self.idle_timeout_s))
            except queue.Empty:
                return 0
        else:
            try:
                first = _normalize(self._request_queue.get_nowait())
            except queue.Empty:
                return 0

        if first is None:
            return 0
        staged.append(first)

        deadline = time.perf_counter() + self.batch_timeout_ms / 1000.0
        while len(staged) < self.max_batch_size:
            try:
                if block_if_idle:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    item = self._request_queue.get(timeout=remaining)
                else:
                    item = self._request_queue.get_nowait()
            except queue.Empty:
                break
            req = _normalize(item)
            if req is not None:
                staged.append(req)

        admitted = 0
        for request in staged:
            try:
                self._submit_request(engine, request)
                admitted += 1
            except Exception as exc:
                tb = traceback.format_exc(limit=8)
                self._emit_error(request, f"{type(exc).__name__}: {exc}{tb}")
        return admitted

    def _build_prompt_token_ids(self, engine, request: IncomingRequest) -> tuple[list[int], int]:
        if request.prompt is not None:
            if isinstance(request.prompt, list):
                token_ids = list(request.prompt)
            else:
                token_ids = list(engine.tokenizer.encode(request.prompt))
            return token_ids, len(token_ids)

        if request.messages:
            try:
                prompt_text = engine.tokenizer.apply_chat_template(
                    request.messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                prompt_text = engine.tokenizer.apply_chat_template(
                    request.messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            token_ids = list(engine.tokenizer.encode(prompt_text))
            return token_ids, len(token_ids)

        raise ValueError("Either 'prompt' or 'messages' must be provided")

    def _resolve_model_name(self, engine, request: IncomingRequest) -> str:
        return request.model or getattr(engine.tokenizer, "name_or_path", "unknown-model")

    def _submit_request(self, engine, request: IncomingRequest) -> None:
        prompt_token_ids, prompt_tokens = self._build_prompt_token_ids(engine, request)
        model_name = self._resolve_model_name(engine, request)
        copies = max(1, int(request.n))

        request_state = _RequestState(
            request=request,
            prompt_tokens=prompt_tokens,
            model=model_name,
            pending_choices=copies,
        )
        self._requests_by_id[request.request_id] = request_state

        for choice_index in range(copies):
            seq_id = engine.add_request(list(prompt_token_ids), request.sampling_params)
            self._choices_by_seq_id[seq_id] = _ChoiceState(
                seq_id=seq_id,
                request_id=request.request_id,
                index=choice_index,
                stream=request.stream,
                created_ts=request.created_ts,
                model=model_name,
                input_mode=request.input_mode,
                reply_envelope=request.reply_envelope,
            )

    def _decode_incremental_text(self, engine, choice: _ChoiceState) -> str:
        full_text = engine.tokenizer.decode(choice.token_ids, skip_special_tokens=True)
        if full_text.startswith(choice.emitted_text):
            delta = full_text[len(choice.emitted_text):]
        else:
            delta = full_text
        choice.emitted_text = full_text
        return delta

    def _handle_step_outputs(self, engine, step_outputs: list[EngineStepOutput]) -> None:
        for output in step_outputs:
            choice = self._choices_by_seq_id.get(output.seq_id)
            if choice is None:
                continue
            request_state = self._requests_by_id.get(choice.request_id)
            if request_state is None:
                continue

            if output.new_token_ids:
                choice.token_ids.extend(output.new_token_ids)
                choice.proposed = output.proposed
                choice.accepted = output.accepted
                if choice.stream:
                    delta_text = self._decode_incremental_text(engine, choice)
                    if delta_text:
                        self._output_queue.put(
                            StreamingOutput(
                                request_id=choice.request_id,
                                text=delta_text,
                                finished=False,
                                index=choice.index,
                                created_ts=choice.created_ts,
                                model=choice.model,
                                input_mode=choice.input_mode,
                                proposed=choice.proposed,
                                accepted=choice.accepted,
                                reply_envelope=choice.reply_envelope,
                            )
                        )

            if not output.finished:
                continue

            final_token_ids = list(output.full_token_ids or choice.token_ids)
            choice.token_ids = final_token_ids
            final_text = engine.tokenizer.decode(final_token_ids, skip_special_tokens=True)
            request_state.texts_by_index[choice.index] = final_text
            request_state.token_ids_by_index[choice.index] = final_token_ids
            request_state.proposed_by_index[choice.index] = choice.proposed
            request_state.accepted_by_index[choice.index] = choice.accepted

            if choice.stream:
                tail_text = ""
                if final_text.startswith(choice.emitted_text):
                    tail_text = final_text[len(choice.emitted_text):]
                    choice.emitted_text = final_text
                elif final_text != choice.emitted_text:
                    tail_text = final_text
                    choice.emitted_text = final_text
                if tail_text:
                    self._output_queue.put(
                        StreamingOutput(
                            request_id=choice.request_id,
                            text=tail_text,
                            finished=False,
                            index=choice.index,
                            created_ts=choice.created_ts,
                            model=choice.model,
                            input_mode=choice.input_mode,
                            proposed=choice.proposed,
                            accepted=choice.accepted,
                            reply_envelope=choice.reply_envelope,
                        )
                    )
                self._output_queue.put(
                    StreamingOutput(
                        request_id=choice.request_id,
                        text="",
                        finished=True,
                        index=choice.index,
                        created_ts=choice.created_ts,
                        model=choice.model,
                        input_mode=choice.input_mode,
                        proposed=choice.proposed,
                        accepted=choice.accepted,
                        reply_envelope=choice.reply_envelope,
                    )
                )

            request_state.pending_choices -= 1
            del self._choices_by_seq_id[output.seq_id]

            if request_state.pending_choices == 0:
                if not request_state.request.stream:
                    ordered_indices = sorted(request_state.texts_by_index)
                    texts = [request_state.texts_by_index[i] for i in ordered_indices]
                    token_ids_list = [request_state.token_ids_by_index[i] for i in ordered_indices]
                    proposed_list = [request_state.proposed_by_index.get(i, 0) for i in ordered_indices]
                    accepted_list = [request_state.accepted_by_index.get(i, 0) for i in ordered_indices]
                    completion_tokens = sum(len(token_ids) for token_ids in token_ids_list)
                    self._output_queue.put(
                        FinalOutput(
                            request_id=request_state.request.request_id,
                            texts=texts,
                            token_ids_list=token_ids_list,
                            proposed_list=proposed_list,
                            accepted_list=accepted_list,
                            prompt_tokens=request_state.prompt_tokens,
                            completion_tokens=completion_tokens,
                            total_tokens=request_state.prompt_tokens + completion_tokens,
                            created_ts=request_state.request.created_ts,
                            model=request_state.model,
                            input_mode=request_state.request.input_mode,
                            reply_envelope=request_state.request.reply_envelope,
                        )
                    )
                del self._requests_by_id[choice.request_id]

    def _emit_error(self, request: IncomingRequest, error: str) -> None:
        model_name = request.model or "unknown-model"
        if request.stream:
            copies = max(1, int(request.n))
            for index in range(copies):
                self._output_queue.put(
                    StreamingOutput(
                        request_id=request.request_id,
                        text="",
                        finished=True,
                        index=index,
                        created_ts=request.created_ts,
                        model=model_name,
                        input_mode=request.input_mode,
                        proposed=0,
                        accepted=0,
                        reply_envelope=request.reply_envelope,
                        error=error,
                    )
                )
            return

        self._output_queue.put(
            FinalOutput(
                request_id=request.request_id,
                texts=[],
                token_ids_list=[],
                proposed_list=[],
                accepted_list=[],
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                created_ts=request.created_ts,
                model=model_name,
                input_mode=request.input_mode,
                reply_envelope=request.reply_envelope,
                error=error,
            )
        )

    def _fail_all_pending(self, error: str) -> None:
        pending_requests = list(self._requests_by_id.values())
        self._choices_by_seq_id.clear()
        self._requests_by_id.clear()
        for request_state in pending_requests:
            self._emit_error(request_state.request, error)
