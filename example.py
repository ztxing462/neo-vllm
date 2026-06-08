from __future__ import annotations

import argparse
import os


def build_prompt(tokenizer, user_prompt: str, use_chat_template: bool) -> str:
    if not use_chat_template:
        return user_prompt
    messages = [{"role": "user", "content": user_prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def default_prompts(long_prompt_repeat: int) -> list[str]:
    return [
        "Introduce yourself in three concise sentences.",
        "List all prime numbers within 100.",
        (
            "This is a very long prompt that will definitely need chunked prefill. "
            * max(long_prompt_repeat, 1)
        )
        + "Introduce yourself.",
    ]


def resolve_runtime_limits(
    tokenizer,
    prompts: list[str],
    max_tokens: int,
    max_model_len: int,
    max_num_batched_tokens: int,
) -> tuple[int, int, int]:
    prompt_lengths = [
        len(tokenizer.encode(prompt, add_special_tokens=False))
        for prompt in prompts
    ]
    longest_prompt_tokens = max(prompt_lengths) if prompt_lengths else 0
    required_model_len = longest_prompt_tokens + max_tokens
    resolved_max_model_len = max(max_model_len, required_model_len)
    resolved_max_num_batched_tokens = max(
        max_num_batched_tokens,
        resolved_max_model_len,
    )
    return longest_prompt_tokens, resolved_max_model_len, resolved_max_num_batched_tokens


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Runnable local example for nano-vllm-plus generation."
    )
    parser.add_argument("--model", required=True, help="Path to the main model directory.")
    parser.add_argument(
        "--speculative-model",
        default=None,
        help="Optional draft model path for speculative decoding.",
    )
    parser.add_argument("--num-speculative-tokens", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--max-num-batched-tokens", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--gpu-id", default="", help="Optional CUDA_VISIBLE_DEVICES value.")
    parser.add_argument("--long-prompt-repeat", type=int, default=70)
    parser.add_argument(
        "--disable-chunked-prefill",
        action="store_true",
        help="Disable chunked prefill in the example.",
    )
    parser.add_argument(
        "--raw-prompt",
        action="store_true",
        help="Skip tokenizer chat template formatting.",
    )
    parser.add_argument(
        "--prompt",
        action="append",
        default=[],
        help="User prompt. Pass multiple times to override the built-in examples.",
    )
    parser.add_argument("--print-prompt", action="store_true")
    args = parser.parse_args()
    if args.num_speculative_tokens < 0:
        parser.error("--num-speculative-tokens must be >= 0")
    if args.speculative_model is None and args.num_speculative_tokens != 5:
        parser.error(
            "--num-speculative-tokens only applies when --speculative-model is set."
        )
    return args


def main() -> int:
    args = parse_args()

    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing dependency: transformers. Install the runtime environment "
            "before running example.py."
        ) from exc

    try:
        from nanovllm import LLM, SamplingParams
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing dependency: nanovllm or one of its runtime dependencies. "
            "Install the project environment before running example.py."
        ) from exc

    if args.gpu_id:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id

    model_path = os.path.expanduser(args.model)
    speculative_model = (
        os.path.expanduser(args.speculative_model)
        if args.speculative_model
        else None
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=True,
        trust_remote_code=True,
    )

    raw_prompts = args.prompt or default_prompts(args.long_prompt_repeat)
    prompts = [
        build_prompt(tokenizer, prompt, use_chat_template=not args.raw_prompt)
        for prompt in raw_prompts
    ]
    (
        longest_prompt_tokens,
        resolved_max_model_len,
        resolved_max_num_batched_tokens,
    ) = resolve_runtime_limits(
        tokenizer,
        prompts,
        args.max_tokens,
        args.max_model_len,
        args.max_num_batched_tokens,
    )

    print(f"model={model_path}")
    print(f"speculative_model={speculative_model}")
    print(f"num_prompts={len(prompts)}")
    print(f"longest_prompt_tokens={longest_prompt_tokens}")
    print(
        "runtime_config="
        f"max_model_len={resolved_max_model_len}, "
        f"max_num_batched_tokens={resolved_max_num_batched_tokens}, "
        f"chunked_prefill={not args.disable_chunked_prefill}, "
        f"speculative={speculative_model is not None}"
    )

    llm = None
    try:
        llm = LLM(
            model_path,
            enforce_eager=True,
            tensor_parallel_size=1,
            data_parallel_size=1,
            max_model_len=resolved_max_model_len,
            max_num_batched_tokens=resolved_max_num_batched_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enable_chunked_prefill=not args.disable_chunked_prefill,
            speculative_model=speculative_model,
            num_speculative_tokens=(
                args.num_speculative_tokens if speculative_model else 0
            ),
        )

        sampling_params = SamplingParams(
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        outputs = llm.generate(prompts, sampling_params, use_tqdm=False)

        total_proposed = 0
        total_accepted = 0
        for idx, (prompt, output) in enumerate(zip(prompts, outputs), start=1):
            print(f"\n=== prompt {idx} ===")
            if args.print_prompt:
                print(f"Prompt: {prompt}")
            print(f"Completion: {output['text']!r}")
            total_proposed += int(output.get("proposed", 0))
            total_accepted += int(output.get("accepted", 0))

        if total_proposed > 0:
            accept_rate = total_accepted / total_proposed
            print(
                f"\nspeculative_acceptance_rate={accept_rate:.4f} "
                f"({total_accepted}/{total_proposed})"
            )
        else:
            print("\nspeculative decoding disabled or no speculative tokens proposed.")
    finally:
        if llm is not None:
            llm.exit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
