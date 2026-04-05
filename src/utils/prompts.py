from __future__ import annotations

from typing import Any


def build_messages(nums: list[int], target: int, variant: str) -> list[dict[str, str]]:
    nums_text = ", ".join(str(num) for num in nums)
    if variant == "answer_only_v1":
        system = (
            "You are a careful Countdown solver. Use only the provided numbers at most once "
            "and only +, -, *, /. Return only the final arithmetic expression with no extra text."
        )
        user = (
            f"Numbers: [{nums_text}]\n"
            f"Target: {target}\n"
            "Return only one arithmetic expression that evaluates exactly to the target."
        )
    elif variant == "reason_then_answer_v1":
        system = (
            "You are a careful Countdown solver. Reason briefly, then provide the final "
            "expression inside <answer> tags."
        )
        user = (
            f"Using the numbers [{nums_text}], create an equation that equals {target}. "
            "Use only +, -, *, / and use each provided number at most once. "
            "Think inside <think> tags and put only the final expression in <answer> tags."
        )
    elif variant == "dataset_native_v1":
        system = (
            "You are a helpful assistant. You first think about the reasoning process in the "
            "mind and then provide the user with the answer."
        )
        user = (
            f"Using the numbers [{nums_text}], create an equation that equals {target}. "
            "You can use basic arithmetic operations (+, -, *, /) and each number can only be "
            "used once. Show your work in <think> </think> tags. And return the final equation "
            "and answer in <answer> </answer> tags."
        )
    else:
        raise ValueError(f"Unknown prompt variant: {variant}")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def fallback_render_chat(messages: list[dict[str, Any]], add_generation_prompt: bool = True) -> str:
    chunks: list[str] = []
    for message in messages:
        role = str(message["role"]).upper()
        content = str(message["content"]).strip()
        chunks.append(f"{role}: {content}")
    if add_generation_prompt:
        chunks.append("ASSISTANT:")
    return "\n\n".join(chunks)
