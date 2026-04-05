from __future__ import annotations

import re
from dataclasses import dataclass


UNICODE_TRANSLATION = str.maketrans(
    {
        "×": "*",
        "÷": "/",
        "−": "-",
        "–": "-",
        "—": "-",
        "＋": "+",
        "／": "/",
        "＊": "*",
    }
)


@dataclass
class NormalizedEquation:
    raw_text: str
    normalized_text: str
    equation_text: str
    had_answer_tag: bool


def normalize_output_text(text: str) -> str:
    normalized = text.translate(UNICODE_TRANSLATION)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    return normalized.strip()


def _strip_known_prefixes(text: str) -> str:
    prefixes = ("answer:", "equation:", "final answer:", "output:")
    lowered = text.lower()
    for prefix in prefixes:
        if lowered.startswith(prefix):
            return text[len(prefix) :].strip()
    return text.strip()


def extract_equation(text: str) -> NormalizedEquation:
    normalized = normalize_output_text(text)
    answer_matches = re.findall(r"<answer>(.*?)</answer>", normalized, flags=re.IGNORECASE | re.DOTALL)
    had_answer_tag = bool(answer_matches)
    if answer_matches:
        candidate = answer_matches[-1].strip()
    else:
        lines = [line.strip() for line in normalized.splitlines() if line.strip()]
        candidate = ""
        for line in reversed(lines):
            if any(char.isdigit() for char in line) and any(op in line for op in "+-*/="):
                candidate = line
                break
        if not candidate and lines:
            candidate = lines[-1]
    candidate = _strip_known_prefixes(candidate)
    candidate = candidate.strip("` ")
    candidate = re.sub(r"\s+", " ", candidate)
    return NormalizedEquation(
        raw_text=text,
        normalized_text=normalized,
        equation_text=candidate,
        had_answer_tag=had_answer_tag,
    )
