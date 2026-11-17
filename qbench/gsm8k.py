"""GSM8K test split: download once, verify, and grade model answers.

The quality check exists so a speedup is never reported without showing what it cost. Every
variant answers the same questions with greedy decoding, so results can be compared question by
question (see :func:`qbench.stats.mcnemar`).
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
# Pinned so a silently changed upstream file can't move the accuracy numbers.
SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
TEST_SIZE = 1319

SYSTEM_PROMPT = (
    "Solve the math word problem. Think step by step, then end with a final line of the form "
    "'The answer is N' where N is a number."
)


@dataclass(frozen=True)
class Problem:
    index: int
    question: str
    answer: str  # the gold number, normalized


def _normalize_number(text: str) -> str | None:
    text = text.replace(",", "").replace("$", "").strip().rstrip(".")
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if value.is_integer():
        return str(int(value))
    return repr(round(value, 6)).rstrip("0").rstrip(".")


def gold_answer(solution: str) -> str:
    """GSM8K solutions end with '#### <number>'."""
    if "####" not in solution:
        raise ValueError("solution has no '####' answer line")
    number = _normalize_number(solution.rsplit("####", 1)[1])
    if number is None:
        raise ValueError(f"unparseable gold answer: {solution.rsplit('####', 1)[1]!r}")
    return number


_NUMBER = r"-?\$?\d[\d,]*(?:\.\d+)?"
_ANSWER_IS = re.compile(r"answer is[:\s]*\**\s*(" + _NUMBER + ")", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{\s*(" + _NUMBER + r")\s*\}")
_ANY_NUMBER = re.compile(_NUMBER)


def extract_answer(output: str) -> str | None:
    """The model's final numeric answer, or None if it gave none.

    Preference order: the last 'The answer is N', then the last \\boxed{N}, then the last number
    anywhere. The fallback keeps a correct answer in an odd format from being marked wrong, which
    would make a quantized model look worse than it is.
    """
    for pattern in (_ANSWER_IS, _BOXED):
        matches = pattern.findall(output)
        if matches:
            return _normalize_number(matches[-1])
    matches = _ANY_NUMBER.findall(output)
    return _normalize_number(matches[-1]) if matches else None


def is_correct(output: str, gold: str) -> bool:
    return extract_answer(output) == gold


def parse_jsonl(text: str) -> list[Problem]:
    problems = []
    for i, line in enumerate(line for line in text.splitlines() if line.strip()):
        row = json.loads(line)
        problems.append(Problem(index=i, question=row["question"], answer=gold_answer(row["answer"])))
    return problems


def load(cache_dir: Path, limit: int | None = None) -> list[Problem]:
    """The GSM8K test split, downloaded on first use and checked against a pinned SHA-256."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "gsm8k_test.jsonl"
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:  # noqa: S310 (fixed https URL)
            data = response.read()
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise ValueError(f"{path} has sha256 {digest}, expected {SHA256}; delete it to re-download")
    problems = parse_jsonl(data.decode("utf-8"))
    if len(problems) != TEST_SIZE:
        raise ValueError(f"expected {TEST_SIZE} problems, found {len(problems)}")
    return problems[:limit] if limit else problems


def chat_messages(problem: Problem) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": problem.question},
    ]
