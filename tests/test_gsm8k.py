import json

import pytest

from qbench import gsm8k


@pytest.mark.parametrize(
    "output, expected",
    [
        ("So 3 + 4 = 7.\nThe answer is 7", "7"),
        ("The answer is: $1,250.", "1250"),
        ("The answer is **18**", "18"),
        ("The answer is -3", "-3"),
        ("The answer is 2.50", "2.5"),
        ("First 5, then 9. Final: \\boxed{42}", "42"),
        ("I think the answer is 12. Wait, recheck: the answer is 14", "14"),
        ("She has 20 apples and eats 3, leaving 17", "17"),
        ("I don't know", None),
        ("The answer is 18.0", "18"),
    ],
)
def test_extract_answer(output, expected):
    assert gsm8k.extract_answer(output) == expected


def test_gold_answer():
    assert gsm8k.gold_answer("Step one <<2*3=6>>6\n#### 1,000") == "1000"
    with pytest.raises(ValueError):
        gsm8k.gold_answer("no answer line")


def test_is_correct_compares_normalized_numbers():
    assert gsm8k.is_correct("The answer is $18.00", "18")
    assert not gsm8k.is_correct("The answer is 19", "18")


def test_parse_jsonl_and_messages():
    text = "\n".join(
        json.dumps({"question": f"q{i}", "answer": f"work\n#### {i}"}) for i in range(3)
    )
    problems = gsm8k.parse_jsonl(text + "\n\n")
    assert [p.answer for p in problems] == ["0", "1", "2"]
    assert [p.index for p in problems] == [0, 1, 2]
    messages = gsm8k.chat_messages(problems[1])
    assert messages[0]["role"] == "system" and messages[1] == {"role": "user", "content": "q1"}


def test_load_rejects_a_tampered_file(tmp_path):
    (tmp_path / "gsm8k_test.jsonl").write_text(json.dumps({"question": "q", "answer": "#### 1"}))
    with pytest.raises(ValueError, match="sha256"):
        gsm8k.load(tmp_path)
