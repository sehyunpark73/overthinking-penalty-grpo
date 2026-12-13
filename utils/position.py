from bisect import bisect_right
import re

NUMBER_PATTERN = r"(?<![\d.])\d+(?:,\d{3})*(?:\.\d+)?(?!\d)"


def _find_answer_offset(
    text: str,
    answer: int,
) -> int | None:
    for match in re.finditer(NUMBER_PATTERN, text):
        if float(match.group().replace(",", "")) == answer:
            return match.start()
    return None


def has_answer(
    text: str,
    answer: int,
) -> bool:
    return _find_answer_offset(text, answer) is not None


def find_answer_position(
    reasoning: str,
    token_end_offsets: list[int],
    answer: int,
) -> int | None:
    answer_offset = _find_answer_offset(reasoning, answer)
    if answer_offset is None:
        return None
    return bisect_right(token_end_offsets, answer_offset)
