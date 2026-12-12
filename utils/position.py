from bisect import bisect_right
import re

from transformers import PreTrainedTokenizerBase

from utils.score import OVERTHINKING_WORDS, WORD_PATTERN
from utils.tokenize import decode_reasoning
from utils.type import Result

NUMBER_PATTERN = r"(?<![\d.])\d+(?:,\d{3})*(?:\.\d+)?(?!\d)"
SENTENCE_PATTERN = r"(?:^|[.?!:]\s)[\s*\-\d.)(\"'_#>]*([A-Za-z])"
FORMAT_PATTERN = r"answer:|format|instruction|constraint|last line|final line|by itself|prompt"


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


def find_answer_positions(
    results: list[Result],
    problems: dict[str, list],
    tokenizer: PreTrainedTokenizerBase,
) -> tuple[list[int], list[list[tuple[str, list[int]]]], list[list[int]]]:
    problem_indices = []
    all_decodings = [[] for _ in results]
    all_answer_positions = [[] for _ in results]
    for problem_index, (question, answer) in enumerate(zip(problems["questions"], problems["answers"])):
        if not all([result["is_corrects"][problem_index] for result in results]):
            continue
        if has_answer(question, answer):
            continue
        decodings = [decode_reasoning(result["completion_ids"][problem_index], result["reasoning_lens"][problem_index], tokenizer) for result in results]
        answer_positions = [find_answer_position(reasoning, token_end_offsets, answer) for reasoning, token_end_offsets in decodings]
        if None in answer_positions:
            continue
        problem_indices.append(problem_index)
        for result_index, (decoding, answer_position) in enumerate(zip(decodings, answer_positions)):
            all_decodings[result_index].append(decoding)
            all_answer_positions[result_index].append(answer_position)
    return problem_indices, all_decodings, all_answer_positions


def find_word_positions(
    reasoning: str,
    token_end_offsets: list[int],
) -> list[int]:
    return [bisect_right(token_end_offsets, match.start()) for match in re.finditer(WORD_PATTERN, reasoning.lower()) if match.group() in OVERTHINKING_WORDS]


def find_branch_positions(
    reasoning: str,
    token_end_offsets: list[int],
    answer_position: int,
) -> tuple[list[int], list[bool], list[int]]:
    sentence_positions = []
    is_formats = []
    line_positions = []
    seen_lines = set()
    next_line_offset = 0
    for line in reasoning.split("\n"):
        line_offset = next_line_offset
        next_line_offset += len(line) + 1
        stripped_line = line.strip(" *-").lower()
        position = bisect_right(token_end_offsets, line_offset)
        if position <= answer_position or stripped_line in seen_lines:
            continue
        if not stripped_line and line_offset < len(reasoning):
            continue
        seen_lines.add(stripped_line)
        if token_end_offsets[position - 1] == line_offset:
            line_positions.append(position)
        is_format = re.search(FORMAT_PATTERN, stripped_line) is not None
        for match in re.finditer(SENTENCE_PATTERN, line):
            sentence_positions.append(bisect_right(token_end_offsets, line_offset + match.start(1)))
            is_formats.append(is_format)
    return sentence_positions, is_formats, line_positions
