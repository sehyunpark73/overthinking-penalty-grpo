from bisect import bisect_right
from collections import Counter
from itertools import accumulate
import re
from statistics import mean, median

from transformers import PreTrainedTokenizerBase

from utils.score import OVERTHINKING_WORDS, WORD_PATTERN, WORD_RATE_TOKENS
from utils.type import Result

WORD_POSITION_BIN_LEN = 250
NUMBER_PATTERN = r"(?<![\d.])\d+(?:,\d{3})*(?:\.\d+)?(?!\d)"
STOPWORDS = {"the", "an", "is", "are", "was", "were", "be", "been", "being", "am", "it", "it's", "its", "this", "that", "that's", "these", "those", "of", "to", "in", "on", "at", "by", "with", "from", "as", "into", "for", "and", "or", "we", "me", "my", "our", "us", "you", "your", "he", "she", "they", "them", "their", "his", "her", "there", "there's", "here", "which", "what", "where", "who", "how", "has", "have", "had", "do", "does", "did", "can", "could", "would", "will"}


def _count_words(
    reasoning: str,
) -> Counter[str]:
    words = re.findall(WORD_PATTERN, reasoning.lower())
    return Counter([word for word in words if len(word) > 1 and word not in STOPWORDS])


def compute_word_means(
    result: Result,
    indices: list[int],
) -> tuple[dict[str, float], dict[str, float]]:
    all_word_counts = [_count_words(result["reasonings"][index]) for index in indices]
    reasoning_lens = [result["reasoning_lens"][index] for index in indices]
    word_rates = {}
    for word in set().union(*all_word_counts):
        word_rates[word] = mean([word_counts[word] / reasoning_len * WORD_RATE_TOKENS for word_counts, reasoning_len in zip(all_word_counts, reasoning_lens)])
    overthinking_word_means = {word: mean([word_counts[word] for word_counts in all_word_counts]) for word in OVERTHINKING_WORDS}
    return word_rates, overthinking_word_means


def _count_tail_pattern(
    text: str,
    tail_len: int = 200,
    pattern_len: int = 50,
) -> int:
    return text[:-tail_len].count(text[-tail_len : -tail_len + pattern_len])


def compute_ratios(
    results: list[Result],
    min_repeat_count: int = 5,
) -> tuple[list[list[float]], int]:
    not_truncated_indices = []
    for index in range(len(results[0]["is_truncateds"])):
        if not any([result["is_truncateds"][index] for result in results]):
            not_truncated_indices.append(index)
    all_ratios = []
    for result in results:
        is_corrects = result["is_corrects"]
        is_truncateds = result["is_truncateds"]
        is_repeats = []
        for is_truncated, reasoning, response in zip(is_truncateds, result["reasonings"], result["responses"]):
            text = reasoning
            if response is not None:
                text = response
            is_repeats.append(is_truncated and _count_tail_pattern(text) >= min_repeat_count)
        not_truncated_corrects = [is_corrects[index] for index in not_truncated_indices]
        all_ratios.append([sum(is_corrects) / len(is_corrects), sum(is_truncateds) / len(is_truncateds), sum(is_repeats) / len(is_repeats), sum(not_truncated_corrects) / len(not_truncated_corrects)])
    return all_ratios, len(not_truncated_indices)


def _decode_reasoning(
    completion_ids: list[int],
    reasoning_len: int,
    tokenizer: PreTrainedTokenizerBase,
) -> tuple[str, list[int]]:
    pieces = tokenizer.batch_decode([[token_id] for token_id in completion_ids[:reasoning_len]], skip_special_tokens=True)
    return "".join(pieces), list(accumulate([len(piece) for piece in pieces]))


def _find_answer_position(
    reasoning: str,
    ends: list[int],
    answer: int,
) -> int | None:
    for match in re.finditer(NUMBER_PATTERN, reasoning):
        if float(match.group().replace(",", "")) == answer:
            return bisect_right(ends, match.start())
    return None


def _find_word_positions(
    reasoning: str,
    ends: list[int],
) -> list[int]:
    return [bisect_right(ends, match.start()) for match in re.finditer(WORD_PATTERN, reasoning.lower()) if match.group() in OVERTHINKING_WORDS]


def find_answer_positions(
    results: list[Result],
    problems: dict[str, list],
    tokenizer: PreTrainedTokenizerBase,
) -> tuple[list[int], list[list[tuple[str, list[int]]]], list[list[int]]]:
    indices = []
    all_decodings = [[] for _ in results]
    all_answer_positions = [[] for _ in results]
    for index, (question, answer) in enumerate(zip(problems["questions"], problems["answers"])):
        if not all([result["is_corrects"][index] for result in results]):
            continue
        if any([float(match.group().replace(",", "")) == answer for match in re.finditer(NUMBER_PATTERN, question)]):
            continue
        decodings = [_decode_reasoning(result["completion_ids"][index], result["reasoning_lens"][index], tokenizer) for result in results]
        answer_positions = [_find_answer_position(reasoning, ends, answer) for reasoning, ends in decodings]
        if None in answer_positions:
            continue
        indices.append(index)
        for result_index, (decoding, answer_position) in enumerate(zip(decodings, answer_positions)):
            all_decodings[result_index].append(decoding)
            all_answer_positions[result_index].append(answer_position)
    return indices, all_decodings, all_answer_positions


def compute_lens_around_answer(
    results: list[Result],
    indices: list[int],
    all_answer_positions: list[list[int]],
) -> list[list[float]]:
    median_lens = []
    for result, answer_positions in zip(results, all_answer_positions):
        after_lens = [result["reasoning_lens"][index] - answer_position for index, answer_position in zip(indices, answer_positions)]
        median_lens.append([median(answer_positions), median(after_lens)])
    return median_lens


def compute_word_rates_by_position(
    results: list[Result],
    indices: list[int],
    all_decodings: list[list[tuple[str, list[int]]]],
    min_num_reasonings: int = 50,
) -> list[list[float]]:
    all_word_rates = []
    for result, decodings in zip(results, all_decodings):
        reasoning_lens = [result["reasoning_lens"][index] for index in indices]
        all_bin_word_counts = [Counter([position // WORD_POSITION_BIN_LEN for position in _find_word_positions(reasoning, ends)]) for reasoning, ends in decodings]
        word_rates = []
        bin_index = 0
        while True:
            bin_word_counts = [word_counts[bin_index] for word_counts, reasoning_len in zip(all_bin_word_counts, reasoning_lens) if reasoning_len >= (bin_index + 1) * WORD_POSITION_BIN_LEN]
            if len(bin_word_counts) < min_num_reasonings:
                break
            word_rates.append(mean(bin_word_counts) / WORD_POSITION_BIN_LEN * WORD_RATE_TOKENS)
            bin_index += 1
        all_word_rates.append(word_rates)
    return all_word_rates
