from bisect import bisect_right
from collections import Counter
from itertools import accumulate
import re
from statistics import mean, median

from transformers import PreTrainedTokenizerBase

from utils.score import OVERTHINKING_WORDS, WORD_PATTERN, WORD_RATE_TOKENS
from utils.type import Result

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


def compute_ratios(
    result: Result,
) -> list[float]:
    is_corrects = result["is_corrects"]
    is_truncateds = result["is_truncateds"]
    not_truncated_corrects = [is_correct for is_correct, is_truncated in zip(is_corrects, is_truncateds) if not is_truncated]
    return [sum(is_corrects) / len(is_corrects), sum(is_truncateds) / len(is_truncateds), sum(not_truncated_corrects) / len(not_truncated_corrects)]


def _find_answer_position(
    completion_ids: list[int],
    reasoning_len: int,
    answer: int,
    tokenizer: PreTrainedTokenizerBase,
) -> int | None:
    pieces = tokenizer.batch_decode([[token_id] for token_id in completion_ids[:reasoning_len]], skip_special_tokens=True)
    ends = list(accumulate([len(piece) for piece in pieces]))
    for match in re.finditer(NUMBER_PATTERN, "".join(pieces)):
        if float(match.group().replace(",", "")) == answer:
            return bisect_right(ends, match.start())
    return None


def compute_lens_around_answer(
    results: list[Result],
    problems: dict[str, list],
    tokenizer: PreTrainedTokenizerBase,
) -> tuple[list[list[float]], int]:
    before_lens = [[] for _ in results]
    after_lens = [[] for _ in results]
    for index, (question, answer) in enumerate(zip(problems["questions"], problems["answers"])):
        if not all([result["is_corrects"][index] for result in results]):
            continue
        if any([float(match.group().replace(",", "")) == answer for match in re.finditer(NUMBER_PATTERN, question)]):
            continue
        answer_positions = [_find_answer_position(result["completion_ids"][index], result["reasoning_lens"][index], answer, tokenizer) for result in results]
        if None in answer_positions:
            continue
        for result_index, (result, answer_position) in enumerate(zip(results, answer_positions)):
            before_lens[result_index].append(answer_position)
            after_lens[result_index].append(result["reasoning_lens"][index] - answer_position)
    median_lens = [[median(result_before_lens), median(result_after_lens)] for result_before_lens, result_after_lens in zip(before_lens, after_lens)]
    return median_lens, len(before_lens[0])
