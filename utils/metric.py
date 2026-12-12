from collections import Counter
import re
from statistics import mean, median

from utils.position import find_word_positions
from utils.score import OVERTHINKING_WORDS, WORD_PATTERN, WORD_RATE_TOKENS
from utils.type import Result

WORD_POSITION_BIN_LEN = 250
STOPWORDS = {"the", "an", "is", "are", "was", "were", "be", "been", "being", "am", "it", "it's", "its", "this", "that", "that's", "these", "those", "of", "to", "in", "on", "at", "by", "with", "from", "as", "into", "for", "and", "or", "we", "me", "my", "our", "us", "you", "your", "he", "she", "they", "them", "their", "his", "her", "there", "there's", "here", "which", "what", "where", "who", "how", "has", "have", "had", "do", "does", "did", "can", "could", "would", "will"}


def compute_ratios(
    results: list[Result],
    tail_len: int = 200,
    pattern_len: int = 50,
    min_repeat_count: int = 5,
) -> tuple[list[list[float]], int]:
    not_truncated_problem_indices = []
    for problem_index in range(len(results[0]["is_truncateds"])):
        if not any([result["is_truncateds"][problem_index] for result in results]):
            not_truncated_problem_indices.append(problem_index)
    all_ratios = []
    for result in results:
        is_corrects = result["is_corrects"]
        is_truncateds = result["is_truncateds"]
        is_repeats = []
        for is_truncated, reasoning, response in zip(is_truncateds, result["reasonings"], result["responses"]):
            text = reasoning
            if response is not None:
                text = response
            repeat_count = text[:-tail_len].count(text[-tail_len : -tail_len + pattern_len])
            is_repeats.append(is_truncated and repeat_count >= min_repeat_count)
        not_truncated_corrects = [is_corrects[problem_index] for problem_index in not_truncated_problem_indices]
        all_ratios.append([sum(is_corrects) / len(is_corrects), sum(is_truncateds) / len(is_truncateds), sum(is_repeats) / len(is_repeats), sum(not_truncated_corrects) / len(not_truncated_corrects)])
    return all_ratios, len(not_truncated_problem_indices)


def compute_word_means(
    result: Result,
    problem_indices: list[int],
) -> tuple[dict[str, float], dict[str, float]]:
    all_word_counts = []
    for problem_index in problem_indices:
        words = re.findall(WORD_PATTERN, result["reasonings"][problem_index].lower())
        all_word_counts.append(Counter([word for word in words if len(word) > 1 and word not in STOPWORDS]))
    reasoning_lens = [result["reasoning_lens"][problem_index] for problem_index in problem_indices]
    word_rates = {}
    for word in set().union(*all_word_counts):
        word_rates[word] = mean([word_counts[word] / reasoning_len * WORD_RATE_TOKENS for word_counts, reasoning_len in zip(all_word_counts, reasoning_lens)])
    overthinking_word_means = {word: mean([word_counts[word] for word_counts in all_word_counts]) for word in OVERTHINKING_WORDS}
    return word_rates, overthinking_word_means


def compute_median_lens_around_answer(
    results: list[Result],
    problem_indices: list[int],
    all_answer_positions: list[list[int]],
) -> list[list[float]]:
    median_lens = []
    for result, answer_positions in zip(results, all_answer_positions):
        after_lens = [result["reasoning_lens"][problem_index] - answer_position for problem_index, answer_position in zip(problem_indices, answer_positions)]
        median_lens.append([median(answer_positions), median(after_lens)])
    return median_lens


def compute_word_rates_by_position(
    results: list[Result],
    problem_indices: list[int],
    all_decodings: list[list[tuple[str, list[int]]]],
    min_num_reasonings: int = 50,
) -> list[list[float]]:
    all_word_rates = []
    for result, decodings in zip(results, all_decodings):
        reasoning_lens = [result["reasoning_lens"][problem_index] for problem_index in problem_indices]
        all_bin_word_counts = [Counter([position // WORD_POSITION_BIN_LEN for position in find_word_positions(reasoning, token_end_offsets)]) for reasoning, token_end_offsets in decodings]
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
