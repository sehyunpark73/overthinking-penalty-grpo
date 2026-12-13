from collections import Counter
import re
from statistics import mean

from matplotlib.axes import Axes
import matplotlib.pyplot as plt

from figures.plot import MODEL_STYLE, RESULT_HUB_PATHS, VALUE_FONTSIZE, VALUE_OFFSET, add_model_legend, save_figure
from utils.dataset import GSM8K_NUM_TEST_PROBLEMS
from utils.model import extract_model_name
from utils.result import extract_model_hub_path, load_results
from utils.score import OVERTHINKING_WORDS, WORD_PATTERN
from utils.type import Result

STOPWORDS = {"the", "an", "is", "are", "was", "were", "be", "been", "being", "am", "it", "it's", "its", "this", "that", "that's", "these", "those", "of", "to", "in", "on", "at", "by", "with", "from", "as", "into", "for", "and", "or", "we", "me", "my", "our", "us", "you", "your", "he", "she", "they", "them", "their", "his", "her", "there", "there's", "here", "which", "what", "where", "who", "how", "has", "have", "had", "do", "does", "did", "can", "could", "would", "will"}

RESULT_INDICES = {"nvfp4": (0, 1), "grpo": (2, 4)}


def _compute_word_rates_and_means(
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
        word_rates[word] = mean([word_counts[word] / reasoning_len * 1000 for word_counts, reasoning_len in zip(all_word_counts, reasoning_lens)])
    overthinking_word_means = {word: mean([word_counts[word] for word_counts in all_word_counts]) for word in OVERTHINKING_WORDS}
    return word_rates, overthinking_word_means


def _plot_words(
    ax: Axes,
    words: list[str],
    all_values: list[dict[str, float]],
    model_hub_paths: tuple[str, ...],
    unit: str = "",
) -> None:
    ys = [word_index * 3 for word_index in range(len(words))]
    for model_index, (values, model_hub_path) in enumerate(zip(all_values, model_hub_paths)):
        ax.barh([y + model_index - 0.5 for y in ys], [values.get(word, 0) for word in words], height=1, color=MODEL_STYLE[model_hub_path][1])
    for y, word in zip(ys, words):
        base_value, value = [values.get(word, 0) for values in all_values]
        if not value:
            continue
        ratio_text = f"{value / base_value:.2f}배" if base_value else "새 단어"
        ax.annotate(f"{value - base_value:+.2f}{unit}\n{ratio_text}", (max(base_value, value), y), xytext=(VALUE_OFFSET, 0), textcoords="offset points", va="center", fontsize=VALUE_FONTSIZE - 1, linespacing=1.1)
    ax.set_yticks(ys, words)
    ax.set_ylim(ys[-1] + 1.5, -1.5)
    ax.margins(x=0.2)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)


def main() -> None:
    for method, result_indices in RESULT_INDICES.items():
        result_hub_paths = tuple([RESULT_HUB_PATHS[method][result_index] for result_index in result_indices])
        model_hub_paths = tuple([extract_model_hub_path(result_hub_path) for result_hub_path in result_hub_paths])
        model_name = extract_model_name(model_hub_paths[0])
        base_result, result = load_results(result_hub_paths)
        problem_indices = [problem_index for problem_index in range(GSM8K_NUM_TEST_PROBLEMS) if base_result["is_corrects"][problem_index] and not result["is_truncateds"][problem_index]]
        base_word_rates, base_overthinking_word_means = _compute_word_rates_and_means(base_result, problem_indices)
        word_rates, overthinking_word_means = _compute_word_rates_and_means(result, problem_indices)
        words = sorted(base_word_rates.keys() | word_rates.keys(), key=lambda word: word_rates.get(word, 0) - base_word_rates.get(word, 0), reverse=True)

        fig, axes = plt.subplots(1, 3, figsize=(16.2, 3.88), layout="constrained")
        _plot_words(axes[0], words[:8], [base_word_rates, word_rates], model_hub_paths)
        axes[0].set(title="늘어난 단어", xlabel="1000 token당 빈도")
        _plot_words(axes[1], words[::-1][:8], [base_word_rates, word_rates], model_hub_paths)
        axes[1].set(title="줄어든 단어", xlabel="1000 token당 빈도")
        _plot_words(axes[2], list(OVERTHINKING_WORDS), [base_overthinking_word_means, overthinking_word_means], model_hub_paths, "회")
        axes[2].set(title="overthinking 단어", xlabel="reasoning당 횟수")

        fig.suptitle(f"{model_name.split('/')[1]} GSM8K 늘어난/줄어든 단어와 overthinking 단어 (problem {len(problem_indices)}개)")
        add_model_legend(fig, model_hub_paths)
        save_figure(fig, model_name, f"{method}_words")


if __name__ == "__main__":
    main()
