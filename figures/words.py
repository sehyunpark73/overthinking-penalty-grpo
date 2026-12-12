from collections import Counter
import re
from statistics import mean

from matplotlib.axes import Axes
import matplotlib.pyplot as plt

from figures.plot import BAR_GAP, MODEL_STYLE, VALUE_FONTSIZE, VALUE_OFFSET, add_model_legend, compute_figure_size, make_title, save_figure
from utils.dataset import GSM8K_NUM_TEST_PROBLEMS
from utils.model import extract_model_name
from utils.result import extract_model_hub_path, load_results
from utils.score import OVERTHINKING_WORDS, WORD_PATTERN
from utils.type import Result

FIGURE_CONFIG = {
    "nvfp4_words": (
        "gsm8k/bf16/Qwen/Qwen3.5-2B/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
        "gsm8k/nvfp4/Qwen/Qwen3.5-2B/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
    ),
    "grpo_words": (
        "gsm8k/grpo/Qwen/Qwen3.5-2B/word_penalty=0.0,max_generation_len=16384,num_problems=200/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
        "gsm8k/grpo/Qwen/Qwen3.5-2B/word_penalty=0.005,max_generation_len=16384,num_problems=200/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
    ),
}
STOPWORDS = {"the", "an", "is", "are", "was", "were", "be", "been", "being", "am", "it", "it's", "its", "this", "that", "that's", "these", "those", "of", "to", "in", "on", "at", "by", "with", "from", "as", "into", "for", "and", "or", "we", "me", "my", "our", "us", "you", "your", "he", "she", "they", "them", "their", "his", "her", "there", "there's", "here", "which", "what", "where", "who", "how", "has", "have", "had", "do", "does", "did", "can", "could", "would", "will"}
WORD_BAR_HEIGHT = 0.12
WORD_PANEL_WIDTH = 4.5
WORD_PANEL_HEIGHT = WORD_BAR_HEIGHT * len(OVERTHINKING_WORDS) * (2 + BAR_GAP)
WORD_VALUE_MARGIN = 0.2


def _compute_word_means(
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
    axes: list[Axes],
    all_word_rates: list[dict[str, float]],
    all_overthinking_word_means: list[dict[str, float]],
    model_hub_paths: tuple[str, ...],
) -> None:
    base_word_rates, word_rates = all_word_rates
    words = sorted(base_word_rates.keys() | word_rates.keys(), key=lambda word: word_rates.get(word, 0) - base_word_rates.get(word, 0), reverse=True)
    num_words = len(OVERTHINKING_WORDS)
    panels = [("늘어난 단어", words[:num_words], all_word_rates, "1000 token당 빈도", ""), ("줄어든 단어", words[::-1][:num_words], all_word_rates, "1000 token당 빈도", ""), ("overthinking 단어", list(OVERTHINKING_WORDS), all_overthinking_word_means, "reasoning당 횟수", "회")]
    word_width = 2 + BAR_GAP
    for ax, (panel_title, panel_words, all_values, xlabel, unit) in zip(axes, panels):
        for model_index, (values, model_hub_path) in enumerate(zip(all_values, model_hub_paths)):
            ys = [word_index * word_width + model_index - 0.5 for word_index in range(len(panel_words))]
            ax.barh(ys, [values.get(word, 0) for word in panel_words], height=1, color=MODEL_STYLE[model_hub_path][1])
        base_values, values = all_values
        for word_index, word in enumerate(panel_words):
            base_value = base_values.get(word, 0)
            value = values.get(word, 0)
            if not value:
                continue
            ratio_text = "새 단어"
            if base_value:
                ratio_text = f"{value / base_value:.2f}배"
            ax.annotate(f"{value - base_value:+.2f}{unit}\n{ratio_text}", (max(base_value, value), word_index * word_width), xytext=(VALUE_OFFSET, 0), textcoords="offset points", va="center", fontsize=VALUE_FONTSIZE - 1, linespacing=1.1)
        ax.set_yticks([word_index * word_width for word_index in range(len(panel_words))], panel_words)
        ax.set_ylim((num_words - 0.5) * word_width, -word_width / 2)
        ax.margins(x=WORD_VALUE_MARGIN)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_title(panel_title)
        ax.set_xlabel(xlabel)


def main() -> None:
    for figure_name, result_hub_paths in FIGURE_CONFIG.items():
        model_hub_paths = tuple([extract_model_hub_path(result_hub_path) for result_hub_path in result_hub_paths])
        model_name = extract_model_name(model_hub_paths[0])
        base_result, result = load_results(result_hub_paths)
        problem_indices = [problem_index for problem_index in range(GSM8K_NUM_TEST_PROBLEMS) if base_result["is_corrects"][problem_index] and not result["is_truncateds"][problem_index]]
        base_word_rates, base_overthinking_word_means = _compute_word_means(base_result, problem_indices)
        word_rates, overthinking_word_means = _compute_word_means(result, problem_indices)

        fig, axes = plt.subplots(1, 3, figsize=compute_figure_size([WORD_PANEL_WIDTH] * 3, WORD_PANEL_HEIGHT), layout="constrained")
        _plot_words(axes, [base_word_rates, word_rates], [base_overthinking_word_means, overthinking_word_means], model_hub_paths)

        fig.suptitle(make_title(model_name, f"overthinking 단어 (problem {len(problem_indices)}개)"))
        add_model_legend(fig, model_hub_paths)
        save_figure(fig, model_name, figure_name)


if __name__ == "__main__":
    main()
