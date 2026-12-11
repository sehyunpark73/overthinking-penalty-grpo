from dataclasses import dataclass
from statistics import mean

import matplotlib.pyplot as plt
from simple_parsing import parse

from utils.dataset import GSM8K_NUM_TEST_PROBLEMS
from utils.hub import load_result, make_model_hub_path, make_result_hub_path
from utils.plot import WORD_PANEL_WIDTH, add_method_legend, compute_figure_size, compute_word_panel_height, make_title, plot_words, save_figure
from utils.score import OVERTHINKING_WORDS, WORD_RATE_TOKENS, count_words


@dataclass
class Config:
    model_name: str = "Qwen/Qwen3.5-2B"
    methods: tuple[str, ...] = ("bf16", "nvfp4")
    num_words: int = 8
    max_generation_len: int = 16384
    seed: int = 0


def main() -> None:
    config = parse(Config)
    results = {method: load_result(make_result_hub_path("gsm8k", make_model_hub_path(method, config.model_name), is_train=False, num_problems=GSM8K_NUM_TEST_PROBLEMS, max_generation_len=config.max_generation_len, seed=config.seed)) for method in config.methods}
    base_method, method = config.methods
    indices = [index for index in range(GSM8K_NUM_TEST_PROBLEMS) if results[base_method]["is_corrects"][index] and not results[method]["is_truncateds"][index]]
    word_rates = {}
    word_counts = {}
    for result_method, result in results.items():
        all_word_counts = [count_words(result["reasonings"][index]) for index in indices]
        reasoning_lens = [result["reasoning_lens"][index] for index in indices]
        word_rates[result_method] = {}
        for word in set().union(*all_word_counts):
            word_rates[result_method][word] = mean([counts[word] / reasoning_len * WORD_RATE_TOKENS for counts, reasoning_len in zip(all_word_counts, reasoning_lens)])
        word_counts[result_method] = {word: mean([counts[word] for counts in all_word_counts]) for word in OVERTHINKING_WORDS}

    fig, axes = plt.subplots(1, 3, figsize=compute_figure_size([WORD_PANEL_WIDTH] * 3, compute_word_panel_height(config.num_words)), layout="constrained")
    plot_words(axes, word_rates, word_counts, config.num_words)

    fig.suptitle(make_title(config.model_name, f"overthinking 단어 ({len(indices)}문제)"))
    add_method_legend(fig, list(config.methods))
    save_figure(fig, config.model_name, "gsm8k_words")


if __name__ == "__main__":
    main()
