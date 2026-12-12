from dataclasses import dataclass

import matplotlib.pyplot as plt
from simple_parsing import parse

from utils.dataset import GSM8K_NUM_TEST_PROBLEMS
from utils.hub import load_results
from utils.metric import compute_word_means
from utils.path import extract_model_hub_path, extract_model_name
from utils.plot import WORD_PANEL_HEIGHT, WORD_PANEL_WIDTH, add_model_legend, compute_figure_size, make_title, plot_words, save_figure


@dataclass
class Config:
    result_hub_paths: tuple[str, ...] = (
        "gsm8k/grpo/Qwen/Qwen3.5-2B/word_penalty=0.0,max_generation_len=16384,num_problems=200/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
        "gsm8k/grpo/Qwen/Qwen3.5-2B/word_penalty=0.005,max_generation_len=16384,num_problems=200/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
    )


def main() -> None:
    config = parse(Config)
    model_hub_paths = tuple([extract_model_hub_path(result_hub_path) for result_hub_path in config.result_hub_paths])
    model_name = extract_model_name(model_hub_paths[0])
    base_result, result = load_results(config.result_hub_paths)
    indices = [index for index in range(GSM8K_NUM_TEST_PROBLEMS) if base_result["is_corrects"][index] and not result["is_truncateds"][index]]
    base_word_rates, base_overthinking_word_means = compute_word_means(base_result, indices)
    word_rates, overthinking_word_means = compute_word_means(result, indices)

    fig, axes = plt.subplots(1, 3, figsize=compute_figure_size([WORD_PANEL_WIDTH] * 3, WORD_PANEL_HEIGHT), layout="constrained")
    plot_words(axes, [base_word_rates, word_rates], [base_overthinking_word_means, overthinking_word_means], model_hub_paths)

    fig.suptitle(make_title(model_name, f"overthinking 단어 (problem {len(indices)}개)"))
    add_model_legend(fig, model_hub_paths)
    save_figure(fig, model_name, "grpo_words")


if __name__ == "__main__":
    main()
