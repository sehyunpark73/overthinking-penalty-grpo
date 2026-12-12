import matplotlib.pyplot as plt

from utils.dataset import GSM8K_NUM_TEST_PROBLEMS
from utils.metric import compute_word_means
from utils.model import extract_model_name
from utils.plot import WORD_PANEL_HEIGHT, WORD_PANEL_WIDTH, add_model_legend, compute_figure_size, make_title, plot_words, save_figure
from utils.result import extract_model_hub_path, load_results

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


def main() -> None:
    for figure_name, result_hub_paths in FIGURE_CONFIG.items():
        model_hub_paths = tuple([extract_model_hub_path(result_hub_path) for result_hub_path in result_hub_paths])
        model_name = extract_model_name(model_hub_paths[0])
        base_result, result = load_results(result_hub_paths)
        problem_indices = [problem_index for problem_index in range(GSM8K_NUM_TEST_PROBLEMS) if base_result["is_corrects"][problem_index] and not result["is_truncateds"][problem_index]]
        base_word_rates, base_overthinking_word_means = compute_word_means(base_result, problem_indices)
        word_rates, overthinking_word_means = compute_word_means(result, problem_indices)

        fig, axes = plt.subplots(1, 3, figsize=compute_figure_size([WORD_PANEL_WIDTH] * 3, WORD_PANEL_HEIGHT), layout="constrained")
        plot_words(axes, [base_word_rates, word_rates], [base_overthinking_word_means, overthinking_word_means], model_hub_paths)

        fig.suptitle(make_title(model_name, f"overthinking 단어 (problem {len(problem_indices)}개)"))
        add_model_legend(fig, model_hub_paths)
        save_figure(fig, model_name, figure_name)


if __name__ == "__main__":
    main()
