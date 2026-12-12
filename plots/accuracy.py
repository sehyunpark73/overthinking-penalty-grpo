import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from transformers import AutoTokenizer

from utils.dataset import load_gsm8k
from utils.metric import WORD_POSITION_BIN_LEN, compute_median_lens_around_answer, compute_ratios, compute_word_rates_by_position
from utils.model import extract_model_name
from utils.plot import LINE_PANEL_WIDTH, add_model_legend, compute_bar_panel_width, compute_figure_size, make_answer_handle, make_title, plot_bars, plot_word_positions, save_figure
from utils.position import find_answer_positions
from utils.result import extract_model_hub_path, load_results

FIGURE_CONFIG = {
    "nvfp4_accuracy": (
        "gsm8k/bf16/Qwen/Qwen3.5-2B/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
        "gsm8k/nvfp4/Qwen/Qwen3.5-2B/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
    ),
    "grpo_accuracy": (
        "gsm8k/bf16/Qwen/Qwen3.5-2B/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
        "gsm8k/nvfp4/Qwen/Qwen3.5-2B/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
        "gsm8k/grpo/Qwen/Qwen3.5-2B/word_penalty=0.0,max_generation_len=16384,num_problems=200/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
        "gsm8k/grpo/Qwen/Qwen3.5-2B/word_penalty=0.005,max_generation_len=16384,num_problems=200/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
    ),
}
LENGTH_CASES = ["첫 answer 전", "첫 answer 후"]


def main() -> None:
    problems = load_gsm8k(is_train=False)
    for figure_name, result_hub_paths in FIGURE_CONFIG.items():
        model_hub_paths = tuple([extract_model_hub_path(result_hub_path) for result_hub_path in result_hub_paths])
        model_name = extract_model_name(model_hub_paths[0])
        results = load_results(result_hub_paths)
        problem_indices, all_decodings, all_answer_positions = find_answer_positions(results, problems, AutoTokenizer.from_pretrained(model_name))
        median_lens = compute_median_lens_around_answer(results, problem_indices, all_answer_positions)
        all_word_rates = compute_word_rates_by_position(results, problem_indices, all_decodings)
        all_ratios, num_not_truncated_problems = compute_ratios(results)
        ratio_cases = ["정확도", "truncated", "repeat", f"truncated 제외 정확도\n(problem {num_not_truncated_problems}개)"]

        panel_widths = [compute_bar_panel_width(len(ratio_cases), len(results)), compute_bar_panel_width(len(LENGTH_CASES), len(results)), LINE_PANEL_WIDTH]
        fig, axes = plt.subplots(1, 3, figsize=compute_figure_size(panel_widths), width_ratios=panel_widths, layout="constrained")
        plot_bars(axes[0], ratio_cases, all_ratios, model_hub_paths, "{:.1%}")
        axes[0].set_ylim(0, 1)
        axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axes[0].set_title(f"정확도 (problem {len(problems['questions'])}개)")
        axes[0].set_ylabel("problem 비율")
        plot_bars(axes[1], LENGTH_CASES, median_lens, model_hub_paths, "{:.0f}")
        axes[1].set_title(f"reasoning 길이 (problem {len(problem_indices)}개)")
        axes[1].set_ylabel("token 수 중앙값")
        plot_word_positions(axes[2], all_word_rates, [lens[0] for lens in median_lens], model_hub_paths, WORD_POSITION_BIN_LEN)
        axes[2].set_title(f"overthinking 단어 위치 (problem {len(problem_indices)}개)")
        axes[2].set_xlabel("reasoning token 위치")
        axes[2].set_ylabel("1000 token당 단어 수")

        fig.suptitle(make_title(model_name, "정확도와 reasoning 길이, overthinking 단어 위치"))
        add_model_legend(fig, model_hub_paths, (make_answer_handle("첫 answer (중앙값)"),))
        save_figure(fig, model_name, figure_name)


if __name__ == "__main__":
    main()
