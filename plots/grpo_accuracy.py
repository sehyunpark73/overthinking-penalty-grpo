from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from simple_parsing import parse
from transformers import AutoTokenizer

from utils.dataset import load_gsm8k
from utils.hub import extract_model_hub_path, extract_model_name, load_results
from utils.plot import add_model_legend, compute_bar_panel_width, compute_figure_size, make_title, plot_bars, save_figure
from utils.metric import compute_lens_around_answer, compute_ratios

RATIO_CASES = ["정확도", "잘림", "안 잘린 답 정확도"]
LENGTH_CASES = ["정답 처음 등장 전", "정답 처음 등장 뒤"]


@dataclass
class Config:
    result_hub_paths: tuple[str, ...] = (
        "gsm8k/bf16/Qwen/Qwen3.5-2B/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
        "gsm8k/nvfp4/Qwen/Qwen3.5-2B/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
        "gsm8k/grpo/Qwen/Qwen3.5-2B/word_penalty=0.005,num_problems=200/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
    )


def main() -> None:
    config = parse(Config)
    model_hub_paths = tuple([extract_model_hub_path(result_hub_path) for result_hub_path in config.result_hub_paths])
    model_name = extract_model_name(model_hub_paths[0])
    results = load_results(config.result_hub_paths)
    problems = load_gsm8k(is_train=False)
    median_lens, num_length_problems = compute_lens_around_answer(results, problems, AutoTokenizer.from_pretrained(model_name))

    panel_widths = [compute_bar_panel_width(len(RATIO_CASES), len(results)), compute_bar_panel_width(len(LENGTH_CASES), len(results))]
    fig, axes = plt.subplots(1, 2, figsize=compute_figure_size(panel_widths), width_ratios=panel_widths, layout="constrained")
    plot_bars(axes[0], RATIO_CASES, [compute_ratios(result) for result in results], model_hub_paths, "{:.1%}")
    axes[0].set_ylim(0, 1)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set_title(f"정확도 ({len(problems['questions'])}문제)")
    axes[0].set_ylabel("문제 비율")
    plot_bars(axes[1], LENGTH_CASES, median_lens, model_hub_paths, "{:.0f}")
    axes[1].set_title(f"reasoning 길이 ({num_length_problems}문제)")
    axes[1].set_ylabel("token 수 중앙값")

    fig.suptitle(make_title(model_name, "정확도와 reasoning 길이"))
    add_model_legend(fig, model_hub_paths)
    save_figure(fig, model_name, "grpo_accuracy")


if __name__ == "__main__":
    main()
