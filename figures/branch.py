from math import isnan
from statistics import mean

from matplotlib.axes import Axes
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter

from figures.plot import MODEL_STYLE, add_model_legend, save_figure
from utils.model import extract_model_name, make_model_hub_path
from utils.result import extract_model_hub_path, load_results

BRANCH_HUB_PATH = "branch/nvfp4/Qwen/Qwen3.5-2B/num_problems=1319,bin_len=500.json"
BIN_LEN = 500
OUTCOME_LINESTYLE = {"both correct": "-", "nvfp4 truncated": "--"}


def _compute_bin_means(
    all_bin_probs: list[list[float]],
    min_num_reasonings: int = 50,
) -> list[float]:
    bin_means = []
    for bin_index in range(max([len(bin_probs) for bin_probs in all_bin_probs])):
        probs = [bin_probs[bin_index] for bin_probs in all_bin_probs if len(bin_probs) > bin_index and not isnan(bin_probs[bin_index])]
        if len(probs) < min_num_reasonings:
            break
        bin_means.append(mean(probs))
    return bin_means


def _plot_probs(
    ax: Axes,
    results: list[dict],
    branch: str,
    model_hub_paths: tuple[str, str],
) -> None:
    for outcome, linestyle in OUTCOME_LINESTYLE.items():
        for probs_name, model_hub_path in zip(["bf16_probs", "nvfp4_probs"], model_hub_paths):
            bin_means = _compute_bin_means([result[probs_name][branch] for result in results if result["outcome"] == outcome])
            ax.plot([(bin_index + 0.5) * BIN_LEN for bin_index in range(len(bin_means))], bin_means, color=MODEL_STYLE[model_hub_path][1], linestyle=linestyle)
    ax.set(xlabel="첫 answer 후 token 위치", ylabel="확률 평균", xlim=(0, 14000))
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(MultipleLocator(2000))


def main() -> None:
    nvfp4_hub_path = extract_model_hub_path(BRANCH_HUB_PATH)
    model_name = extract_model_name(nvfp4_hub_path)
    model_hub_paths = (make_model_hub_path("bf16", model_name), nvfp4_hub_path)
    results = [result for result in load_results((BRANCH_HUB_PATH,))[0] if result["reasoning_source"] == "nvfp4"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), layout="constrained")
    _plot_probs(axes[0], results, "reasoning_end", model_hub_paths)
    axes[0].set_title("줄 시작의 </think> 확률")
    axes[0].yaxis.set_major_locator(MultipleLocator(0.005))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    _plot_probs(axes[1], results, "not_format_overthinking", model_hub_paths)
    axes[1].set_title("문장 시작의 overthinking 단어 확률 (format 제외)")
    axes[1].yaxis.set_major_locator(MultipleLocator(0.05))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))

    fig.suptitle(f"{model_name.split('/')[1]} GSM8K 같은 NVFP4 reasoning을 읽었을 때 첫 answer 후 확률")
    outcome_handles = []
    for outcome, linestyle in OUTCOME_LINESTYLE.items():
        num_problems = len([result for result in results if result["outcome"] == outcome])
        outcome_handles.append(Line2D([], [], color="black", linestyle=linestyle, label=f"{outcome.replace('nvfp4', 'NVFP4')} (problem {num_problems}개)"))
    add_model_legend(fig, model_hub_paths, tuple(outcome_handles))
    save_figure(fig, model_name, "nvfp4_branch")


if __name__ == "__main__":
    main()
