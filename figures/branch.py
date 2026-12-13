from math import isnan
from statistics import mean

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter

from figures.plot import MODEL_STYLE, add_model_legend, save_figure
from utils.model import extract_model_name, make_model_hub_path
from utils.result import extract_model_hub_path, load_results

BRANCH_HUB_PATHS = (
    "branch/nvfp4/Qwen/Qwen3.5-2B/num_problems=1319,bin_len=500.json",
    "branch/grpo/Qwen/Qwen3.5-2B/word_penalty=0.0,max_generation_len=16384,num_problems=200/num_problems=1319,bin_len=500.json",
)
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
    lines: list[tuple[list[dict], str, str, str]],
    branch: str,
    max_position: int,
    max_prob: float,
) -> None:
    for results, probs_name, model_hub_path, linestyle in lines:
        bin_means = _compute_bin_means([result[probs_name][branch] for result in results])
        ax.plot([(bin_index + 0.5) * BIN_LEN for bin_index in range(len(bin_means))], bin_means, color=MODEL_STYLE[model_hub_path][1], linestyle=linestyle)
    ax.set(xlabel="첫 answer 후 token 위치", ylabel="확률 평균", xlim=(0, max_position), ylim=(0, max_prob))


def _make_figure(
    lines: list[tuple[list[dict], str, str, str]],
    max_position: int,
    position_step: int,
) -> Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), layout="constrained")
    _plot_probs(axes[0], lines, "reasoning_end", max_position, max_prob=0.0225)
    axes[0].set_title("줄 시작의 </think> 확률")
    axes[0].yaxis.set_major_locator(MultipleLocator(0.005))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    _plot_probs(axes[1], lines, "not_format_overthinking", max_position, max_prob=0.17)
    axes[1].set_title("문장 시작의 overthinking 단어 확률 (format 제외)")
    axes[1].yaxis.set_major_locator(MultipleLocator(0.05))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for ax in axes:
        ax.xaxis.set_major_locator(MultipleLocator(position_step))
    return fig


def main() -> None:
    nvfp4_hub_path, grpo_hub_path = [extract_model_hub_path(branch_hub_path) for branch_hub_path in BRANCH_HUB_PATHS]
    model_name = extract_model_name(nvfp4_hub_path)
    bf16_hub_path = make_model_hub_path("bf16", model_name)
    nvfp4_results, grpo_results = load_results(BRANCH_HUB_PATHS)

    lines = []
    outcome_handles = []
    for outcome, linestyle in OUTCOME_LINESTYLE.items():
        results = [result for result in nvfp4_results if result["reasoning_source"] == "nvfp4" and result["outcome"] == outcome]
        lines.append((results, "bf16_probs", bf16_hub_path, linestyle))
        lines.append((results, "nvfp4_probs", nvfp4_hub_path, linestyle))
        outcome_handles.append(Line2D([], [], color="black", linestyle=linestyle, label=f"{outcome.replace('nvfp4', 'NVFP4')} (problem {len(results)}개)"))
    fig = _make_figure(lines, max_position=14000, position_step=2000)
    fig.suptitle(f"{model_name.split('/')[1]} GSM8K 같은 NVFP4 reasoning을 읽었을 때 첫 answer 후 확률")
    add_model_legend(fig, (bf16_hub_path, nvfp4_hub_path), tuple(outcome_handles))
    save_figure(fig, model_name, "nvfp4_branch")

    nvfp4_results, grpo_results = [[result for result in results if result["reasoning_source"] == "bf16"] for results in [nvfp4_results, grpo_results]]
    problem_indices = {result["problem_index"] for result in nvfp4_results} & {result["problem_index"] for result in grpo_results}
    nvfp4_results, grpo_results = [[result for result in results if result["problem_index"] in problem_indices] for results in [nvfp4_results, grpo_results]]
    lines = [(nvfp4_results, "bf16_probs", bf16_hub_path, "-"), (nvfp4_results, "nvfp4_probs", nvfp4_hub_path, "-"), (grpo_results, "nvfp4_probs", grpo_hub_path, "-")]
    fig = _make_figure(lines, max_position=8000, position_step=1000)
    fig.suptitle(f"{model_name.split('/')[1]} GSM8K 같은 BF16 reasoning을 읽었을 때 첫 answer 후 확률 (problem {len(problem_indices)}개)")
    add_model_legend(fig, (bf16_hub_path, nvfp4_hub_path, grpo_hub_path))
    save_figure(fig, model_name, "grpo_branch")


if __name__ == "__main__":
    main()
