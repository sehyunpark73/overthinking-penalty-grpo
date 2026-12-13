from pathlib import Path
import re

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter

from figures.plot import MODEL_STYLE, add_model_legend, save_figure
from utils.model import extract_model_name

GRPO_LOG_PATH = {
    "grpo/Qwen/Qwen3.5-2B/word_penalty=0.0,max_generation_len=16384,num_problems=200": "logs/grpo/261212-162025-544310.log",
    "grpo/Qwen/Qwen3.5-2B/word_penalty=0.001,max_generation_len=16384,num_problems=200": "logs/grpo/261214-014833-e253e7.log",
    "grpo/Qwen/Qwen3.5-2B/word_penalty=0.005,max_generation_len=16384,num_problems=200": "logs/grpo/261212-144054-aae5fb.log",
}
STEP_PATTERN = r"step \d+/\d+ reward ([\d.]+) accuracy ([\d.]+)%"


def _load_rewards_and_accuracies(
    log_path: str,
) -> tuple[list[float], list[float]]:
    matches = re.findall(STEP_PATTERN, Path(log_path).read_text())
    return [float(reward) for reward, _ in matches], [float(accuracy) / 100 for _, accuracy in matches]


def main() -> None:
    model_hub_paths = tuple(GRPO_LOG_PATH)
    model_name = extract_model_name(model_hub_paths[0])

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), layout="constrained")
    for model_hub_path, log_path in GRPO_LOG_PATH.items():
        rewards, accuracies = _load_rewards_and_accuracies(log_path)
        axes[0].plot(range(1, len(rewards) + 1), rewards, color=MODEL_STYLE[model_hub_path][1])
        axes[1].plot(range(1, len(accuracies) + 1), accuracies, color=MODEL_STYLE[model_hub_path][1])
    axes[0].set(title="return", ylabel="episode 64개의 return 평균")
    axes[1].set(title="정확도", ylabel="맞힌 episode 비율")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for ax in axes:
        ax.set(xlabel="step (episode 64개마다 update 한 번)", xlim=(1, len(rewards)), ylim=(0, 1))
        ax.xaxis.set_major_locator(MultipleLocator(5))

    fig.suptitle(f"{model_name.split('/')[1]} GRPO 학습 중 return과 정확도")
    add_model_legend(fig, model_hub_paths)
    save_figure(fig, model_name, "grpo_training")


if __name__ == "__main__":
    main()
