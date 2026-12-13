from pathlib import Path

from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import matplotlib.pyplot as plt

RESULT_HUB_PATHS = {
    "nvfp4": (
        "gsm8k/bf16/Qwen/Qwen3.5-2B/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
        "gsm8k/nvfp4/Qwen/Qwen3.5-2B/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
    ),
    "grpo": (
        "gsm8k/bf16/Qwen/Qwen3.5-2B/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
        "gsm8k/nvfp4/Qwen/Qwen3.5-2B/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
        "gsm8k/grpo/Qwen/Qwen3.5-2B/word_penalty=0.0,max_generation_len=16384,num_problems=200/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
        "gsm8k/grpo/Qwen/Qwen3.5-2B/word_penalty=0.001,max_generation_len=16384,num_problems=200/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
        "gsm8k/grpo/Qwen/Qwen3.5-2B/word_penalty=0.005,max_generation_len=16384,num_problems=200/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
    ),
    "logit": (
        "gsm8k/bf16/Qwen/Qwen3.5-2B/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
        "logit/bf16/Qwen/Qwen3.5-2B/word_logit_penalty=1.0,reasoning_end_logit_bonus=0.0/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
        "gsm8k/nvfp4/Qwen/Qwen3.5-2B/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
        "logit/nvfp4/Qwen/Qwen3.5-2B/word_logit_penalty=0.0,reasoning_end_logit_bonus=1.0/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
        "logit/nvfp4/Qwen/Qwen3.5-2B/word_logit_penalty=1.0,reasoning_end_logit_bonus=0.0/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
    ),
}
MODEL_STYLE = {
    "bf16/Qwen/Qwen3.5-2B": ("BF16", "#a3a29b"),
    "nvfp4/Qwen/Qwen3.5-2B": ("NVFP4", "#eb6834"),
    "grpo/Qwen/Qwen3.5-2B/word_penalty=0.0,max_generation_len=16384,num_problems=200": ("GRPO\nword_penalty=0", "#9cc3ef"),
    "grpo/Qwen/Qwen3.5-2B/word_penalty=0.001,max_generation_len=16384,num_problems=200": ("GRPO\nword_penalty=0.001", "#7b5cc4"),
    "grpo/Qwen/Qwen3.5-2B/word_penalty=0.005,max_generation_len=16384,num_problems=200": ("GRPO\nword_penalty=0.005", "#2a78d6"),
    "bf16/Qwen/Qwen3.5-2B/word_logit_penalty=1.0,reasoning_end_logit_bonus=0.0": ("BF16\nword_logit_penalty=1", "#5c5b55"),
    "nvfp4/Qwen/Qwen3.5-2B/word_logit_penalty=0.0,reasoning_end_logit_bonus=1.0": ("NVFP4\nreasoning_end_logit_bonus=1", "#94d1b2"),
    "nvfp4/Qwen/Qwen3.5-2B/word_logit_penalty=1.0,reasoning_end_logit_bonus=0.0": ("NVFP4\nword_logit_penalty=1", "#1f8a5b"),
}
VALUE_FONTSIZE = 8
VALUE_OFFSET = 3

plt.rcParams.update({
    "font.family": "Apple SD Gothic Neo",
    "axes.unicode_minus": False,
    "figure.titlesize": 13,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": "#e8e7e3",
    "grid.linewidth": 0.8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 10,
    "legend.frameon": False,
    "savefig.dpi": 200,
})


def add_model_legend(
    fig: Figure,
    model_hub_paths: tuple[str, ...],
    extra_handles: tuple[Artist, ...] = (),
) -> None:
    handles = [Patch(color=MODEL_STYLE[model_hub_path][1], label=MODEL_STYLE[model_hub_path][0]) for model_hub_path in model_hub_paths]
    fig.legend(handles=handles + list(extra_handles), loc="outside lower center", ncol=len(handles) + len(extra_handles))


def save_figure(
    fig: Figure,
    model_name: str,
    figure_name: str,
) -> None:
    path = Path("figures") / model_name.split("/")[1] / f"{figure_name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"saved {path}")
