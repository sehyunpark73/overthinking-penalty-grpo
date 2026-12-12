from pathlib import Path

from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import matplotlib.pyplot as plt

MODEL_STYLE = {
    "bf16/Qwen/Qwen3.5-2B": ("BF16", "#a3a29b"),
    "nvfp4/Qwen/Qwen3.5-2B": ("NVFP4", "#eb6834"),
    "grpo/Qwen/Qwen3.5-2B/word_penalty=0.0,max_generation_len=16384,num_problems=200": ("GRPO\nword_penalty=0", "#9cc3ef"),
    "grpo/Qwen/Qwen3.5-2B/word_penalty=0.005,max_generation_len=16384,num_problems=200": ("GRPO\nword_penalty=0.005", "#2a78d6"),
}
VALUE_FONTSIZE = 8
VALUE_OFFSET = 3
BAR_GAP = 1
PANEL_HEIGHT = 2.2
PANEL_MARGIN = 0.9
FIGURE_HEIGHT_MARGIN = 1.0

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


def make_title(
    model_name: str,
    figure_title: str,
) -> str:
    return f"{model_name.split('/')[1]} GSM8K {figure_title}"


def compute_figure_size(
    panel_widths: list[float],
    panel_height: float = PANEL_HEIGHT,
) -> tuple[float, float]:
    return sum(panel_widths) + PANEL_MARGIN * len(panel_widths), panel_height + FIGURE_HEIGHT_MARGIN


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
