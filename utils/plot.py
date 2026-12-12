from pathlib import Path

from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from utils.score import OVERTHINKING_WORDS

MODEL_STYLE = {
    "bf16/Qwen/Qwen3.5-2B": ("BF16", "#a3a29b"),
    "nvfp4/Qwen/Qwen3.5-2B": ("NVFP4", "#eb6834"),
    "grpo/Qwen/Qwen3.5-2B/word_penalty=0.0,max_generation_len=16384,num_problems=200": ("GRPO\nword_penalty=0", "#9cc3ef"),
    "grpo/Qwen/Qwen3.5-2B/word_penalty=0.005,max_generation_len=16384,num_problems=200": ("GRPO\nword_penalty=0.005", "#2a78d6"),
}
VALUE_FONTSIZE = 8
VALUE_OFFSET = 3
BAR_GAP = 1
BAR_INCHES = 0.3
LINE_PANEL_WIDTH = 4.5
ANSWER_LINESTYLE = "--"
MAX_WORD_POSITION = 12500
MAX_POSITION_WORD_RATE = 13
WORD_BAR_INCHES = 0.12
WORD_PANEL_WIDTH = 4.5
WORD_PANEL_HEIGHT = WORD_BAR_INCHES * len(OVERTHINKING_WORDS) * (2 + BAR_GAP)
PANEL_HEIGHT = 2.2
PANEL_MARGIN = 0.9
FIGURE_HEIGHT_MARGIN = 1.0
WORD_VALUE_MARGIN = 0.2
BAR_VALUE_MARGIN = 0.1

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


def compute_bar_panel_width(
    num_cases: int,
    num_models: int,
) -> float:
    return BAR_INCHES * num_cases * (num_models + BAR_GAP)


def compute_figure_size(
    panel_widths: list[float],
    panel_height: float = PANEL_HEIGHT,
) -> tuple[float, float]:
    return sum(panel_widths) + PANEL_MARGIN * len(panel_widths), panel_height + FIGURE_HEIGHT_MARGIN


def plot_bars(
    ax: Axes,
    cases: list[str],
    all_values: list[list[float]],
    model_hub_paths: tuple[str, ...],
    value_format: str,
) -> None:
    case_width = len(all_values) + BAR_GAP
    for model_index, (values, model_hub_path) in enumerate(zip(all_values, model_hub_paths)):
        xs = [case_index * case_width + model_index - (len(all_values) - 1) / 2 for case_index in range(len(cases))]
        ax.bar(xs, values, width=1, color=MODEL_STYLE[model_hub_path][1])
        for x, value in zip(xs, values):
            ax.annotate(value_format.format(value), (x, value), xytext=(0, VALUE_OFFSET), textcoords="offset points", ha="center", va="bottom", fontsize=VALUE_FONTSIZE)
    ax.set_xticks([case_index * case_width for case_index in range(len(cases))], cases)
    ax.set_xlim(-case_width / 2, (len(cases) - 0.5) * case_width)
    ax.margins(y=BAR_VALUE_MARGIN)


def plot_words(
    axes: list[Axes],
    all_word_rates: list[dict[str, float]],
    all_overthinking_word_means: list[dict[str, float]],
    model_hub_paths: tuple[str, ...],
) -> None:
    base_word_rates, word_rates = all_word_rates
    words = sorted(base_word_rates.keys() | word_rates.keys(), key=lambda word: word_rates.get(word, 0) - base_word_rates.get(word, 0), reverse=True)
    num_words = len(OVERTHINKING_WORDS)
    panels = [("늘어난 단어", words[:num_words], all_word_rates, "1000 token당 빈도", ""), ("줄어든 단어", words[::-1][:num_words], all_word_rates, "1000 token당 빈도", ""), ("overthinking 단어", list(OVERTHINKING_WORDS), all_overthinking_word_means, "reasoning당 횟수", "회")]
    word_width = 2 + BAR_GAP
    for ax, (panel_title, panel_words, all_values, xlabel, unit) in zip(axes, panels):
        for model_index, (values, model_hub_path) in enumerate(zip(all_values, model_hub_paths)):
            ys = [word_index * word_width + model_index - 0.5 for word_index in range(len(panel_words))]
            ax.barh(ys, [values.get(word, 0) for word in panel_words], height=1, color=MODEL_STYLE[model_hub_path][1])
        base_values, values = all_values
        for word_index, word in enumerate(panel_words):
            base_value = base_values.get(word, 0)
            value = values.get(word, 0)
            if not value:
                continue
            ratio_text = "새 단어"
            if base_value:
                ratio_text = f"{value / base_value:.2f}배"
            ax.annotate(f"{value - base_value:+.2f}{unit}\n{ratio_text}", (max(base_value, value), word_index * word_width), xytext=(VALUE_OFFSET, 0), textcoords="offset points", va="center", fontsize=VALUE_FONTSIZE - 1, linespacing=1.1)
        ax.set_yticks([word_index * word_width for word_index in range(len(panel_words))], panel_words)
        ax.set_ylim((num_words - 0.5) * word_width, -word_width / 2)
        ax.margins(x=WORD_VALUE_MARGIN)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_title(panel_title)
        ax.set_xlabel(xlabel)


def plot_word_positions(
    ax: Axes,
    all_word_rates: list[list[float]],
    answer_positions: list[float],
    model_hub_paths: tuple[str, ...],
    bin_len: int,
    tick_interval: int = 1000,
) -> None:
    for word_rates, answer_position, model_hub_path in zip(all_word_rates, answer_positions, model_hub_paths):
        color = MODEL_STYLE[model_hub_path][1]
        ax.plot([(bin_index + 0.5) * bin_len for bin_index in range(len(word_rates))], word_rates, color=color)
        ax.axvline(answer_position, color=color, linestyle=ANSWER_LINESTYLE, linewidth=1)
    ax.xaxis.set_major_locator(MultipleLocator(tick_interval))
    ax.set_xlim(0, MAX_WORD_POSITION)
    ax.set_ylim(0, MAX_POSITION_WORD_RATE)


def add_model_legend(
    fig: Figure,
    model_hub_paths: tuple[str, ...],
    extra_handles: tuple[Artist, ...] = (),
) -> None:
    handles = [Patch(color=MODEL_STYLE[model_hub_path][1], label=MODEL_STYLE[model_hub_path][0]) for model_hub_path in model_hub_paths]
    fig.legend(handles=handles + list(extra_handles), loc="outside lower center", ncol=len(handles) + len(extra_handles))


def make_answer_handle(
    label: str,
) -> Line2D:
    return Line2D([], [], color="black", linestyle=ANSWER_LINESTYLE, linewidth=1, label=label)


def save_figure(
    fig: Figure,
    model_name: str,
    figure_name: str,
) -> None:
    path = Path("figures") / model_name.split("/")[1] / f"{figure_name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"saved {path}")
