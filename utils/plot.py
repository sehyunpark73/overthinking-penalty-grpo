from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import matplotlib.pyplot as plt

from utils.score import OVERTHINKING_WORDS

METHOD_COLORS = {"bf16": "#a3a29b", "nvfp4": "#eb6834"}
NEUTRAL_COLOR = "#808080"
BASELINE_WIDTH = 0.8
LINE_WIDTH = 2
VALUE_FONTSIZE = 8
VALUE_OFFSET = 3
BAR_GAP = 1
BAR_INCHES = 0.3
WORD_BAR_INCHES = 0.12
LINE_PANEL_WIDTH = 4.5
WORD_PANEL_WIDTH = 4.5
PANEL_HEIGHT = 3.0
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
    num_methods: int,
) -> float:
    return BAR_INCHES * num_cases * (num_methods + BAR_GAP)


def compute_figure_size(
    panel_widths: list[float],
    panel_height: float = PANEL_HEIGHT,
) -> tuple[float, float]:
    return sum(panel_widths) + PANEL_MARGIN * len(panel_widths), panel_height + FIGURE_HEIGHT_MARGIN


def compute_word_panel_height(
    num_words: int,
) -> float:
    return WORD_BAR_INCHES * max(num_words, len(OVERTHINKING_WORDS)) * (2 + BAR_GAP)


def plot_bars(
    ax: Axes,
    cases: list[str],
    values: dict[str, list[float]],
    value_format: str,
) -> None:
    case_width = len(values) + BAR_GAP
    for method_index, (method, method_values) in enumerate(values.items()):
        xs = [case_index * case_width + method_index - (len(values) - 1) / 2 for case_index in range(len(cases))]
        ax.bar(xs, method_values, width=1, color=METHOD_COLORS[method])
        for x, value in zip(xs, method_values):
            ax.annotate(value_format.format(value), (x, value), xytext=(0, VALUE_OFFSET), textcoords="offset points", ha="center", va="bottom", fontsize=VALUE_FONTSIZE)
    ax.set_xticks([case_index * case_width for case_index in range(len(cases))], cases)
    ax.set_xlim(-case_width / 2, (len(cases) - 0.5) * case_width)
    ax.margins(y=BAR_VALUE_MARGIN)


def plot_words(
    axes: list[Axes],
    word_rates: dict[str, dict[str, float]],
    word_counts: dict[str, dict[str, float]],
    num_words: int,
) -> None:
    base_method, method = word_rates
    words = sorted(word_rates[base_method].keys() | word_rates[method].keys(), key=lambda word: word_rates[method].get(word, 0) - word_rates[base_method].get(word, 0), reverse=True)
    panels = [("늘어난 단어", words[:num_words], word_rates, "1000 token당 빈도", ""), ("줄어든 단어", words[::-1][:num_words], word_rates, "1000 token당 빈도", ""), ("overthinking 단어", list(OVERTHINKING_WORDS), word_counts, "reasoning당 횟수", "회")]
    word_width = 2 + BAR_GAP
    num_slots = max(num_words, len(OVERTHINKING_WORDS))
    for ax, (panel_title, panel_words, values, xlabel, unit) in zip(axes, panels):
        for method_index, panel_method in enumerate([base_method, method]):
            ys = [word_index * word_width + method_index - 0.5 for word_index in range(len(panel_words))]
            ax.barh(ys, [values[panel_method].get(word, 0) for word in panel_words], height=1, color=METHOD_COLORS[panel_method])
        for word_index, word in enumerate(panel_words):
            base_value = values[base_method].get(word, 0)
            value = values[method].get(word, 0)
            if not value:
                continue
            ratio_text = "새 단어"
            if base_value:
                ratio_text = f"{value / base_value:.2f}배"
            ax.annotate(f"{value - base_value:+.2f}{unit}\n{ratio_text}", (max(base_value, value), word_index * word_width), xytext=(VALUE_OFFSET, 0), textcoords="offset points", va="center", fontsize=VALUE_FONTSIZE - 1, linespacing=1.1)
        ax.set_yticks([word_index * word_width for word_index in range(len(panel_words))], panel_words)
        ax.set_ylim((num_slots - 0.5) * word_width, -word_width / 2)
        ax.margins(x=WORD_VALUE_MARGIN)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_title(panel_title)
        ax.set_xlabel(xlabel)


def add_method_legend(
    fig: Figure,
    methods: list[str],
) -> None:
    fig.legend(handles=[Patch(color=METHOD_COLORS[method], label=method.upper()) for method in methods], loc="outside lower center", ncol=len(methods))


def save_figure(
    fig: Figure,
    model_name: str,
    figure_name: str,
) -> None:
    path = Path("figures") / model_name.split("/")[1] / f"{figure_name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"saved {path}")
