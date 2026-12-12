from bisect import bisect_right
from collections import Counter
import re
from statistics import mean, median

from matplotlib.axes import Axes
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from figures.plot import BAR_GAP, MODEL_STYLE, VALUE_FONTSIZE, VALUE_OFFSET, add_model_legend, compute_figure_size, make_title, save_figure
from utils.dataset import load_gsm8k
from utils.model import extract_model_name
from utils.position import decode_reasoning, find_answer_position, has_answer
from utils.result import extract_model_hub_path, load_results
from utils.score import OVERTHINKING_WORDS, WORD_PATTERN
from utils.type import Problems, Result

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
WORD_POSITION_BIN_LEN = 250
BAR_WIDTH = 0.3
BAR_VALUE_MARGIN = 0.1
LINE_PANEL_WIDTH = 4.5
ANSWER_LINESTYLE = "--"
MAX_WORD_POSITION = 12500
MAX_POSITION_WORD_RATE = 13


def _find_answer_positions(
    results: list[Result],
    problems: Problems,
    tokenizer: PreTrainedTokenizerBase,
) -> tuple[list[int], list[list[tuple[str, list[int]]]], list[list[int]]]:
    problem_indices = []
    all_decodings = [[] for _ in results]
    all_answer_positions = [[] for _ in results]
    for problem_index, (question, answer) in enumerate(zip(problems["questions"], problems["answers"])):
        if not all([result["is_corrects"][problem_index] for result in results]):
            continue
        if has_answer(question, answer):
            continue
        decodings = [decode_reasoning(result["completion_ids"][problem_index], result["reasoning_lens"][problem_index], tokenizer) for result in results]
        answer_positions = [find_answer_position(reasoning, token_end_offsets, answer) for reasoning, token_end_offsets in decodings]
        if None in answer_positions:
            continue
        problem_indices.append(problem_index)
        for result_index, (decoding, answer_position) in enumerate(zip(decodings, answer_positions)):
            all_decodings[result_index].append(decoding)
            all_answer_positions[result_index].append(answer_position)
    return problem_indices, all_decodings, all_answer_positions


def _find_word_positions(
    reasoning: str,
    token_end_offsets: list[int],
) -> list[int]:
    return [bisect_right(token_end_offsets, match.start()) for match in re.finditer(WORD_PATTERN, reasoning.lower()) if match.group() in OVERTHINKING_WORDS]


def _compute_ratios(
    results: list[Result],
    tail_len: int = 200,
    pattern_len: int = 50,
    min_repeat_count: int = 5,
) -> tuple[list[list[float]], int]:
    not_truncated_problem_indices = []
    for problem_index in range(len(results[0]["is_truncateds"])):
        if not any([result["is_truncateds"][problem_index] for result in results]):
            not_truncated_problem_indices.append(problem_index)
    all_ratios = []
    for result in results:
        is_corrects = result["is_corrects"]
        is_truncateds = result["is_truncateds"]
        is_repeats = []
        for is_truncated, reasoning, response in zip(is_truncateds, result["reasonings"], result["responses"]):
            text = reasoning
            if response is not None:
                text = response
            repeat_count = text[:-tail_len].count(text[-tail_len : -tail_len + pattern_len])
            is_repeats.append(is_truncated and repeat_count >= min_repeat_count)
        not_truncated_corrects = [is_corrects[problem_index] for problem_index in not_truncated_problem_indices]
        all_ratios.append([sum(is_corrects) / len(is_corrects), sum(is_truncateds) / len(is_truncateds), sum(is_repeats) / len(is_repeats), sum(not_truncated_corrects) / len(not_truncated_corrects)])
    return all_ratios, len(not_truncated_problem_indices)


def _compute_median_lens_around_answer(
    results: list[Result],
    problem_indices: list[int],
    all_answer_positions: list[list[int]],
) -> list[list[float]]:
    median_lens = []
    for result, answer_positions in zip(results, all_answer_positions):
        after_lens = [result["reasoning_lens"][problem_index] - answer_position for problem_index, answer_position in zip(problem_indices, answer_positions)]
        median_lens.append([median(answer_positions), median(after_lens)])
    return median_lens


def _compute_word_rates_by_position(
    results: list[Result],
    problem_indices: list[int],
    all_decodings: list[list[tuple[str, list[int]]]],
    min_num_reasonings: int = 50,
) -> list[list[float]]:
    all_word_rates = []
    for result, decodings in zip(results, all_decodings):
        reasoning_lens = [result["reasoning_lens"][problem_index] for problem_index in problem_indices]
        all_bin_word_counts = [Counter([position // WORD_POSITION_BIN_LEN for position in _find_word_positions(reasoning, token_end_offsets)]) for reasoning, token_end_offsets in decodings]
        word_rates = []
        bin_index = 0
        while True:
            bin_word_counts = [word_counts[bin_index] for word_counts, reasoning_len in zip(all_bin_word_counts, reasoning_lens) if reasoning_len >= (bin_index + 1) * WORD_POSITION_BIN_LEN]
            if len(bin_word_counts) < min_num_reasonings:
                break
            word_rates.append(mean(bin_word_counts) / WORD_POSITION_BIN_LEN * 1000)
            bin_index += 1
        all_word_rates.append(word_rates)
    return all_word_rates


def _compute_bar_panel_width(
    num_cases: int,
    num_models: int,
) -> float:
    return BAR_WIDTH * num_cases * (num_models + BAR_GAP)


def _plot_bars(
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


def _plot_word_positions(
    ax: Axes,
    all_word_rates: list[list[float]],
    answer_positions: list[float],
    model_hub_paths: tuple[str, ...],
    tick_interval: int = 1000,
) -> None:
    for word_rates, answer_position, model_hub_path in zip(all_word_rates, answer_positions, model_hub_paths):
        color = MODEL_STYLE[model_hub_path][1]
        ax.plot([(bin_index + 0.5) * WORD_POSITION_BIN_LEN for bin_index in range(len(word_rates))], word_rates, color=color)
        ax.axvline(answer_position, color=color, linestyle=ANSWER_LINESTYLE, linewidth=1)
    ax.xaxis.set_major_locator(MultipleLocator(tick_interval))
    ax.set_xlim(0, MAX_WORD_POSITION)
    ax.set_ylim(0, MAX_POSITION_WORD_RATE)


def _make_answer_handle(
    label: str,
) -> Line2D:
    return Line2D([], [], color="black", linestyle=ANSWER_LINESTYLE, linewidth=1, label=label)


def main() -> None:
    problems = load_gsm8k(is_train=False)
    for figure_name, result_hub_paths in FIGURE_CONFIG.items():
        model_hub_paths = tuple([extract_model_hub_path(result_hub_path) for result_hub_path in result_hub_paths])
        model_name = extract_model_name(model_hub_paths[0])
        results = load_results(result_hub_paths)
        problem_indices, all_decodings, all_answer_positions = _find_answer_positions(results, problems, AutoTokenizer.from_pretrained(model_name))
        median_lens = _compute_median_lens_around_answer(results, problem_indices, all_answer_positions)
        all_word_rates = _compute_word_rates_by_position(results, problem_indices, all_decodings)
        all_ratios, num_not_truncated_problems = _compute_ratios(results)
        ratio_cases = ["정확도", "truncated", "repeat", f"truncated 제외 정확도\n(problem {num_not_truncated_problems}개)"]

        panel_widths = [_compute_bar_panel_width(len(ratio_cases), len(results)), _compute_bar_panel_width(len(LENGTH_CASES), len(results)), LINE_PANEL_WIDTH]
        fig, axes = plt.subplots(1, 3, figsize=compute_figure_size(panel_widths), width_ratios=panel_widths, layout="constrained")
        _plot_bars(axes[0], ratio_cases, all_ratios, model_hub_paths, "{:.1%}")
        axes[0].set_ylim(0, 1)
        axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axes[0].set_title(f"정확도 (problem {len(problems['questions'])}개)")
        axes[0].set_ylabel("problem 비율")
        _plot_bars(axes[1], LENGTH_CASES, median_lens, model_hub_paths, "{:.0f}")
        axes[1].set_title(f"reasoning 길이 (problem {len(problem_indices)}개)")
        axes[1].set_ylabel("token 수 중앙값")
        _plot_word_positions(axes[2], all_word_rates, [lens[0] for lens in median_lens], model_hub_paths)
        axes[2].set_title(f"overthinking 단어 위치 (problem {len(problem_indices)}개)")
        axes[2].set_xlabel("reasoning token 위치")
        axes[2].set_ylabel("1000 token당 단어 수")

        fig.suptitle(make_title(model_name, "정확도와 reasoning 길이, overthinking 단어 위치"))
        add_model_legend(fig, model_hub_paths, (_make_answer_handle("첫 answer (중앙값)"),))
        save_figure(fig, model_name, figure_name)


if __name__ == "__main__":
    main()
