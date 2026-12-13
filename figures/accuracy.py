from bisect import bisect_right
import re
from statistics import mean, median

from matplotlib.axes import Axes
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from figures.plot import MODEL_STYLE, RESULT_HUB_PATHS, VALUE_FONTSIZE, VALUE_OFFSET, add_model_legend, save_figure
from utils.dataset import load_gsm8k
from utils.model import extract_model_name
from utils.position import find_answer_position, has_answer
from utils.result import extract_model_hub_path, load_results
from utils.score import OVERTHINKING_WORDS, WORD_PATTERN
from utils.token import decode_reasoning
from utils.type import Problems, Result

WORD_POSITION_BIN_LEN = 250


def _has_repeat(
    text: str,
    tail_len: int = 200,
    pattern_len: int = 50,
    min_repeat_count: int = 5,
) -> bool:
    return text[:-tail_len].count(text[-tail_len : -tail_len + pattern_len]) >= min_repeat_count


def _compute_ratios(
    result: Result,
    not_truncated_problem_indices: list[int],
) -> list[float]:
    num_problems = len(result["is_corrects"])
    num_repeats = 0
    for is_truncated, reasoning, response in zip(result["is_truncateds"], result["reasonings"], result["responses"]):
        text = reasoning if response is None else response
        if is_truncated and _has_repeat(text):
            num_repeats += 1
    num_not_truncated_corrects = sum([result["is_corrects"][problem_index] for problem_index in not_truncated_problem_indices])
    return [sum(result["is_corrects"]) / num_problems, sum(result["is_truncateds"]) / num_problems, num_repeats / num_problems, num_not_truncated_corrects / len(not_truncated_problem_indices)]


def _find_answered_problems(
    results: list[Result],
    problems: Problems,
) -> list[int]:
    problem_indices = []
    for problem_index, (question, answer) in enumerate(zip(problems["questions"], problems["answers"])):
        if has_answer(question, answer):
            continue
        if all([result["is_corrects"][problem_index] and has_answer(result["reasonings"][problem_index], answer) for result in results]):
            problem_indices.append(problem_index)
    return problem_indices


def _find_answer_and_word_positions(
    result: Result,
    problem_indices: list[int],
    answers: list[int],
    tokenizer: PreTrainedTokenizerBase,
) -> tuple[list[int], list[list[int]]]:
    answer_positions = []
    all_word_positions = []
    for problem_index in problem_indices:
        reasoning, token_end_offsets = decode_reasoning(result["completion_ids"][problem_index], result["reasoning_lens"][problem_index], tokenizer)
        answer_positions.append(find_answer_position(reasoning, token_end_offsets, answers[problem_index]))
        all_word_positions.append([bisect_right(token_end_offsets, match.start()) for match in re.finditer(WORD_PATTERN, reasoning.lower()) if match.group() in OVERTHINKING_WORDS])
    return answer_positions, all_word_positions


def _compute_bin_word_rates(
    reasoning_lens: list[int],
    all_word_positions: list[list[int]],
    min_num_reasonings: int = 50,
) -> list[float]:
    bin_word_rates = []
    for start in range(0, max(reasoning_lens), WORD_POSITION_BIN_LEN):
        end = start + WORD_POSITION_BIN_LEN
        word_counts = [sum([start <= position < end for position in word_positions]) for word_positions, reasoning_len in zip(all_word_positions, reasoning_lens) if reasoning_len >= end]
        if len(word_counts) < min_num_reasonings:
            break
        bin_word_rates.append(mean(word_counts) / WORD_POSITION_BIN_LEN * 1000)
    return bin_word_rates


def _plot_bars(
    ax: Axes,
    cases: list[str],
    all_values: list[list[float]],
    model_hub_paths: tuple[str, ...],
    value_format: str,
) -> None:
    case_width = len(all_values) + 1
    for model_index, (values, model_hub_path) in enumerate(zip(all_values, model_hub_paths)):
        xs = [case_index * case_width + model_index for case_index in range(len(cases))]
        bars = ax.bar(xs, values, width=1, color=MODEL_STYLE[model_hub_path][1])
        ax.bar_label(bars, fmt=value_format, padding=VALUE_OFFSET, fontsize=VALUE_FONTSIZE)
    center = (len(all_values) - 1) / 2
    ax.set_xticks([case_index * case_width + center for case_index in range(len(cases))], cases)
    ax.set_xlim(center - case_width / 2, center + (len(cases) - 0.5) * case_width)
    ax.margins(y=0.1)


def _plot_bin_word_rates(
    ax: Axes,
    all_bin_word_rates: list[list[float]],
    answer_positions: list[float],
    model_hub_paths: tuple[str, ...],
) -> None:
    for bin_word_rates, answer_position, model_hub_path in zip(all_bin_word_rates, answer_positions, model_hub_paths):
        color = MODEL_STYLE[model_hub_path][1]
        ax.plot([(bin_index + 0.5) * WORD_POSITION_BIN_LEN for bin_index in range(len(bin_word_rates))], bin_word_rates, color=color)
        ax.axvline(answer_position, color=color, linestyle="--", linewidth=1)
    ax.xaxis.set_major_locator(MultipleLocator(1000))
    ax.set_xlim(0, 12500)
    ax.set_ylim(0, 13)


def main() -> None:
    problems = load_gsm8k(is_train=False)

    for method, result_hub_paths in RESULT_HUB_PATHS.items():
        model_hub_paths = tuple([extract_model_hub_path(result_hub_path) for result_hub_path in result_hub_paths])
        model_name = extract_model_name(model_hub_paths[0])
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        results = load_results(result_hub_paths)
        not_truncated_problem_indices = [problem_index for problem_index in range(len(problems["answers"])) if not any([result["is_truncateds"][problem_index] for result in results])]
        all_ratios = [_compute_ratios(result, not_truncated_problem_indices) for result in results]
        problem_indices = _find_answered_problems(results, problems)
        all_median_lens = []
        all_bin_word_rates = []
        for result in results:
            reasoning_lens = [result["reasoning_lens"][problem_index] for problem_index in problem_indices]
            answer_positions, all_word_positions = _find_answer_and_word_positions(result, problem_indices, problems["answers"], tokenizer)
            all_median_lens.append([median(answer_positions), median([reasoning_len - answer_position for reasoning_len, answer_position in zip(reasoning_lens, answer_positions)])])
            all_bin_word_rates.append(_compute_bin_word_rates(reasoning_lens, all_word_positions))

        case_width = 0.3 * (len(results) + 1)
        panel_widths = [4 * case_width, 2 * case_width, 4.5]
        fig, axes = plt.subplots(1, 3, figsize=(sum(panel_widths) + 2.7, 3.2), width_ratios=panel_widths, layout="constrained")
        _plot_bars(axes[0], ["정확도", "truncated", "repeat", f"truncated 제외 정확도\n(problem {len(not_truncated_problem_indices)}개)"], all_ratios, model_hub_paths, "{:.1%}")
        axes[0].set(title=f"정확도 (problem {len(problems['questions'])}개)", ylabel="problem 비율", ylim=(0, 1))
        axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        _plot_bars(axes[1], ["첫 answer 전", "첫 answer 후"], all_median_lens, model_hub_paths, "{:.0f}")
        axes[1].set(title=f"reasoning 길이 (problem {len(problem_indices)}개)", ylabel="token 수 중앙값")
        _plot_bin_word_rates(axes[2], all_bin_word_rates, [median_lens[0] for median_lens in all_median_lens], model_hub_paths)
        axes[2].set(title=f"overthinking 단어 위치 (problem {len(problem_indices)}개)", xlabel="reasoning token 위치", ylabel="1000 token당 빈도")

        fig.suptitle(f"{model_name.split('/')[1]} GSM8K 정확도와 reasoning 길이, overthinking 단어 위치")
        add_model_legend(fig, model_hub_paths, (Line2D([], [], color="black", linestyle="--", linewidth=1, label="첫 answer (중앙값)"),))
        save_figure(fig, model_name, f"{method}_accuracy")


if __name__ == "__main__":
    main()
